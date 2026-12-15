//! One volume registered onto another in 3D on sitk: a translation, then a
//! turn and one scale about the middle, then a B-spline deformation.
//!
//! Points are voxel indices `(x, y, z)` of the two volumes' shared grid.
//! The translation by correlation: across an absorption edge the two volumes'
//! values change together. The turn and the scale from where the particles
//! are, each volume's connected pieces above its level: chemistry that varies
//! from a particle's middle to its rim changes how large the particle looks,
//! which a fit of values reads as a magnification, and leaves its middle where
//! it was. The deformation from them too: the B-spline nearest, in least
//! squares, what the paired particles still lie apart by, each control point
//! held as one more particle that lies where it should.

use ndarray::ArrayView3;
use rayon::prelude::*;
use serde::Serialize;
use sitk::core::Image;
use sitk::filters::{
    binary_threshold, connected_component, label_shape_statistics, LabelShapeStatisticsSettings,
};
use sitk::registration::{
    EstimateLearningRate, ImageRegistrationMethod, LandmarkBasedTransformInitializer,
    RegistrationResult,
};
use sitk::transform::{
    BSplineTransform, Interpolator, ParametricTransform, Similarity3DTransform, TransformBase,
    TranslationTransform,
};

// Voxels a piece has at least to be a particle, not noise above the level.
const PARTICLE: u64 = 8;
// Particles found in both volumes that a turn and a scale are fitted to at
// least, and that a patch of the deformation holds at least on average.
const PER_PATCH: usize = 8;

#[derive(Serialize)]
pub struct Stage {
    pub name: &'static str,
    /// shift: the correlation, negated; turn and bend: the RMS distance left
    /// between the paired particles.
    pub metric: f64,
    pub iterations: usize,
    pub stop: String,
    pub seconds: f64,
}

#[derive(Serialize)]
pub struct Registered {
    /// The fixed volume's voxel `p` lies at `matrix * (p + field(p)) + offset`
    /// in the moving volume; `matrix` is row-major, `scale` times a rotation.
    pub matrix: [f64; 9],
    pub offset: [f64; 3],
    pub scale: f64,
    pub turn_deg: f64,
    /// Particles found in both volumes that the turn and the scale are fitted
    /// to; 0 with fewer than PER_PATCH, and then neither is fitted.
    pub particles: usize,
    /// The deformation's patches `(x, y, z)`; all 0 with none fitted.
    pub mesh: [usize; 3],
    pub stages: Vec<Stage>,
    /// `field`'s `(x, y, z)` components, each over the lattice x fastest.
    #[serde(skip)]
    pub field: Vec<f32>,
}

fn image(v: ArrayView3<f32>) -> Result<Image, String> {
    let (nz, ny, nx) = v.dim();
    Image::from_vec(&[nx, ny, nz], v.iter().copied().collect()).map_err(|e| e.to_string())
}

/// A correlation's method over the pyramid levels of `levels`, `(shrink, sigma)`, that leave
/// the shortest of `size` four voxels at least.
fn method(size: [usize; 3], levels: &[(usize, f64)]) -> ImageRegistrationMethod {
    let least = size.into_iter().min().unwrap_or(1);
    let (shrink, sigmas): (Vec<_>, Vec<_>) = levels
        .iter()
        .filter(|(k, _)| *k == 1 || least / k >= 4)
        .copied()
        .unzip();
    let mut m = ImageRegistrationMethod::new();
    m.set_metric_as_correlation();
    // Linear interpolation smooths noise between voxels, and correlation
    // rewards that with a shift off the true one.
    m.set_interpolator(Interpolator::BSpline);
    m.set_optimizer_as_regular_step_gradient_descent_estimated(
        1e-3,
        200,
        1e-6,
        EstimateLearningRate::Once,
    );
    m.set_optimizer_scales_from_physical_shift();
    m.set_shrink_factors_per_level(shrink);
    m.set_smoothing_sigmas_per_level(sigmas);
    m
}

fn stage<T>(name: &'static str, r: &RegistrationResult<T>, since: std::time::Instant) -> Stage {
    Stage {
        name,
        metric: r.metric_value,
        iterations: r.iterations,
        stop: format!("{:?}", r.stop_reason),
        seconds: since.elapsed().as_secs_f64(),
    }
}

/// The middles `(x, y, z)` and radii of `v`'s particles: its connected pieces
/// above `level` of PARTICLE voxels at least that the volume's faces do not
/// cut.
fn particles(v: &Image, level: f64) -> Result<Vec<([f64; 3], f64)>, String> {
    let e = |e: sitk::filters::FilterError| e.to_string();
    let pieces = connected_component(
        &binary_threshold(v, level, f64::MAX, 1, 0).map_err(e)?,
        None,
        false,
    )
    .map_err(e)?;
    let settings = LabelShapeStatisticsSettings {
        compute_perimeter: false,
        ..Default::default()
    };
    Ok(label_shape_statistics(&pieces, &settings)
        .map_err(e)?
        .into_values()
        .filter(|s| s.number_of_pixels >= PARTICLE && s.number_of_pixels_on_border == 0)
        .map(|s| {
            (
                [s.centroid[0], s.centroid[1], s.centroid[2]],
                s.equivalent_spherical_radius,
            )
        })
        .collect())
}

/// The turn and scale about `mid`, then move, that carries `from` onto `to`
/// with the least squares: Horn's rotation, and the scale it leaves.
fn similarity(
    from: &[[f64; 3]],
    to: &[[f64; 3]],
    mid: [f64; 3],
) -> Result<Similarity3DTransform, String> {
    let n = from.len() as f64;
    let mean = |p: &[[f64; 3]]| -> [f64; 3] {
        std::array::from_fn(|i| p.iter().map(|q| q[i]).sum::<f64>() / n)
    };
    let (a, b) = (mean(from), mean(to));
    let rigid = LandmarkBasedTransformInitializer::new(
        from.iter().map(|p| p.to_vec()).collect(),
        to.iter().map(|p| p.to_vec()).collect(),
    )
    .initialize_versor_rigid_3d()
    .map_err(|e| e.to_string())?;
    let r = rigid.matrix();
    let turned = |p: &[f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|j| r[3 * i + j] * (p[j] - a[j])).sum())
    };
    let (mut up, mut down) = (0.0, 0.0);
    for (p, q) in from.iter().zip(to) {
        let t = turned(p);
        up += (0..3).map(|i| t[i] * (q[i] - b[i])).sum::<f64>();
        down += t.iter().map(|v| v * v).sum::<f64>();
    }
    let scale = up / down;
    // mid goes to b + scale R (mid - a).
    let at = turned(&mid);
    let t: [f64; 3] = std::array::from_fn(|i| b[i] + scale * at[i] - mid[i]);
    let v = rigid.parameters();
    Ok(Similarity3DTransform::new(scale, v[0], v[1], v[2], t, mid))
}

/// `moving`'s particle that each of `fixed`'s lies on through `s`, and they
/// on it: the nearest, within the radius of `fixed`'s, each other's nearest.
fn paired(
    fixed: &[([f64; 3], f64)],
    moving: &[([f64; 3], f64)],
    s: &Similarity3DTransform,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let d2 = |p: &[f64; 3], q: &[f64; 3]| (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>();
    let nearest = |p: &[f64; 3], of: &[[f64; 3]]| {
        (0..of.len()).min_by(|&i, &j| d2(p, &of[i]).total_cmp(&d2(p, &of[j])))
    };
    let seen: Vec<[f64; 3]> = fixed
        .iter()
        .map(|(p, _)| {
            let q = s.transform_point(p);
            [q[0], q[1], q[2]]
        })
        .collect();
    let there: Vec<[f64; 3]> = moving.iter().map(|(p, _)| *p).collect();
    let mut pairs = Vec::new();
    for (i, q) in seen.iter().enumerate() {
        let Some(j) = nearest(q, &there) else {
            continue;
        };
        let d = d2(q, &there[j]);
        if nearest(&there[j], &seen) == Some(i) && d <= fixed[i].1.powi(2) {
            pairs.push((d, fixed[i].0, there[j]));
        }
    }
    // A piece that an absorption edge joins to its neighbour or parts in two
    // has its middle elsewhere: such a pair lies far past what the others do.
    let mut d: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    d.sort_by(f64::total_cmp);
    let far = 9.0 * d.get(d.len() / 2).copied().unwrap_or(0.0) + 0.01;
    pairs.retain(|p| p.0 <= far);
    (
        pairs.iter().map(|p| p.1).collect(),
        pairs.iter().map(|p| p.2).collect(),
    )
}

/// `spline` with the coefficients that bring `from` nearest `to` in least
/// squares, each control point held by one particle more that does not move,
/// so that the field fades where there are none.
fn bent(
    mut spline: BSplineTransform,
    from: &[[f64; 3]],
    to: &[[f64; 3]],
) -> Result<BSplineTransform, String> {
    let e = |e: sitk::transform::TransformError| e.to_string();
    let n = spline.number_of_parameters_per_dimension();
    // Each coefficient's weight at each particle: what the particle moves by
    // along x with that coefficient of x alone at 1.
    let mut one = vec![0.0; 3 * n];
    let mut basis = vec![0.0; n * from.len()];
    for k in 0..n {
        one[k] = 1.0;
        spline.set_parameters(&one).map_err(e)?;
        one[k] = 0.0;
        for (i, p) in from.iter().enumerate() {
            basis[i * n + k] = spline.transform_point(p)[0] - p[0];
        }
    }
    let mut normal = vec![0.0; n * n];
    for row in basis.chunks(n) {
        for (j, a) in row.iter().enumerate().filter(|(_, a)| **a != 0.0) {
            for (k, b) in row.iter().enumerate() {
                normal[j * n + k] += a * b;
            }
        }
    }
    for k in 0..n {
        normal[k * n + k] += 1.0;
    }
    // Cholesky: positive definite by the 1 added to its diagonal.
    for j in 0..n {
        for k in 0..=j {
            let dot: f64 = (0..k).map(|i| normal[j * n + i] * normal[k * n + i]).sum();
            normal[j * n + k] = if j == k {
                (normal[j * n + j] - dot).sqrt()
            } else {
                (normal[j * n + k] - dot) / normal[k * n + k]
            };
        }
    }
    let mut found = vec![0.0; 3 * n];
    for axis in 0..3 {
        let c = &mut found[axis * n..(axis + 1) * n];
        for (row, (p, q)) in basis.chunks(n).zip(from.iter().zip(to)) {
            for (c, a) in c.iter_mut().zip(row) {
                *c += a * (q[axis] - p[axis]);
            }
        }
        for j in 0..n {
            let dot: f64 = (0..j).map(|i| normal[j * n + i] * c[i]).sum();
            c[j] = (c[j] - dot) / normal[j * n + j];
        }
        for j in (0..n).rev() {
            let dot: f64 = (j + 1..n).map(|i| normal[i * n + j] * c[i]).sum();
            c[j] = (c[j] - dot) / normal[j * n + j];
        }
    }
    spline.set_parameters(&found).map_err(e)?;
    Ok(spline)
}

/// `moving` registered onto `fixed`, both `[z, y, x]` of one shape and with
/// particles above `levels`, `fixed`'s and `moving`'s; the deformation's
/// B-spline has `mesh` patches an axis at most and is returned at `lattice`
/// points an axis, evenly from the first voxel to the last.
pub fn register(
    fixed: ArrayView3<f32>,
    moving: ArrayView3<f32>,
    levels: [f64; 2],
    mesh: [usize; 3],
    lattice: [usize; 3],
) -> Result<Registered, String> {
    if moving.dim() != fixed.dim() {
        return Err(format!(
            "moving volume {:?} is not of the fixed volume's shape {:?}",
            moving.shape(),
            fixed.shape()
        ));
    }
    let (nz, ny, nx) = fixed.dim();
    let size = [nx, ny, nz];
    let (f, m) = (image(fixed)?, image(moving)?);
    let e = |e: sitk::registration::RegistrationError| e.to_string();

    let at = std::time::Instant::now();
    let shift = method(size, &[(4, 2.0), (2, 1.0), (1, 0.0)])
        .execute(&f, &m, TranslationTransform::new(vec![0.0; 3]))
        .map_err(e)?;
    let shifted = stage("shift", &shift, at);
    let at = std::time::Instant::now();
    let t = shift.transform.transform_point(&[0.0; 3]);
    let mid = size.map(|s| (s as f64 - 1.0) / 2.0);
    let mut s = Similarity3DTransform::new(1.0, 0.0, 0.0, 0.0, [t[0], t[1], t[2]], mid);
    let (here, there) = (particles(&f, levels[0])?, particles(&m, levels[1])?);
    let mut found = 0;
    // Each fit pairs anew: the turn and the scale bring more particles within
    // their radii.
    for _ in 0..3 {
        let (from, to) = paired(&here, &there, &s);
        if from.len() < PER_PATCH {
            break;
        }
        found = from.len();
        s = similarity(&from, &to, mid)?;
    }
    let (from, to) = paired(&here, &there, &s);
    let left = from.iter().zip(&to).map(|(p, q)| {
        let p = s.transform_point(p);
        (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>()
    });
    let turned = Stage {
        name: "turn",
        metric: (left.sum::<f64>() / from.len().max(1) as f64).sqrt(),
        iterations: found,
        stop: format!("{} and {} particles", here.len(), there.len()),
        seconds: at.elapsed().as_secs_f64(),
    };
    let at = std::time::Instant::now();

    let patches = ((found / PER_PATCH) as f64).sqrt() as usize;
    let mesh = if patches == 0 {
        [0; 3]
    } else {
        mesh.map(|k| k.min(patches))
    };
    let spot = |i: usize, k: usize| match lattice[i] {
        0 | 1 => 0.0,
        n => k as f64 * (size[i] as f64 - 1.0) / (n as f64 - 1.0),
    };
    let points = lattice.iter().product::<usize>();
    let (field, bend) = if patches == 0 {
        (vec![0.0; 3 * points], None)
    } else {
        // Where the fixed volume's point must go for the turn and scale to
        // carry it onto its pair.
        let (mat, off, k) = (s.matrix(), s.offset(), s.scale().powi(2));
        let back = |q: &[f64; 3]| -> [f64; 3] {
            std::array::from_fn(|i| {
                (0..3)
                    .map(|j| mat[3 * j + i] * (q[j] - off[j]))
                    .sum::<f64>()
                    / k
            })
        };
        let to: Vec<[f64; 3]> = to.iter().map(back).collect();
        let spline =
            BSplineTransform::from_image_initializer(&f, &mesh).map_err(|e| e.to_string())?;
        let b = &bent(spline, &from, &to)?;
        let left = from.iter().zip(&to).map(|(p, q)| {
            let p = b.transform_point(p);
            (0..3).map(|i| (p[i] - q[i]).powi(2)).sum::<f64>()
        });
        let bend = Stage {
            name: "bend",
            metric: (left.sum::<f64>() / from.len() as f64).sqrt(),
            iterations: 1,
            stop: format!(
                "{} coefficients an axis",
                b.number_of_parameters_per_dimension()
            ),
            seconds: at.elapsed().as_secs_f64(),
        };
        let moved: Vec<[f32; 3]> = (0..lattice[1] * lattice[2])
            .into_par_iter()
            .flat_map_iter(|r| {
                let (y, z) = (spot(1, r % lattice[1]), spot(2, r / lattice[1]));
                (0..lattice[0]).map(move |x| {
                    let p = [spot(0, x), y, z];
                    let q = b.transform_point(&p);
                    [0, 1, 2].map(|i| (q[i] - p[i]) as f32)
                })
            })
            .collect();
        (
            (0..3)
                .flat_map(|i| moved.iter().map(move |d| d[i]))
                .collect(),
            Some(bend),
        )
    };

    let (mat, off) = (s.matrix(), s.offset());
    let half = s.parameters()[..3]
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    Ok(Registered {
        matrix: std::array::from_fn(|i| mat[i]),
        offset: std::array::from_fn(|i| off[i]),
        scale: s.scale(),
        turn_deg: 2.0 * half.min(1.0).asin().to_degrees(),
        particles: found,
        mesh,
        stages: [shifted, turned].into_iter().chain(bend).collect(),
        field,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    const SIZE: [usize; 3] = [48, 40, 14];

    /// Voxels `(x, y, z)`, x fastest, as a `[z, y, x]` volume of `SIZE`.
    fn volume(v: Vec<f32>) -> Array3<f32> {
        Array3::from_shape_vec((SIZE[2], SIZE[1], SIZE[0]), v).unwrap()
    }

    /// Twelve blobs of two values on a 10-voxel pitch, each off it its own way.
    fn middles() -> Vec<[f64; 3]> {
        (0..12)
            .map(|k| {
                let (i, j) = ((k % 4) as f64, (k / 4) as f64);
                [
                    8.0 + 10.0 * i + (k % 3) as f64,
                    10.0 + 10.0 * j - (k % 2) as f64,
                    4.5 + (k % 4) as f64,
                ]
            })
            .collect()
    }

    /// The blobs read at `at(p)`.
    fn blobs(at: impl Fn([f64; 3]) -> [f64; 3] + Sync) -> Vec<f32> {
        let c = middles();
        (0..SIZE.iter().product::<usize>())
            .into_par_iter()
            .map(|i| {
                let p = [i % SIZE[0], i / SIZE[0] % SIZE[1], i / (SIZE[0] * SIZE[1])];
                let q = at(p.map(|v| v as f64));
                let mut v = 0.0;
                for (j, c) in c.iter().enumerate() {
                    let d2: f64 = (0..3).map(|k| (q[k] - c[k]).powi(2)).sum();
                    v += (1.0 + (j % 2) as f64) * (-d2 / 5.0).exp();
                }
                v as f32
            })
            .collect()
    }

    #[test]
    fn a_turned_scaled_and_moved_volume_registers_to_those() {
        let mid = SIZE.map(|s| (s as f64 - 1.0) / 2.0);
        let (scale, turn, t) = (1.02_f64, 1.5_f64.to_radians(), [1.2, -1.6, 0.5]);
        // The fixed voxel p lies at s R (p - mid) + mid + t in the moving volume.
        let to = |p: [f64; 3]| {
            let d = [p[0] - mid[0], p[1] - mid[1], p[2] - mid[2]];
            [
                scale * (turn.cos() * d[0] - turn.sin() * d[1]) + mid[0] + t[0],
                scale * (turn.sin() * d[0] + turn.cos() * d[1]) + mid[1] + t[1],
                scale * d[2] + mid[2] + t[2],
            ]
        };
        let inv = |q: [f64; 3]| {
            let d = [
                q[0] - mid[0] - t[0],
                q[1] - mid[1] - t[1],
                q[2] - mid[2] - t[2],
            ];
            [
                (turn.cos() * d[0] + turn.sin() * d[1]) / scale + mid[0],
                (-turn.sin() * d[0] + turn.cos() * d[1]) / scale + mid[1],
                d[2] / scale + mid[2],
            ]
        };
        // The field at every voxel: the lattice is the grid.
        let (f, m) = (volume(blobs(|p| p)), volume(blobs(inv)));
        let r = register(f.view(), m.view(), [0.5; 2], [3, 3, 1], SIZE).unwrap();
        assert_eq!((r.particles, r.mesh), (12, [1, 1, 1]));
        assert!((r.scale - scale).abs() < 2e-3, "scale {}", r.scale);
        assert!((r.turn_deg - 1.5).abs() < 0.1, "turn {}", r.turn_deg);
        let n = SIZE.iter().product::<usize>();
        assert_eq!(r.field.len(), 3 * n);
        for c in middles() {
            let p = c.map(|v| v.round() as usize);
            let at = p[0] + SIZE[0] * (p[1] + SIZE[1] * p[2]);
            let bent: [f64; 3] = std::array::from_fn(|i| p[i] as f64 + r.field[i * n + at] as f64);
            let want = to(p.map(|v| v as f64));
            for (i, want) in want.iter().enumerate() {
                let got = (0..3).map(|j| r.matrix[3 * i + j] * bent[j]).sum::<f64>() + r.offset[i];
                assert!(
                    (got - want).abs() < 0.3,
                    "axis {i} at {p:?}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn under_eight_particles_fit_a_move_alone() {
        // One blob that looks a tenth larger: a magnification to a fit of values.
        let one = |w: f64| -> Vec<f32> {
            (0..SIZE.iter().product::<usize>())
                .map(|i| {
                    let p = [i % SIZE[0], i / SIZE[0] % SIZE[1], i / (SIZE[0] * SIZE[1])];
                    let d2: f64 = (0..3)
                        .map(|k| {
                            (p[k] as f64 - [22.0, 19.0, 6.0][k] - w * [2.0, 1.0, 0.0][k]).powi(2)
                        })
                        .sum();
                    (-d2 / (18.0 * (1.0 + 0.2 * w))).exp() as f32
                })
                .collect()
        };
        let (f, m) = (volume(one(0.0)), volume(one(1.0)));
        let r = register(f.view(), m.view(), [0.5; 2], [3, 3, 1], [5, 5, 2]).unwrap();
        assert_eq!(
            (r.particles, r.mesh, r.scale, r.turn_deg),
            (0, [0; 3], 1.0, 0.0)
        );
        assert!(r.field.iter().all(|v| *v == 0.0));
        assert!(
            (r.offset[0] - 2.0).abs() < 0.1 && (r.offset[1] - 1.0).abs() < 0.1,
            "{:?}",
            r.offset
        );
    }

    #[test]
    fn a_moving_volume_of_the_voxels_of_another_shape_is_refused() {
        let f = Array3::<f32>::zeros((10, 20, 30));
        let m = Array3::<f32>::zeros((10, 30, 20));
        let e = register(f.view(), m.view(), [0.5; 2], [3, 3, 1], [5, 5, 2])
            .err()
            .unwrap();
        assert_eq!(
            e,
            "moving volume [10, 30, 20] is not of the fixed volume's shape [10, 20, 30]"
        );
    }
}
