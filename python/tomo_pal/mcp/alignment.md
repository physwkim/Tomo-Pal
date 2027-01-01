# Aligning a mount group with Tomo-Pal

A laminography reconstruction needs two numbers the data does not carry: the
rotation center (the detector column of the axis, `center_px`, full-resolution
columns) and the tilt (`tilt_deg`). The tilt is the stage's, one for every
mount group of the project. The center is each scan's own, read off its own
frames: one mount's scans do not share one (261209 NCM needle: 17 energies of
one mount at 817.0-821.5 px; all reconstructed at the reference energy's 822,
those 3.5-5 px off registered 0.57-1.53 voxel out, those 0.5 px off 0.10). A
group's scans share only a sample band `z_band` (the slices that hold the
sample). This is tomoxide's
`docs/LAMINOGRAPHY_ALIGNMENT.md` as Tomo-Pal ops, in the order to run them.
Its numbers come from one instrument and one sample class: the procedure
transfers, the values do not. Its focus figures are by tomoxide 0.16's score
on the 261031 Quartz and tape scans and by the score before it, mean |∇|², on
the other scans and where marked.

Every decision goes through `scan_decide` (center_px), `group_decide`
(z_band) or `geometry_decide` (tilt_deg, roll_deg) with evidence: a file under the work
directory the decision was read from. Each image a tool returns is also
saved under `artifacts/figures/`, and the result's `figure.path` names the
file; cite that.
Pass `method` for how the value was read: rings, vo, pc, halves, sweep, eye,
focus or curve.
Decisions made here are recorded as the agent's, for a person to confirm.

## 0. The scan

- `raw_range_check(tag)`: a full turn, a half turn or neither. A half turn's
  rings are open arcs and give no center (the 261003 half turns read 462–467
  against 504 at bin 2).
- `raw_drift(tag)`: how far the sample moved over one turn.

## 1. The center from the rings, before reconstructing anything

`align_rings(tag)`: the mean −log projection over a full turn. Every point
traces a ring centred on the axis, so the mean is a bullseye whose centre
column is the center.

- Look at the image first. Closed concentric rings: the scan is aligned and
  the bullseye column is the center. Arcs that never close: the sample was
  misaligned at acquisition, and no center or tilt recovers it. Say so and
  stop; do not search.
- The number is the mirror correlation of the mean projection with its flip,
  trustworthy at prominence 8 or more. It drifts toward incomplete arcs (281
  at prominence 2.4 against a true 138 on a misaligned scan, where the eye
  read 138; 397 at prominence 21 against 396 on an aligned one). Eye first,
  correlation second: a disagreement between them is the misalignment flag,
  not two numbers to average.
- `bands` gives the center each row band reads on its own; a large
  `band_spread_px` means the rows do not agree.

## 2. Coarse sweep

`align_center_sweep(tag, center_px, half_width_px, step_px, tilt_deg, slice,
bin)` scores each center from the full projection set by its mean focus (the
gradient energy inside the field of view, weighed by how much more
concentrated the gradient is than white noise's) over the group's z band,
`scored` in the result: each slice peaks at its own center by what it
holds, so one slice is not the score. That takes minutes, one
back-projection of the band per center. Without a band it scores `slice`
alone, in seconds. `frames` shows `slice`, by default the band's middle.
`bin` reconstructs at a multiple of the scan's binning, by default the
scan's and at least 2; `slice` and the band are then rows of that volume,
the band carried to its binning. A scan whose pixels are finer than what it
resolves can rail at its own binning, noise hiding the sample: the bin-1 TXM
Needle railed on slice 800 and resolved 790.75 at bin 2.

- `resolved`: one peak. `railed`: the peak sits at the edge of the grid: the
  search is broken, widen the range or move it; never report the edge.
  `ambiguous`: rivals close behind: compare them by eye (step 3). `flat`: the
  slice holds no sample: fix the z band.
- A monotone curve with its maximum at a grid corner is the symptom of a
  broken search, not an optimum.
- Without a z band yet, reconstruct once at the prior (`recon_preview`) and
  read the band off it (`volume_focus_by_z` on a volume, or the slices that
  show round particles).

## 3. Confirm by eye, without the metric

`align_center_compare(tag, centers_px)` reconstructs each candidate fully and
keeps its slice through the band's middle, each on its own p0.5–p99.5 window
(a window from one volume applied to another saturates it into a fake-crisp
binary look). At the right center particles are round; a few tens of pixels
off they smear into elongated dashes in a swirl. Decide `center_px` on this,
citing the figure.

## 4. Tilt, then a small refine only

- `align_tilt_scan(tag, tilts_deg)` at the decided center keeps each tilt's
  slice through the middle of the band carried to that tilt (one layer at
  every tilt; the focus peak `z_peak` wanders across a thick band) and its xz
  plane. Decide the tilt by eye on both, with `geometry_decide`; a project
  whose tilt is decided skips this scan. The focus value does not pick it: on
  the 261003 sample it rose from 16° to 24° in one run and fell from 20° to
  24° in the next, while the xz planes agreed with the slices on 20°.
- Refine (center, tilt) only on a small grid around the prior. A sweep refines
  a prior; it does not find one: widening to ±40 px grew three lobes whose
  highest was the wrong one, while ±8 px around the rings' center returned
  395.75 against a known 396. Keep each grid tight enough to hold one lobe.

## 5. Band and checks

- `volume_focus_by_z(volume)` on a reconstruction at the decided geometry
  suggests the band: the run of slices whose focus is at least half its peak.
  Its `wrap` is a sample the volume cuts at one end showing at the other
  (Fourier z is periodic): texture there is not sample to widen the band to.
  In a tomo volume every slice is made alike, so the focus tells the object
  from air but not the sample from its mount: the band suggested is the
  longest run sharper than air, the whole object (a dense needle under a
  particle scores higher than the particle), and there is no wrap. Narrow it
  to the sample by eye.
  Decide `z_band` with the bin, tilt and depth (slices) of the volume it was
  read from, its tilt_deg null in parallel beam, never left out; an op at
  another tilt carries it there.
- `recon_run`'s `depth` keeps only that many slices about the middle: a
  smaller file in nearly the same time. `align_curve_measure`,
  `align_curve_loop`, `align_curve_climb` and `align_geometry_loop` refuse
  such a volume, as a curve's band is rows of the whole.
- `recon_split(tag)`: what both halves of the projections show is the sample;
  what one shows is noise or artifact. A step scan's closing projection at
  first + 360° is left out (`left_out`), as it repeats the first's angle.
- An angular-range check is meaningful only at an established center; a
  range curve at a wrong center means nothing.
- A fly scan's angles are its exposures cut evenly at the speed asked for.
  `align_angle_sweep(tag)` reads how far the stage turned from them, by the
  focus with the angles stretched about the first until the last has moved
  each slip; `align_angle_apply(tag, slip_deg)` writes it in, and 0 restores
  the angles as imported. Run it at the decided center and tilt. It reads
  the true slip within 0.35° on synthetic 360° scans, and within 1° with
  noise like the 261003 lamino scans', which read −0.11 to −0.36°.

## 6. Motion the steps above cannot see: the shift curve

Use it when a sweep's peak disagrees with the rings by more than a pixel or
two and particles stay smeared at every center and tilt. Even/odd FRC misses
this motion, as neighbouring frames share it; a half-turn split
(0-180 against 180-360) shows it.

1. `recon_run` the scan with the original frames at its center and tilt.
2. `align_curve_measure(tag, volume)`. Read the figure: `cc_median` near 0.1
   means the geometry or volume is wrong, and the curve means nothing. Each
   frame is moved by the smooth curve. `per_frame: true` moves each by its
   own shift: frames sit `off_curve_*_px` off the curve (0.15-0.5 px on the
   261105 SOC20 scans), which the curve leaves in them, but on the 261003
   and 261031 scans halves aligned apart agreed within 0.02 of mid-band FRC
   either way. `n_far` frames failed to register and are moved by the curve;
   with `fail_cc`, so are runs of frames whose correlation is under it.
   With `roll_deg` each frame is turned by it about its middle before it is
   registered, as `align_curve_apply`'s `roll_deg` turns it: for a volume of
   frames so turned.
3. `align_curve_apply(tag, curve, new_tag)` writes the moved frames as a new
   scan, always from the original frames. Curves do not accumulate: each is
   the whole shift against the newest volume. The frames are also turned by
   the roll the curve was measured at, its `roll_deg`, unless one is given.
4. `recon_run(new_tag, center_px=next_center_px)`, then measure with the same
   original `tag` against that volume. Stop when a round's smooth curve
   is within 0.1 px, RMS over frames, of the round before's: the band's
   focus can stop rising while the curve still moves. The volume of
   an energy a 3D-XANES map is fitted from needs the curve rule below.

`align_curve_loop(tag, volume, new_tag)` runs steps 2-4 to that rule in one
job, from the step 1 volume's center, tilt and recipe; read its `rounds` as
the steps' numbers. It holds the frames on the GPU (with `frames_on_gpu`
off, in host memory, for a GPU the scan does not fit: the rounds take as
long) and each round
back-projects only the band `z` of them moved by the newest curve (by
linerec with the recipe's filter, so a recipe with stripe or phase prep is
refused), writing `new_tag`, the frames moved by the last round's curve,
and `volume_out`, at its `next_center_px`, once; `band_focus` is the focus
of their band, to read against the rounds'. A round's `next_center_px` is
not step 4's: it is the center, within 2 px of that, at which the band of
the frames moved by its curve has the most focus (on a half of the 261031
Quartz scan the mean dx came to zero at 1047.01 with the band sharpest at
1046.76). A
round's `change_px` is how far it still moved the smooth curve, and the loop
has `converged` once a round moved it under `max_change_px` (0.1 px); after
`max_rounds` it has not. That is `stop_rule: "change"`, the default;
`"curve"` is the curve rule below. On a half of the 261031 Quartz scan the focus rose
1.1% at round 9 and under 0.5% from round 11, with the curve still moving
0.16 and 0.10 px a round, and per-frame rounds never moved it under 0.04 px. On the 261003 toothpick
volumes the focus stopped rising on bands of cc 0.16-0.22 with the curve
still moving 1.7-4.1 px, and such a curve means nothing. On the 261105
SOC20 fly scans, rounds past the third still moved it but matched other
scans of the region no better.
Each round's band leaves a layer and an xz plane in `planes`,
artifacts/<new_tag>_rounds.h5: `layer`, the row round 0's band is sharpest
at, and `xz`, the band's rows through the middle row, the last of each from
the band `band_focus` is of. A later band's pair is of the row that shows
round 0's layer, moved back onto it (meta `slice`, `shift_px`, `match`): a
low `match` is a layer not found, not a round that blurred. They are the bands' back-projections, not
slices of `volume_out`. A loop that fails or is cancelled leaves none of
them: `new_tag`, `volume_out` and the rounds' files are as it found them,
and the same call again needs no `overwrite`. `job_result` of the loop shows the first, the last and
three between.
With `roll_deg` the loop turns the frames by it about their middle before
round 0, as `align_curve_apply` turns them: every round's band is of the
turned frames and every round measures them, and `new_tag` is the original
frames turned and moved by the last round's curve in one interpolation. The
turn resamples every frame, and the scan is held in memory twice while it is
made.

### The curve rule, for 3D-XANES map energies

A map reads what a curve still has to move as chemistry. On the 261109 LIB
5C scans (nine repeats, bin 4) a bin-4 px of curve change moved the
white-line map by 0.10 eV at 8340 eV, 0.32-0.45 at 8346-8351 and 1.04 at
8365, and loops stopped at round 3-4 still had 0.04-0.14 px to move. So the
loop of each energy a map is fitted from runs with
`align_curve_loop(tag, volume, new_tag, stop_rule: "curve")`, after the
geometry (center, tilt, roll) is settled once for the mount. It is not the
default: it took 7-13 rounds where the loops had stopped at 3, and structure
gains nothing from them.

The rule reads each round less the object's in-plane move, which the volume
takes up and no round sees: `pending_nonrigid_px` (the round's curve against
what its frames were moved by), `applied_nonrigid_px` (how far its frames
were moved from the round before's), `q` and `cos_prev` (the pending update
over, and its cosine with, the round before's). `stop_reason`:
- `converged`: pending and applied both under `max_update_px` (0.005 px of
  the scan: 0.02 full px at bin 4), gain under `min_gain` (0.1%), center
  step under `max_center_px` (0.3).
- `stalled`: twice under `stall_px` (0.015 px of the scan) at q 0.8 or
  more, gain and center step in bounds, and the last `cos_prev` not under
  -0.8. Small and no longer shrinking; within the rule.
- `focus fell`: past `knee_round` the band's focus is 0.1% under the
  knee's. The loop ends where it is; the focus never picks a round.
  Within the rule only with under `stall_px` pending and the gain and
  center step in bounds: read `converged`.
- `cycle`: `cos_prev` under -0.8 twice. Frames flip between two
  registrations; more rounds do not fix it, and a flip is never a stall,
  however small. Outside the rule: look for failed frames (`fail_cc`).
- `budget`: `max_rounds` used up. Outside the rule.
The numbers are in full px; those quoted from 261109 were measured with an
earlier implementation whose update also left out one free turn of each
axis, so this rule is the same or stricter.

- `pin_translation` (on with the rule): rounds after the first keep the
  first curve's move of the object. Unpinned, the 261109 pouch loops walked
  the object by 0.50 voxel (median) without settling, and a walk alone
  changes a map (0.079 eV for 0.20 bin-4 px of curve). The frames are then
  moved by `artifacts/<new_tag>_applied.h5`, the loop's `curve`.
- `mpe_after` (3 with the rule): one extrapolated round after round 3,
  kept only if it leaves less pending; `mpe` says what it did.
- `z`: give the loop of every energy of a map the same band. The curve
  a loop ends at is its band's: left to the loops, two of the five 261109
  SOC100 energies took slices 100-300 and three 200-400, and one scan
  looped on each ended 0.25 bin-4 px apart, both inside the rule (0.12
  for 100-300 and 161-361 of the SOC0 scan, 0.027 for 200-400 and
  162-362 of a LIB scan).
- `fail_cc` (no default): runs of three or more measured frames with a
  correlation under it, and the frames at a run's ends that sit over
  `far_px` off the line across it, are bridged by the curve and left out
  of the rule's numbers and of the pinned move; `failed_frames` lists
  them. Try 0.5 for scans like the 261109 pouch ones, where a good band's
  `cc_median` is well over it; not where a good band's is itself low
  (0.16-0.22 on the 261003 toothpick). On the first measurements of the
  five SOC100 scans 0.5 found 30-52 frames, inside the two windows
  (54-68°, 150-163°, 56 frames) that had been bridged by hand for the
  loops that converged. Run with `fail_cc` 0.5 itself, the five loops
  ended inside the rule too (four converged, one stalled, 6-8 rounds,
  30-52 frames failed). A frame that fails in one round stays failed for
  the rest of the loop. Read `failed_frames` and the curve across them
  all the same.
  The frames are still reconstructed: drop them in the analysis if they
  matter.

Every loop leaves a record in its `volume_out`. Before fitting a map, call
`align_loop_report(volumes, gate: true)` with the volume of every energy of
the map together: it is refused, saying why, when any loop is outside the
rule or its volume carries no record (reconstructed again since its loop).
Edge and post-edge energies must be inside together; a pre-edge volume can
be judged by looser limits in its own call. To go on with a loop that ran
out of rounds, pass its `volume_out` as `volume` and its `curve` as `seed`.
The report does not check the map: the dipoles' local R² and the residual
shift between energies after registration are the analysis's to check.
Nor does it refuse loops of different bands: it lists each loop's `z` and
the `bands` among them, which for one map should be one.

`align_curve_climb(tag, volume, new_tag)` gets the curve without rounds: from
the step 1 volume it climbs the curve's harmonics of the stage angle and the
center on the focus of one band `z`, back-projecting only that band with the
exact derivative, on frames binned 4, 2 and 1 times in turn, then each
frame's own shift past the harmonics. The frames are moved by the part of
that own shift their even and odd frames agree on, the stage's and not a
frame's noise: `kept_px` of the `own_px` climbed. Its `curve` is a step 2 artifact, its
`dy_smooth` and `dx_smooth` the harmonics' curve, and `volume_out` the moved
frames reconstructed at the climbed center. It takes the loop's
`frames_on_gpu` and `roll_deg`. It has `converged` only if the
last level's climb converged with nothing in `levels[-1].railed` (the center
at an edge of the frames, a harmonic 20 px from its start, the drift 100 px, a frame 20 px
from the harmonics' curve). A level's climb converged where L-BFGS-B did,
or where it stopped at the level's cap of evaluations (its `message` says
so) with the best focus up under 0.1% over its last 20 (`tail_gain`): the
Quartz step3600 frames level ran its 60 out with 0.022% there. On the 261031 Quartz scan the harmonics raised the focus +570% at
center 1046.75 in 2.4 minutes and the frames' own shifts to +668% in 7.4,
against the loop's +628% in 5.8. A recipe with stripe or phase prep is refused.
With `drift`, on a whole turn of 128 frames or more, it also climbs the
stage's drift over the scan, which the harmonics repeat each turn and
cannot follow; `drift_px` is how far, dy and dx from the first frame to the
last. Turn it on for a scan whose curve jumps where the turn starts: on the
261031 tape scan, 17.9 px in dy and 47.3 in dx there, it read 17.1 and 45.1
and the band focused 15.9% more, against 0.2% without it. Of the 261031
Quartz scan, whose frame at 360° sat 12.4 px from its first in dy and 0.6 in
dx, it read 13.2 and 3.7. These readings and gains are by the score before
tomoxide 0.16. On a scan that did not drift it fits the frames' noise there.
`align_geometry_loop` passes its `drift` on.

A sharper band does not say the curve is the stage's: a curve can also fit
the noise of the frames it was made on. `align_curve_holdout(tag, volume,
new_tag)` tests that. It writes the even and the odd frames as scans
`<new_tag>_even` and `<new_tag>_odd`, aligns each on its own from the step 1
volume (`method` "climb", or "loop" with `per_frame`), and scores each
half's curve on the other half, at that half's angles. Each of `halves` has
`own_gain`, the focus of the band of the half the curve was made on over
its unmoved frames at the volume's center, `held_gain`, the same on the
half it never saw, and `center_gain`, that half with the curve's center
alone. Trust the method on this sample when `held_gain` is near `own_gain`
and well over `center_gain`; a `held_gain` down at `center_gain` is a curve
fitted to noise. On the 261031 Quartz scan the climb's curves had
`own_gain` +665-669%, `held_gain` +659-662% and `center_gain` -16% in 8.5
minutes; the per-frame loop's +666-672%, +655-658% and -16% in 12: its
frames' own shifts carry noise the other half does not share, and held out
it is no sharper than the climb. It runs both alignments, so it takes about
as long as one on the whole scan, and writes about twice the scan's size.

The rotation stage's runout repeats from scan to scan, so the loop can start
with it taken out. `align_stage_curve(curves)` averages the last curves of
converged loops on other scans, any mount or energy, into one curve over the
stage angle. A climb's curve with `drift` goes in less the drift it read:
that is the scan's, not the stage's. Pass it as `align_curve_loop`'s `seed`: round 0's band is of
the frames moved by it, at the volume's center, and `seed_gain` reports its
focus against the unmoved frames'. The loop still measures every
scan's own curve; the seed only starts it nearer. `align_curve_climb`'s
`seed` is the curve its harmonics add to, and its `seed_gain` the band's
focus with the seed against without. On BL7C (PI U-651.03) a
stage curve from two of SOC20 fly, SOC20 step and pristine step left the
third's runout at 2.6-3.7 px rms in dx, from 13-15 px, and 1.9-3.2 px in dy,
from 5-7. Seeded with the SOC20 pair, the pristine scan's loop started at
+60% focus, by the score before tomoxide 0.16, and stopped after 5 rounds
instead of 7 (16 minutes against 20),
on the unseeded loop's curve to 0.7 px rms and its center to 0.01 px. Read
`r_dx` and `r_dy` before using one: a source under about 0.8 is another
stage, another detector or an unconverged loop. A converged loop's last curve
kept with `align_stage_keep(curve)` goes on a shelf outside the project;
`align_stage_shelf()` lists the shelf's curves with their scan, project and
date, and their paths there go in `align_stage_curve`'s `curves` from any
later project; a file there it cannot read as a whole turn's curve is not
listed, and `left_out` names it with the reason.

Check the result before deciding from it: a curve measured on the odd frames
should sharpen the even frames and reversed should blur them, and 0.8× and
1.2× should fall below 1×. Carry a curve to other frames by its `dy_smooth`
and `dx_smooth`: a frame's own shift belongs to that frame alone. On the 261031 Quartz scan (center 1055.5 to
1046.76, rings 1047.76, focus +628%) those gave +628%, -67%, +446%, +628%, +495%.
Fit tilt and roll last, on the corrected scan: `align_tilt_scan(new_tag)`,
then `align_roll_scan(tag, curve)` with the loop's or the climb's `curve`; a
resolved verdict's `roll_deg` is the detector's, decided once for the
project with `geometry_decide`, and a railed one means moving the range.
`align_roll_apply(tag, curve, new_tag)` is then the loop's next round with
that roll, in one job: the moved and turned frames as `new_tag`, reconstructed
at the curve's `next_center_px` and tilt. Another group needs no roll scan:
run its loop or climb with `roll_deg` the project's roll, which measures and
writes the frames turned by it and finds the center at that roll. That
center is recorded as the moved scan's own: original frames keep focusing at
their old peak.
That one pass keeps a center found at the wrong roll: the center follows the
roll its curve was measured at. `align_geometry_loop(tag, volume, new_tag)`
repeats the curve and the roll scan in one job until the roll stops moving:
use it when a roll scan finds a roll the curve was not measured at, from a
volume at a tilt decided by eye, on a group whose z band is decided. After a
roll scan, start it at the roll found: that roll as `roll_deg`,
`align_roll_apply`'s `volume_out` as `volume` and the pass's curve as
`seed`. A cycle is the curve and the center at its roll (`method` climb, or
rounds), seeded with the curve of the cycle before, then a roll scan on the
frames moved by it: `points` rolls `roll_step_deg` apart around its own, a
railed range moved to around its best value up to `max_moves` times. The
ranges so reach 1.2° from the cycle's roll at the defaults, and a roll
within a step of that end stays railed. It costs that curve job and a
full reconstruction of every roll scanned, each a resampling of the frames
besides. The roll moves only on a resolved verdict that beats the cycle's
own roll by `min_move_gain`. `cycles` holds each cycle's `center_px`,
`band_focus` and its `roll` scan with its verdict; `new_tag`, `volume_out`,
`center_px`, `tilt_deg` and `roll_deg` are the last cycle's. Read each
cycle's `roll.verdict`, and its `tilt.verdict` when the tilt is scanned,
before trusting the values. `converged` is the roll's, and a scanned
tilt's, not the curve's: read the last cycle's `curve_converged` before
keeping its curve with `align_stage_keep`. Not `converged` with the roll's
scan left railed means the scan stopped short of the roll: start again with
`roll_deg` the value of `cycles[-1].roll.values_deg` with the best `focus`
and a `volume` at that roll (`align_roll_apply`'s), or with a wider
`roll_step_deg`. Decide the roll it ends at as a roll scan's.
The loop leaves the tilt at the volume's. With `tilt_step_deg` a cycle also
scans the tilt, before the roll, and the tilt moves as the roll does, on a
resolved verdict that beats the cycle's own tilt by `min_move_gain`; the
next cycle starts there: that is the focus's pick, not a decision (§4). Read
artifacts/<new_tag>_cycle<k>-tilts.h5 as a tilt scan's and decide the tilt
by eye, with `geometry_decide`; do not follow a railed tilt range.
Another scan's curve does not transfer: Quartz's took Tape -11% at Tape's
first center and +0.05% at its loop's, where Tape's own curve gave +284%,
though the two correlate 0.93 in dy and 0.84 in dx.

### Laminography 3D-XANES: the light, and the map after the stack

A thick sample's darkest rays carry light that skipped the sample, which
squashes the white line there. `energy_light(tag, new_tag, fraction)` takes
`fraction` x the mean dark-subtracted flat off every projection and flat
frame of an energy's final scan; `new_tag` takes its place in the series.
State `fraction` for the setup (BL7C's 0.002 at 2 mm is a bound from its
darkest pixels) and take the same off every energy (energy_register refuses
a series lit at some alone), reconstruct with the same center and recipe,
then register and stack. `energy_series(tags: [tag], series, energies_ev:
[E], replace: true)` puts the scan the light was taken off back. The fit's template must come from the corrected data, as
`chem_shift`'s own does. For a map's finals, `align_loop_report(volumes,
gate: true, strict: true)` counts a loop only when both updates are under
the limit.

Segment before any step that takes `table`: a table made again asks for
every step after it. The maps hold the particles that lie whole in the disc
`particles_segment` looked in, `field_frac` of the half width (default 0.84):
where `volume_valid_fov`'s `r_lateral` is wider, segment with `field_frac` =
`r_lateral` over the half width (0.95 on BL7C's 2 mm scans: 644 whole
particles for 493). Look at its labels over the volume: where faint smear is
labelled too, as a sparse powder's can be, segment with `by_otsu: true`; where
only grains brighter than the particles are, with `false`.

A place measured more than once without taking the sample off is averaged
voxel by voxel. Tag each run as its own series (the same energies to 0.1 eV,
the same light taken off, reconstructed by the same recipe from as many
angles); register, stack and table only the first, then for every other run
`chem_place(series, table, repeat)`, and once `chem_repeats(series, table,
repeats: [...])`; `chem_correct(..., source: "repeats")` goes on from the
average. Read
`residual_vox` and `left_rms_vox` of chem_place (under about 0.4 voxel on
BL7C's thick sample) and its `grey` (within a few per cent of 1: else the
runs were not measured or reconstructed alike), `sharp` and `agrees` of chem_repeats: not
`sharp`, the runs are not on one grid; not `agrees`, one stands out: look at
which (`held_out`) and at its `grey`. Measure the energies of a repeat in another order
than the first run's, so that what drifts in time does not follow the energy
in both; then give chem_place `line: false`.

The missing cone takes the mean of the layer's planes (the air reads minus
their mean spectrum, low-density voxels read reduced), and particles move between
the energies of one run (bottom and top surfaces read opposite edge
shifts). After `particles_table` of the stack, and the steps above:
1. `chem_correct(series, table, source)`: the air at 0 per energy and height
   along the layer (`layer_slope`: the plane through the particles, where it
   brings the air closer to 0 than a level per slice does; 0, 0: per slice,
   or with `plane_air: false` on energy_stack's stack not asked, and
   chem_shift then asks the air itself; with `source: "repeats"` it is the
   average's; `layer_air` has that plane and what either leaves of the air),
   and, with `align`, every particle moved back onto the reference energy
   (default "none": none moved). `source` names the
   stack corrected: `"stack"` (energy_stack's, the default) or `"repeats"`
   (chem_repeats' average); a step made again asks for those after it.
   `thin_air_slices` should
   be 0 and `layer_held` true: false, stack a thicker z range (with
   `layer_margin_slices` None, the stack has no slice in the full disk:
   stack a z range inside it, where the volume has one); None, a shift went
   unmeasured (`shift_median_vox` None at an energy, or `align` "none") and
   only the room it needs would tell. `align` "per_energy" (BL7C's method
   v1) keeps only about half of a real top/bottom gradient: with it, give
   top/bottom differences as lower bounds.
2. `chem_shift(series, table)`: dE per voxel by one template moved along
   energy, on the particles whole in the valid region (`dropped_particles`
   were cut, `empty` labels have nothing under them). Read
   `bottom_minus_top_ev` first (about 0 before any rim, core or cap is
   read), then `cap_depth` (S, A),
   `motion_pattern` and `density_slope_ev`; `v1_checks`, with
   `bl7c_v1: true`, is BL7C's pass/fail,
   None where a slope is within its noise of 0 but not under its bound (or
   A_slope has no plain-stack slope: run `chem_shift(..., corrected=False)`
   first, on the same table, `z_margin_um` and `full_disk`).
   Quote surface numbers from `surface_ev["free"]`.
3. `chem_fit(..., corrected=True)` fits the same corrected stack.

## 7. Methods that failed validation: do not retry

Each was tried on a scan with a known center (396) and did not reproduce it.

| Method | Result | Why it fails |
|---|---|---|
| 0°/180° mirror registration | scattered 395…607 | The tilted axis has a component along the beam, so 180° is not a mirror of the object. |
| 1-D column-profile symmetry of the mean projection | 847 | The sample is wider than the field of view; truncation breaks the 1-D profile's symmetry while the 2-D rings survive it. |
| Sub-sampled (1/3) projections with a fixed z band | monotone surface, argmax at a grid corner | Streaks dominate the focus on a subsample, and a band fixed in z misses the sample when the tilt moves it. |
| A wide (center, tilt) grid to find the answer | three lobes, the wrong one highest | Both responses are broad; a wide grid finds a wrong answer, not a faster one. |
