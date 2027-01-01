# Tomo-Pal 설계

BL7C laminography 재구성 전 과정(import → 정렬 → 재구성 → 검증 → export)을
Qt GUI와 MCP 서버로 감싼다. 2D/3D viewer는 napari를 임베딩하고, 1D curve는
silx를 쓴다(§6). 계산은 tomoxide(Rust)를 PyO3로 호출하고, 앱 골격은 TXM-Pal과
같다(PySide6 + Qt Designer `.ui`, maturin 빌드 Rust core).

원본 과정: `~/work/261003_Lamino_test/tomoxide/` (`README.md`,
`PROCESSING.log`, `build_*.py`, `ring_center.py`, `compare_*.py`,
`inspect_volume.py`, `export_*.py`, `view3d.py`, `fly/run_finals.sh`)와
tomoxide `docs/LAMINOGRAPHY_ALIGNMENT.md`.

## 1. 원칙

- **op 하나 = 분석 기능 하나, 구현은 한 곳.** 모든 분석은 `tomo_pal.ops`
  registry의 op로만 존재한다. GUI, MCP, CLI는 같은 dispatcher를 부르는 얇은
  adapter다. MCP tool 목록은 registry에서 생성하므로 "모든 분석 기능을 MCP로"는
  관례가 아니라 구조로 성립한다(§9 coverage test).
- **일반 알고리즘은 tomoxide, BL7C 형식은 `tomo_pal_core`, 표시(window,
  montage, PNG)는 Python.** tomoxide CLI·tomoxide-gui와 공유할 수 있는 커널은
  앱에 두지 않는다.
- **결정은 project 파일 한 곳.** center는 scan의 속성이다: scan마다 자기
  frame에서 읽고, 다른 scan의 것을 물려받지 않는다(261209 NCM needle: 한 mount의
  17개 에너지가 817.0–821.5 px로 갈렸고, 기준 에너지의 822로 모두 재구성하자
  자기 center가 821.5인 에너지는 0.10 voxel, 817–818.5인 에너지는 0.57–1.53
  voxel로 정합됐다). shift curve도 잰 scan의 것만 그 scan에 쓴다. z-band는 mount
  group의 속성이고, tilt와 roll은 stage와 detector의 것이라 프로젝트에
  하나(`[geometry]`)다(261031: tilt는 Quartz, Tape 모두 20°, center는 1047.00과
  1047.93 px). GUI·MCP·job 모두 같은
  `project.toml`을 읽고 쓴다.
- **단위는 하나.** center는 항상 full-res(bin 1) detector column `center_px`로
  저장한다. bin b 파일용 값 `c_b = (c_full − (b−1)/2)/b`는
  `units.center_for_scan(scan, c_full)` 한 함수만 계산하고, b는 project에 기록된
  scan의 `bin`이다. import가 자기 binning을 기록하고, adopt는 h5의 `/tomo_pal`
  group에 `binning` attribute가 있으면 그 값과 대조한다(README의 "bin-2 504 = full
  1008.5" 수기 환산 제거). tilt는 tomocupy `--lamino_angle` 규약
  `phi = π/2 + tilt·π/180`. z-band는 읽은 볼륨의 rows로 그 볼륨의 bin, tilt,
  depth와 함께 저장하고, 다른 tilt의 볼륨에는 `units.band_for`가 tomoxide
  `SampleBand::at`으로 detector row를 거쳐 옮긴다.

## 2. 원본 과정 → op

| 원본 | op | 비용 | 구현 위치 |
|---|---|---|---|
| metadata.txt / scan `.dat` 해석 | `scan.discover` | instant | core `bl7c` |
| `build_step_bin2.py`, `build_step_h5.py`, `build_fly_h5.py` | `scan.import` | job | core `bl7c` |
| 기존 h5(위 스크립트 산출물) 편입 | `scan.adopt` (bin 명시) | instant | Python |
| mount 분류(f360 ≠ step/f180) | `scan.assign_group` | instant | Python |
| XANES 에너지별 scan 묶기 | `energy.series` | instant | Python |
| 기준 에너지(REF) 결정 | `energy.reference` | instant | Python |
| zone plate 배율, 광축 | `energy.optics` | instant | Python |
| E별 frame을 기준 E 배율로 | `energy.apply` | job | tomoxide `warp_frames`, `move_frames` |
| 광학계가 모든 픽셀에 더하는 빛(open beam의 `fraction`)을 투영과 flat에서 빼기(재구성 전; 두꺼운 시료의 어두운 광선에서 white line이 눌리는 것) | `energy.light` | job | Python |
| 이전 버전에서 h5가 지워져 기록되지 않은 scan의 뺀 빛을 사용자가 말하기 | `energy.state_light` | instant | Python |
| E별 최종 볼륨을 기준 E 볼륨에 3D 정합 | `energy.register` | job | sitk-rs (`register_volume`) |
| 정합된 E별 볼륨 stack(`final_recon.py` 출력) | `energy.stack` | job | Python |
| voxel별 edge jump, e50, white line, 농도(`xanes_fit.py`) | `chem.fit` | job | Python |
| 라미노 3D-XANES: 같은 자리를 다시 잰 series를 입자마다 이 series의 grid로 옮기기 | `chem.place` | job | Python |
| 라미노 3D-XANES: 여러 번 잰 series의 voxel 가중 평균 | `chem.repeats` | job | Python |
| 라미노 3D-XANES: 층의 평균 손실(공기를 0으로)과 E 사이 입자 이동을 고친 stack | `chem.correct` | job | Python |
| 라미노 3D-XANES: 템플릿 이동 dE(voxel·입자), 유효 영역 안만, 이색성이라 부르기 전의 점검 | `chem.shift` | job | Python |
| 기준 E 볼륨을 입자로 나누기 | `chem.particles` | job | Python (scikit-image watershed) |
| E별 선형 이색성 계수(frame에서) | `chem.texture_spectrum` | job | tomoxide `LaminoReprojector` |
| 위 둘과 이색성을 뺀 fit(`chem.fit`의 `dichroism`)을 잇기 | `chem.texture` | job | Python |
| 입자 분할(흡수단 아래 CT, 작은 입자, 속 빈 핵 제외 고체 마스크) | `particles.segment` | job | Python |
| 입자별 스펙트럼(index, E05, E08, Ni 점프, NCM 판정) | `particles.table` | job | Python |
| 다른 상태의 같은 입자: 같은 자리 판정, 화학 변화, 입자 자신의 이동 | `particles.pair` | job | Python |
| 원본 projection 확인 | `raw.frame` | instant | tomoxide `read_h5_frame` |
| 360° 평균 projection | `raw.mean_projection` | interactive | tomoxide `mean_projection` |
| ALIGNMENT §5 각도 범위 확인 | `raw.range_check` | instant | Python |
| proj0 vs proj@360 drift (−6 px) | `raw.drift` | interactive | tomoxide `register_shift` |
| 인접 projection flow tilt (τ = 19.4 ± 1.5°) | `raw.tilt_flow` | interactive | tomoxide `estimate_tilt_flow` |
| `ring_center.py`, `align --rings_only` | `align.rings` | interactive | tomoxide `find_center_rings_from_mean` |
| tomopy `find_center_vo`/`find_center`/`find_center_pc` (tomo) | `align.center_estimate` | interactive | tomoxide 같은 이름 |
| 360° tomo: 두 반바퀴를 따로 재구성해 일치하는 center (`ct_auto` halves, 261129 YH) | `align.center_halves` | job | `Stack.select` + `Stack.band` |
| `align` center sweep | `align.center_sweep` | interactive | tomoxide align (T1) |
| `align --tilt_width`, `compare_tilts.py` | `align.tilt_scan` | job | tomoxide `lamino_tilt_scan` |
| `compare_centers.py` | `align.center_compare` | job | tomoxide recon + Python montage |
| 단일 slice 미리보기 | `recon.preview` | interactive | tomoxide (T1 params) |
| 알고리즘 비교(parzen/shepp/ramp/Paganin/vo-all) | `recon.compare` | job | tomoxide + Python CNR |
| even/odd projection split | `recon.split` | job | tomoxide |
| `recon`, `fly/run_finals.sh` | `recon.run` | job | `tomoxide` CLI subprocess |
| `inspect_volume.py` focus-by-z | `volume.focus_by_z` | interactive | tomoxide `focus_by_z` |
| slice 보기 | `volume.slice` | instant | h5py lazy |
| ortho 보기 | `volume.ortho` | interactive | yz 평면은 볼륨의 모든 행을 읽음 |
| valid FOV | `volume.valid_fov` | instant | tomoxide `Geometry::valid_fov` |
| `export_tiff.py` | `export.window`, `export.tiff16` | interactive, job | numpy + tifffile |
| `export_bin.py` | `export.bin` | job | numpy, h5 → h5 float32, 16-bit TIFF → 16-bit TIFF |
| `view3d.py` MIP | `export.mip` + GUI 3D 탭 | job | numpy |
| PROCESSING.log 수기 기록 | dispatcher 자동 기록, `log.tail` | instant | Python |
| 결정 기록 | `scan.decide`, `group.decide`, `geometry.decide` | instant | Python |

op 비용 등급: **instant**(<0.2 s, 호출 스레드), **interactive**(수 초, 프로세스
안 GPU; 취소는 다음 progress 호출에서 듣고, tomoxide 호출 안에서는 `CancelToken`을
받는 center sweep만 듣는다), **job**(분 단위, 별도 프로세스). 등급은 op 선언에
고정한다.

## 3. tomoxide 선행 작업

Tomo-Pal은 tomoxide 커밋에 pin된다(§8 submodule). 아래가 먼저 들어가야 한다.

**T1 — align/recon 조립을 library로 (구조, 완료).** 조립 로직이 CLI 바이너리에만
있었고 tomoxide-gui가 복제했다. PyO3가 세 번째 사본이 되면 안 된다. 지금
Config→`ReconParams`/prep/algorithm은 `tomoxide::config::Config`(`recon_params`,
`prep`, `algorithm`)에, sweep과 grid는 `tomoxide::align`(`PreppedStack`, `grid`)에
있고 CLI, tomoxide-gui의 Tune 미리보기와 core가 이것을 부른다. `tomoxide::align`은
v0.8.0에, `Config` 메서드와 `PreppedStack` 재구성은 v0.9.0에 있다.

**T2 — lamino fourierrec y-flip.** USFFT divker2d가 tomocupy의 `n1-ty-1` 행을
그대로 써서 linerec/fbp와 y가 뒤집혀 있었다. tomoxide `15808c6`에서 고쳤고 GUI는
뒤집지 않는다. tomocupy 출력은 이제 y가 반대다. 261003의 `final_*fourierrec*`
볼륨은 고친 빌드로 다시 만들었다(PROCESSING.log 2026-10-29).

**T3 — 일반 커널 공개** (branch `feat/lamino-kernels`).

- `register_shift(reference, moving, backend, upsample) -> (dy, dx)`:
  `find_center_pc` 내부 phase correlation.
- `find_center_rings_from_mean(mean, backend)`: row band는 Python이 mean
  projection에서 잘라 넘긴다(ring_center.py의 quarter-band 일관성 확인).
  `find_center_rings`는 이것의 wrapper.
- `focus_by_z(vol) -> Vec<f64>`: slice별 focus. `lamino_tilt_scan`,
  `PreppedStack::center_sweep`과 공용.
- `Geometry::valid_fov(depth) -> ValidFov { r_lateral, radius[z] }`,
  `full_z()`: `r(h) = min(min(c, W−c), (H/2 − |h|·cos t)/sin t)`.
- `estimate_tilt_flow(tomo, theta, backend) -> TiltFlow`: 인접 projection 쌍의
  vertical flow를 `dz = sx·x + sz·y + c`로 적합해 tilt, roll, axis와 쌍별 값을
  낸다. center는 입력이 아니라 출력. step1000_bin2: 19.40 ± 1.46°, axis
  478.8 ± 74.8(Python 원본과 쌍마다 일치).

## 4. Rust core `tomo_pal_core`

maturin cdylib, `abi3-py312`, feature `cuda`를 tomoxide로 전달. 의존: tomoxide
(path, submodule), pyo3, numpy(rust-numpy), tiff, rayon.

- `bl7c`: scan 탐색(NFD 폴더명 그대로 처리), `metadata.txt` JSON과 `.dat`
  header/column 해석, import. step: theta = `.dat` 앞 N행, flat = 뒤쪽 행. fly:
  `theta = linspace(0, R, N, endpoint=False)`, `R = round(N·speed·exptime)`,
  R ∉ {180, 360}이면 거부. TIFF exporter가 없을 때의 fly 폴더(`metadata_from_db.txt`
  + 카메라 h5 `TOMO__*.h5`, `FF_bff__*.h5`, `FF_aff__*.h5`, frame은
  `entry/data/data`)도 같은 fly scan으로 읽는다: 파일 이름 순서의 frame 순서가 TIFF
  사본의 `TOMO_00000.tif`… 순서와 같고, flat은 TIFF든 h5든 `FF_bff_*`·`BFF_*`·그 밖의
  `FF_*`가 scan 앞, `FF_aff_*`·`AFF_*`가 scan 뒤다. 각도는 metadata에서
  (h5의 SampleRotation은 0). dark = 0, b×b mean binning, saturation 수 보고, h5의
  `/tomo_pal` group에 attribute `binning, source, energy_ev, kind` 기록. 출력
  경로가 raw root 아래면 거부. 출력은 `artifacts.written`의 `.<stem>.part<suffix>`에
  쓰고 rename하므로 실패나 취소 뒤에 반쪽 파일이 남지 않는다. `scan.import`는 project당 하나씩
  (`.import.lock`) 돌며, tag 확인부터 commit까지 그 lock 안에 있다.
- `bind`: tomoxide align API(`PreppedStack`, ring, register, `judge_sweep`)와
  필요한 projection만 읽어 prep하는 `prep::frames`의 얇은 wrapper. 무거운 호출은
  `py.detach`로 GIL을 놓는다. center sweep은 `CancelToken`을 받아 filter tile과
  angle chunk 사이에서, tilt scan은 tilt, stage chunk, 출력 tile 사이에서
  멈추고, tilt scan은 tilt마다 부르는 callback이 예외를 내도 멈춘다. import progress callback은 GIL을 다시 잡고 호출하며 10 Hz로
  제한한다. 배열은 numpy로 복사해 반환한다(numpy crate의 ndarray 0.17과
  tomoxide의 0.16이 달라서; 프로세스 안에서만, MCP로는 나가지 않는다).
- 오류는 `TomoPalError` 하위 예외로 변환하며, guard 거부는 `Refused`(이유
  문자열 포함)로 구분한다.

## 5. Python 계층

```
tomo_pal/
  ops/registry.py   @op(name, cost, params: pydantic, result: pydantic)
  ops/{scan,raw,align,recon,volume,export,group}.py
  dispatch.py       유일한 실행 경로: 검증 → GPU lock → 실행 → 로그 → artifact
  project.py        project.toml 소유자
  units.py          center/z 단위 변환의 유일한 위치
  jobs.py           job 프로세스 생성/상태/취소
  render.py         window(pct), grid, PNG
  gui/  mcp/  cli.py
```

**dispatcher.** 모든 op 호출은 `dispatch.run(op, params, caller)`를 지난다.
여기서 params 검증, 출력 경로가 `work_dir` 아래인지 확인, 덮어쓰기는
`overwrite=true`일 때만(scan의 h5는 그 scan을 쓰는 op만), op의 `prepare`(GPU가 필요 없는 준비, 예: recon.run의
CLI 빌드), GPU lock, 실행, `log.jsonl` 기록(op, params, 결과
요약, artifact, 소요 시간, caller=gui|mcp|cli, tomoxide 버전)을 한다. 기록이
dispatcher 안에 있으므로 어떤 op도 로그를 건너뛸 수 없다. job 제출도 같은
`dispatch.logged`로 기록되어, 제출에서 거절된 호출은 refused/invalid로, 받아들여진
호출은 job id와 함께 queued로 남는다. 생략할 수 있는 출력
경로(`OptOutPath`)는 op의 `default_out`이 params로 이름을 짓고(예: §5의
`final_…` 규칙), 그 이름도 같은 경로 검사를 거친다. 다음 op가 series 이름으로 찾아
읽는 파일(energy.register, energy.stack, chem.particles, chem.texture_spectrum,
chem.fit, chem.place, chem.repeats, chem.correct, chem.shift의 결과)은 `out`을 받지 않고 `also_writes`가 정한
한 자리에만 쓴다. 다른 이름으로 쓰면 다음 op가 그 자리에 남은 이전 파일을 읽었다. project가 정하는 기본값(group의
center와 tilt, `[recon]`)은 op의 `bind`가 검증 때 params에 채운다. 그래서 job은
제출된 값으로 돌고, 이름도 그 값으로 짓는다.

**export.** 스크립트의 파일을 만든 numpy와 tifffile을 그대로 쓰고, h5 볼륨(bin
1에서 36.5 GB)은 256 MB band 단위로 읽는다. `export.tiff16`은 z 범위를 그 범위
8번째 slice마다의 p0.1/p99.9 window로 16-bit에 대응시키고 window와 z 범위를 page
0 description에 적는다. 261003의 z380-700 TIFF가 남아 있을 때 그것과 byte 단위로
같았다. z 범위 기본값은
볼륨 provenance의 scan이 속한 group의 z_band를 그 볼륨의 tilt와 depth로 옮긴 것이며
(`units.band_for`), bin이 다르면 그 범위의 full-resolution row를 담는 row로 옮긴다.
`export.bin`은 h5를 2×2×2 평균한 float32 h5(3D 탭의 bin-4 볼륨)로 쓰고,
provenance의 bin을 두 배로 적는다. 16-bit TIFF는 export_bin.py처럼 평균을 버림한
16-bit ImageJ TIFF로 쓰며, 노트북용 TIFF는 `export.tiff16` 결과의 `export.bin`이다.
261003의 bin-4 TIFF가 남아 있을 때 그것과 byte 단위로 같았다.

**project.toml** (work_dir 루트; work_dir은 이 파일이 있는 폴더이며 따로 저장하지
않는다):

```toml
[project]
raw_root = "/path/to/raw"
revision = 17

[geometry]                      # 모든 group에 하나: stage tilt, detector roll
tilt_deg = 20.0
roll_deg = -0.23                # align.roll_apply의 기본 roll
decisions = [ { field = "tilt_deg", value = 20.0, by = "user", evidence = ["artifacts/…png"], method = "eye" } ]

[[group]]                       # mount = sample band를 공유하는 scan 집합
name = "mountA"                 # step1000, step800, f180 *
z_band = { z = [390, 1089], bin = 2, tilt_deg = 20.0, depth = 1090 }   # 읽은 볼륨의 rows
decisions = [ { field = "z_band", value = { … }, by = "user", evidence = ["artifacts/…png"], method = "eye" } ]

[[scan]]
tag = "step1000"
kind = "step"
raw = "360도 step/Step_N1000_0p18s_proj"   # 실제 NFD 이름을 그대로 저장
h5 = "h5/step1000_bin2.h5"
bin = 2
group = "mountA"
center_px = 1008.5              # full-res, 이 scan의 것
decisions = [ { field = "center_px", value = 1008.5, by = "user", evidence = ["artifacts/…png"], method = "rings", note = "…" } ]

[recon]                         # tomoxide Config 필드 그대로; job이 top-level TOML로 떼어 CLI --config로 넘김
algorithm = "fourierrec"
filter_name = "parzen"
dtype = "float32"
```

`[recon]`은 recipe(tomoxide `Config` 필드 표)의 기본값이다. 새 project는 261003
시험이 고른 위 recipe(`project.RECIPE`)로 시작한다(tomoxide 자체 기본 알고리즘은
fbp다). scan, geometry,
출력(`file_name`, `rotation_axis`, `lamino_angle`, `output`, `save_format`,
`backend`)은 Tomo-Pal이 정하므로 recipe에 있으면 거부한다. 나머지는
`_core.recipe_config`가 재구성과 같은 규칙으로 검사한다: `Config`에 없는 필드도
거부한다(serde는 모르는 필드를 버리므로 오타가 기본값으로 돌게 된다).

쓰기는 `Project.commit(mutation)` 하나다: flock → 다시 읽기 → 적용 → revision
증가 → atomic rename. GUI는 `QFileSystemWatcher`로 다시 읽으므로 MCP 쪽 결정이
즉시 보인다. 예전 파일의 group별 tilt는 읽을 때 `[geometry]`로 옮긴다(group마다
다르면 거부한다). 예전 파일의 group center와 그 결정은 읽을 때 버린다: scan마다
다시 정한다. `scan.decide`, `group.decide`와 `geometry.decide`에는 evidence artifact가
필수이고, 값을 읽은 방법은
`method`(rings/sweep/eye/focus)에 따로 적는다(note는 사람이 읽는 글이다).
`by = "agent"` 결정은 GUI에서 따로 표시되어 사람 확인을 받는다.

**job.** job은 detached 프로세스다. GUI를 닫아도 batch는 계속 돌고, GUI와
MCP가 같은 job을 본다. 상태는 `work_dir/jobs/<id>/state.json`(pid, op, params,
progress, eta, result)에 있다. eta는 진행률로 외삽한 남은 시간이라, 할 일의
양을 시작할 때 모르는 op(`open_ended`: 상한까지 도는 최적화나 round·cycle
loop, 그런 op를 안에서 돌리는 op)의 job에는 없다. Quartz step3600의
`align.curve_climb` job은 level들이 상한보다 일찍 멈춰 406 s에 eta 2219 s를
냈지만 505 s에 끝났다. pid 재사용은 그 프로세스의 마지막 인자가 job
디렉터리인지로 가린다(시작 시각은 시스템 시계를 따라 움직인다). pid와 GPU는 그 job을
띄운 호스트의 것이라(`host`), 프로세스가 사라진 job은 그 호스트에서만 끝난 것으로
적고 취소도 그 호스트에서만 프로세스를 끝낸다.
params와 출력 경로는 제출할 때 검사하고, 대기 중인 job과 같은 출력도 그때 거절한다.
`energy.register`, `chem.fit`, `chem.texture_spectrum`, `particles.table`과
`particles.pair`는 기대는 최종 volume, stack이나 particle table이 없거나 params와
맞지 않으면 bind가 제출에서 거절하고, 돌 때 같은 검사를 다시 한다(texture
spectrum의 particle은 `chem.texture`가 그 사이에 만들므로 돌 때만). GUI는 있는 출력을 덮어쓰지 않는 제출에 그 출력을 마지막으로 쓴 job이 답할 수 있으면
새 job 대신 그 job을 보인다(`jobs.answering`). 그러려면 그 job이 done이고, params가
overwrite만 빼고 같고, op가 돌며 읽는 것이 바뀌지 않았어야 한다: project 파일은 그
job이 끝나며 남긴 그대로(`project_left`, 도는 동안 그 job 말고 아무도 쓰지 않았을
때만 적힌다), scan stack과 입력 파일은 그 job 제출 뒤로. job은 group의 z_band 같은
값을 돌 때 읽기 때문이다. job이 project 파일에 자기 결과를 적어도(`recon.run`의
최종 volume) 그 job은 답한다. job은 마이크로초까지 적은 `created` 순서로 정렬된다.

- `recon.run`은 submodule에서 빌드한 `tomoxide` 바이너리를 절대 경로로 실행한다
  (`--config` = `[recon]`, `--center` = `units.center_for_scan`, `--lamino_angle`,
  `--progress_json`).
- job 프로세스는 `python -m tomo_pal.cli job <dir>`이고 `dispatch.run_job`으로
  op를 돌린다. `tomo-pal run --project P [--gpu N[,M…]] <op> [params.json]`은 job op를
  caller cli인 job으로 제출하고(pool은 `--gpu`의 GPU들, 없으면 셸이
  `TOMOXIDE_CUDA_DEVICES`에 준 장치들의 card, 그도 없으면 project의 GPU 전부), 끝날 때까지 진행률과 `out.log`를 stderr로 보이며 기다린다. Ctrl-C는 그
  job을 취소한다. job은 `out.log`를 다 쓴 뒤에 끝을 적는다.
- 취소는 state.json에 `cancel_sent`를 적는다. 실행 중인 job 프로세스는 0.2초마다
  그것을 읽어 cancel token을 끊고 자기 자식 프로세스를 끝낸다. 아직 op를 시작하지
  않은 job은 프로세스를 끝낸다. op는 다음 progress 호출에서
  멈추고, tomoxide 호출 안에서 10초 넘게 못 멈추면 job 프로세스가 스스로 끝난다.
  그때 finally가 돌지 않으므로, 열려 있는 scratch 파일(`artifacts.scratch`: 모든
  `.part`와 recon.run의 config)은 `artifacts.discard`가 지운다.

MCP 서버와 `tomo-pal run`의 interactive 호출은 도는 동안 `work_dir/calls/<id>.json`에
진행률을 남기고(`calls.recording`), 그 기록을 쓰기 전부터 지운 뒤까지 `<id>.lock`을
쥔다. GUI의 job dock은 그 기록을 job 위에 보이고, 잠금을 잡을 수 있는 기록은 사라진
프로세스의 것이라 지운다. 취소는 `<id>.cancel`을 만들고, 호출 쪽 스레드가 0.25초마다
보고 cancel token을 끊는다. GUI 자신의 호출은 상태 표시줄에 보인다. 그런 호출이
끝나면 dispatcher는 결과를 열린 GUI에 보낸다(`remote.show`, 배열은 `calls/`의 h5
파일로). GUI는 그 op의 탭에서 자기 호출의 결과와 같은 함수로 그리고
(`Tab.on_result`), 그 channel에서 대기하거나 도는 자기 호출의 결과는 버린다. job의
끝은 job 상태로 이미 닿는다. GUI가 Qt thread에서 caller가 gui가 아닌 호출을 하면
`remote.show`가 그 thread를 기다리므로, GUI 코드는 dispatcher를 Runner로만 부른다.
- 완료 시 출력 h5에 `/tomo_pal/provenance`(center_px, tilt, params, source,
  tomoxide 버전, 명령줄)를 쓴다.
- 출력 이름 규칙은 기존 것을 따른다:
  `final_<tag>_bin<b>_c<center>_t<tilt>_<alg>_<filter>.h5`. `<center>`는 bin과
  상관없이 full-res `center_px`이다(`c1008p5`). `recon.run`에 `depth`를 주면
  전체 volume의 가운데 그만큼의 slice만 재구성한다(`--lamino_rh`): 이름은
  `_t<tilt>` 뒤에 `_d<depth>`가 붙고, provenance에 `z0`와 `whole_depth`를 적는다.
- slice 전부와 `exclude_deg`가 남긴 frame 전부로 만든 volume은 그 scan의 최종
  volume이고, project가 scan 기록(`final`)에 그 경로를 적는다. 에너지 정합·texture·
  chemistry는 이 기록만 읽는다(`scans.final_of`). 기록 전에 만든 volume은
  `recon.adopt`로 한 번 적어 준다. `record_final=false`로 만든 volume은 적지
  않는다(기본 이름은 `volume_…`): 최종 volume 옆에 둘 비교용이다. scan 파일을 다시 쓰면 새 기록이라 최종 volume이
  없다. center나 tilt를 바꿔도 새 volume을 만들 때까지 기록은 그대로다. 기록된
  파일은 그 scan의 최종 volume을 새로 만드는 `recon.run`만 다시 쓴다: 다른 op의
  출력이면 overwrite여도 거부된다(`dispatch.refuse_record`, scan 파일과 같은 규칙).
  읽을 때도 `recon.adopt`와 같은 검사(`scans.why_not_final`)를 거친다: 앱 밖에서
  바뀌어 그 scan 전체의 volume이 아니게 된 파일은 이유와 함께 최종 volume이 없는
  것으로 본다.

**GPU.** GPU마다 `/var/lock/tomo-pal/gpu<N>.lock`을 exclusive flock으로
잡는다(logout에도 남고 machine의 모든 사용자가 같이 쓴다; `/var/lock`이 없으면
`$XDG_RUNTIME_DIR/tomo-pal`). `/var/lock`은 있는데 이 디렉터리를 만들 권한이 없으면
사용자별 디렉터리로 물러나지 않고 거절한다(다른 사용자가 못 보는 lock은 GPU를 잡지
못한다): 관리자가 `install -d -m 1777 /var/lock/tomo-pal`로 만들거나(재부팅 뒤에도
남기려면 tmpfiles.d에 `d /var/lock/tomo-pal 1777 root root -`), 모든 사용자가 함께 쓰는
다른 디렉터리를 `TOMO_PAL_GPU_LOCK_DIR`로 준다.
GPU op와 GPU job이 잡을 수 있는 GPU는 project의 `[gpu] cards`이고, 없으면 기계의
GPU 전부다(`dispatch.allowed_gpus`; Batch 탭의 checkbox나 `project.gpus` op로
바꾼다). 이 중 프로세스의 CUDA가 보이는 것만 잡고, 셸이 `TOMOXIDE_CUDA_DEVICES`를
주면 그 장치들의 card로 더 좁힌다. 예전 파일의 `interactive`와 `batch`는 읽을 때
둘을 합친 `cards`가 되고, 둘 다 기본값(0, 1–3)이면 전부가 된다. GPU에 고정해 뜨는
프로세스는 없다: GUI, MCP 서버, `tomo-pal run`의 dispatcher가 GPU op마다 그 목록에서
지금 빈 GPU를 잡고(slot 0을 모든 GPU에서 먼저, `dispatch.gpu_lock`; `gpu_wait_s`
동안 기다리고 그 뒤 거절한다. GUI용으로 따로 남겨 두는 GPU는 없다), op를
`_core.Devices` 블록 안에서 돌린다. 그 블록은 tomoxide의 `DeviceScope`로 이 스레드와
tomoxide가 그 일에 띄우는 스레드의 CUDA 일을 잡은 GPU에 둔다. 블록 밖의 GPU 일은
core가 거절한다(잠그지 않은 GPU에서 돌 것이므로). GPU 없이도 되는 일(chem.fit의
median)은 op의 GPU, 없으면 지금 빈 GPU를 잡고(`Context.spare_gpu`), 그도 없으면
CPU에서 한다.

GPU job은 제출 때 잡을 수 있는 GPU를 `pool`에 적고(`--gpu`로 준 것, 없으면
`allowed_gpus`), 시작할 때 GPU를 잡는다(`jobs._take`). 기계 하나의
`take.lock` 아래에서 pool 중 지금 잠글 수 있는 GPU만 잡고 그중 `jobs.share`만큼
남긴다. 기다리며 쥐는 lock이 없으니 동시에 시작하는 두 job이 서로를 기다리지
않는다. `share`는 빈 GPU를 지금 시작할 수 있는 대기 job과 고르게 나눈 몫이되, 각
job은 쓸 수 있는 수(`Op.max_gpus`, 없으면 1)까지만 갖고 그보다 적게 쓰는 job이
남긴 것은 다른 job들이 나눈다. 대기 job은 이 host의 같은 project에서 아직 GPU를 잡지
않았고 pool이 빈 GPU와 겹치는 job이고, 고르게 나눠 남는 것은 시작하는 job이
가진다. 혼자면 쓸 수 있는 만큼 다 잡고, 한번 잡은 GPU는 끝날 때까지 늘거나 줄지
않는다.
잡은 GPU는 state의 `gpus`에 적고, job 프로세스는 그 lock 파일들을 연 채로
`TOMOXIDE_CUDA_DEVICES`를 그 GPU들의 CUDA 번호(`gpus.device`, CUDA가 보이지 않는
card는 거절) 목록으로 하여 자신을 다시 실행하고(`jobs._hand_over`; Windows에서는
자식으로 띄우고 lock을 쥔 채 기다린다), 그 프로세스가 op를 돌린다. lock은 그
프로세스가 어떻게 끝나든(정상, 실패, 취소, 죽음) 끝날 때 풀린다. op의
`prepare`(recon.run의 CLI 빌드)는 GPU를 잡기 전에 돈다(`dispatch.prepare_job`).

`Op.max_gpus`는 call의 recipe, geometry와 scan의 크기로 tomoxide가 일을 나눠
실제로 빨라지는 GPU 수를 센다(`align.recon_gpus`). tomoxide는 여러 장치에 나누는 일을
한 규칙으로 나눈다: 장치마다 `MIN_PART_WORK`(출력 voxel × 투영 수로 2²⁸) 이상이
돌아갈 만큼만 나눈다. RTX 5000 Ada에서 pouch scan(1800장, 1024²)을 CLI로 잰 결과:
laminography fbp는 44°에서 한 장 28.6 s, 두 장 23.2 s, 세 장 21.4 s였다. 그래서
laminography의 fbp·linerec은 행이 장치마다 `MIN_PART_WORK`를 줄 만큼 세고, 실제
크기면 빈 GPU 전부다. laminography fourierrec(project 기본값)은 나뉘어 세 장이 각자
일했지만 한 장부터 세 장까지 20 s 그대로였고, 2048²에서는 host 경로로 한 장에서
돌았다(116 s). parallel-beam CLI stream은 fbp 약 6.5 s, fourierrec 약 6.9 s로 장 수와
상관없었다. CLI는 h5 출력을 process로 shard하지 않는다(TIFF만). paganin을 켠
parallel-beam fbp·linerec CLI는 행마다 나뉘어 RTX 5090 두 장에서 1024×1024가 17.5 s에서
14.1 s였다. 프로세스 안의 parallel-beam fbp(8행 chunk, 3.9 s → 4.1 s), gridrec(96 s →
101 s), laminography sirt(각도를 나눠 23 s → 32 s)는 RTX 5090 두 장에 나뉘지만 빨라지지
않았고, lprec과 프로세스 안의 parallel-beam fourierrec은 나뉘지만 재지 않았다. 이들은
하나로 센다.

band focus는 band의 행을 장치마다 나눈다. 같은 scan의 200-slice band에서 한 번의
계산이 한 장 1.98 s, 두 장 1.38 s, 세 장 1.22 s였고, `align.curve_climb`은 그 band에서
한 장 618 s, 두 장 495 s였다. `align.curve_loop`은 round 대부분이 한 장에서 도는
reprojector라 201 s와 190 s였다. 그래서 climb(과 climb으로 도는 holdout·geometry
loop)은 tomoxide가 나누는 만큼, 많아야 두 장(`curve.CLIMB_GPUS`)을 잡는다. job은 잡은
GPU를 끝까지 쥐므로 나머지는 GUI와 다른 job에 남긴다.

그래서 `recon.run`, `recon.compare`, `recon.split`, `align.angle_sweep`,
`align.roll_apply`는 recipe와 크기가 위에 들 때, `align.curve_climb`,
`align.curve_holdout`, `align.geometry_loop`은 climb으로 돌 때 여러 GPU를 잡는다.
`align.center_halves`(parallel-beam band), tilt·roll scan(fourierrec 고정),
`align.center_compare`, `align.curve_measure`(reprojector), `align.curve_loop`,
texture op(reprojector, `median3d`)는 GPU 하나를 잡는다.

## 6. GUI (napari + silx)

TXM-Pal 구조를 따른다: `gui/ui/main.ui`(Designer), worker thread →
`silx.gui.utils.concurrent.submitToQtMainThread`. 한 channel의 호출은
latest-wins이고, 버튼으로 낸 호출은 그 channel에서 도는 호출을 취소할지 묻는다.

**agent 명령.** agent는 MCP `gui_*` tool로 이 창의 탭을 바꾸고, project tree에서
group·scan·volume을 클릭처럼 고르고, viewer camera와 graph 범위를 맞춘다
(`gui/remote.py`). 아무것도 보이지 않는 viewer와 graph는 거절한다. project마다
`$XDG_RUNTIME_DIR/tomo-pal/gui-<hash>.sock` 하나를 그 project의 lock을 쥔 GUI가
열고(`tomo_pal.remote`), 명령은 Qt thread에서 돈다. 이렇게 정한 camera는 canvas가
처음 그려질 때의 refit에 덮이지 않는다.

agent는 사용자가 쓰는 조작도 그대로 쓴다(`gui/controls.py`). `gui_controls`는 탭 하나의
버튼·입력칸·표를 사용자가 읽는 이름(버튼 글자, 칸 바로 앞의 label, 줄 첫 칸이면 form 줄의
label)으로, 그 칸이 보이는 값은 빼고 나열한다. 두 번 나오는 이름은 숨은 것까지 세어 section
제목(단계 번호 없이)을 앞에 붙이니, 값이나 workflow가 바뀌어도 이름은 그대로다. `gui_set`,
`gui_press`, `gui_table`이 그것을 사용자의 손처럼 움직여 클릭과 입력에 걸린 slot이
돈다. 탭이 연 dialog는 그 탭의 것이고, 탭 밖의 것(메뉴, workflow 전환, job 표)은
scope `Window`다. op의 메시지, 오류, 경로처럼 코드 밖에서 온 글은 label에 plain text로
보이고, 굵게나 색을 입히는 label(`badge`)에서는 `gui/text.py`의 `esc`로, tooltip과
message box에서는 `as_is`로 넘겨 그대로 보인다. `gui_controls`의 `says`와 `tip`은 Qt가
그리는 대로 읽어 사용자가 보는 글과 같다. napari와 silx의 자체 도구는 control이 아니다: viewer의 것(drag mode, 2D/3D, grid, 축 순서)은
`gui_view`가, graph의 것(log 축, grid)은 `gui_graph`가 정한다. 창이 사용자에게 dialog로
묻는 것(열거나 저장할 파일, 예/아니오)은 모두 `gui/prompts.py`에서 묻고, agent의 호출은
`answers`로 답한다: dialog는 열리지 않으며, 답이 없는 물음은 Cancel처럼 거절되고 호출이
그 물음을 대며 실패한다. 창을 끝내는 Quit과 Open project는 agent가 누르지 못한다.
viewer에서는 `gui_click`이 data pixel에 클릭·더블클릭·drag를 canvas를 거쳐 내고(2D만),
`gui_layers`가 slider, layer의 표시와 contrast·opacity·gamma·colormap, ROI 사각형을 정한다. graph에서는
`gui_graph_click`이 클릭을, `gui_graph_marker`가 끌 수 있는 marker의 이동을 낸다.
`gui_screenshot`은 창이나 열린 dialog를 그림으로 돌려준다.

**Viewer.** 이미지와 볼륨은 napari, 1D curve는 silx `Plot1D`가 맡는다.

- napari를 쓰는 이유:
  - 3D 볼륨 렌더링(mip, iso, plane depiction)과 2D slice가 한 viewer에서 전환된다.
  - dask 배열로 h5를 lazy하게 연다.
  - layer별 contrast와 colormap을 따로 둔다.
  - Shapes layer로 ROI와 z-band를 그린다.
  - silx 2.1 `plot3d`에는 cut plane과 isosurface만 있고 MIP 같은 volume
    rendering은 없다(`silx/gui/plot3d` 소스에 MIP/raycast 없음).
- napari에는 1D plot이 없다. 그래서 center score, tilt focus, focus-by-z,
  histogram은 silx `Plot1D`로 그린다.
- 임베딩: `napari.components.ViewerModel` + `napari.qt.QtViewer`(public export,
  `QSplitter`)를 탭 위젯 안에 넣는다. layer list/control은 `QtViewer`의
  `dockLayerList`/`dockLayerControls`를 우리 `QMainWindow`에 붙인다. napari의
  `Window`(자체 메인 창)는 쓰지 않는다.
- 확인한 것(napari 0.6.6, silx 2.1.0, `QT_QPA_PLATFORM=offscreen`): PySide6와
  PyQt5 각각에서 한 `QApplication`에 `QtViewer` + silx `Plot1D` + napari dock을 함께
  만들고, image/shapes layer 추가, `ndisplay` 2↔3 전환, `dims` step 이동이
  동작했다. offscreen은 `QOpenGLWidget`을 지원하지 않으므로 실제 렌더링은 xcb에서
  창에 `WA_DontShowOnScreen`을 걸어 GLX display(NVIDIA RTX 5000 Ada, GL 4.6)로
  확인했다: 창을 띄우지 않고 GL로 그린다.
- binding은 PySide6 하나로 고정한다(`QT_API=pyside6`, silx도 같은 binding을
  따른다).
- 3D에는 bin-4 볼륨(545×512×512, float32 0.57 GB)을 만들어 올린다. 최종 볼륨인
  bin-1 2180×2048×2048(36.6 GB)과 bin-2 1090×1024×1024(4.6 GB)는 GL 3D
  texture로 올리기에 너무 크다. 2D slice는 full-res를 dask로 lazy하게 연다.
- viewer는 Raw, Align, Preview에 하나, Volume에 넷(z, xz, yz, 3D)이다. model은
  창을 만들 때 만들고, `QtViewer`(하나 0.16 s)는 viewer가 처음 보일 때 만들며
  dock도 그때 붙인다. napari 0.6.6의 canvas는 layer가 둘 이상 든 model에
  붙이면 layer마다 model 전체를 다시 정렬하다 KeyError를 내므로, 마지막 layer가
  붙을 때까지 정렬을 미루는 canvas(`viewer._Canvas`)를 쓴다. layer controls와
  3D camera depth는 layer가 들어올 때만 만들어지므로, 이미 든 layer 몫은
  `Viewer.qt_viewer`가 만든다. napari의 fit(`fit_to_view`: 첫 layer, ndisplay
  전환, `reset_view`)은 canvas의 마지막 크기에 맞추고 canvas가 생기기 전에는
  그 크기가 기본값 800×600이다. 그래서 `_Canvas`는 fit 뒤 보이는 채로 처음
  그려질 때까지 크기가 바뀔 때마다 다시 fit한다; 그러지 않으면 숨은 탭에서 연
  볼륨의 xz/yz 단면이 잘린다.
- job이 끝나면 모든 탭이 듣고, 탭은 자기가 보여 주는 op에만 반응한다. 창이 열릴 때
  이미 끝나 있던 job 말고는 누가 냈든(GUI, MCP, CLI) 그렇다. Volume은
  Export의 op인 `export.bin`을 3D용으로 낸다.

**레이아웃.**

- 왼쪽: project tree (group → scan → 볼륨/artifact).
- 가운데: workflow 탭 9개. 프로젝트가 op을 하나도 쓰지 못하는 탭은 숨는다(Energy, Chemistry는 XANES만).
- 오른쪽 dock: 현재 탭 parameter (project에 binding).
- 아래 dock: job과 MCP·CLI의 interactive 호출 (진행, ETA, 취소)과 처리 로그.

맨 위 줄은 프로젝트의 workflow(geometry Tomo|Lamino, energy Single|XANES)를
보여주고 `project.workflow`로 바꾼다. 새 프로젝트는 New project 창이 네
workflow 중 하나로 만든다. raw root scan의 energy가 여럿이면 XANES를 제안하고,
tilt는 metadata에 없어 geometry는 제안하지 않는다. 그 창이 떠 있는 동안 GUI는 project의
socket을 열어 agent의 명령마다 까닭을 말하며 거절한다: 그 물음은 agent의 press가 낸 것이
아니어서 `answers`로 답할 곳이 없다. 그 사이 `project_open`이 그 `project.toml`을 만들면
창은 그것을 새 프로젝트로 받는다.

그 아래 bar는 선택한 group 상태를 보여준다: 보고 있는 scan의 center
✓(rings/halves/sweep/eye/curve/agent), scan을 고르지 않았으면 center가 정해진 scan 수 n/m,
tilt ✓, z-band ✓, 재구성 n/m. 상태는 project에서 계산하고 따로 저장하지 않는다.
다음 단계 버튼이 강조된다. XANES는 재구성 뒤 Export 전에 Energy의 정합과
Chemistry의 피팅이 온다.

**탭.**

1. **Data**
   - raw root 선택 → `scan.discover` 표: tag, kind, N, R, speed, exptime, E,
     import 여부, group.
   - 다중 선택 → import(bin, 이름) job, 또는 group 지정.
   - XANES: 다중 선택 → energy series에 넣기(E는 import가 기록한 값, 또는 직접) / 빼기.
   - 기존 h5 adopt.
2. **Raw**
   - napari: −log projection stack(θ 축 slider)과 θ readout.
   - 평균 projection.
   - range check 배지, drift 버튼, tilt-flow 버튼(결과 수치와 프로젝트 tilt 비교).
     drift와 tilt-flow 결과는 배지 없이 수치만 적는다.
3. **Align**, 네 단계를 세로로:
   - **Center estimate.** method는 lamino가 Rings, tomo가 Vo/Entropy/Phase
     correlation이고, 어림값은 sweep의 center 칸에 채운다. Rings는 ring center
     선과 band별 marker를 그린다. prominence 배지는 ≥ 8이면 녹색, 미만이면
     황색이다. R = 180 scan은 비활성화하고 "open arcs —
     the rings center is invalid (README: 462–467, 40 px off)"를 표시한 뒤
     그 scan의 center를 다른 방법으로 어림하라고 알린다.
   - **Center.** sweep 결과의 score curve(silx)와 verdict 배지를 보여준다.
     candidate slice는 한 layer의 stack으로, 한 장씩 원래 크기로 slider(←/→)로
     넘기며 본다: 49장을 나란히 놓으면 작아서 분간되지 않는다. 모두 best의
     contrast를 써서 넘길 때 focus만 바뀐다. canvas 왼쪽 위에 그 candidate의
     center와 best/rival 표시를 적는다. verdict와 상관없이 모든 candidate를 놓는다:
     261003에서 눈이 고른 512는 focus best도 rival도 아니었다. curve를 클릭하면
     가장 가까운 candidate로 넘어간다. 결정은 보이는 candidate에서 "Decide
     selected center"를 눌러서 한다(넘기기만으로는 정하지 않는다). "Compare by
     eye"의 candidate는 tile마다 center를 적은 montage 한 장이고, tile을 클릭해
     고른다(드래그는 view를 옮길 뿐이다). 고른 tile이 없으면 결정하지 않는다. Railed면
     "Widen range" 버튼을 낸다. 그 결과 slice가 비어 있으면(flat) z-band 경고를
     띄운다.
   - **Tilt.** tilt 목록으로 job을 돌린다. tilt마다 band 중간 slice(모든 tilt에서
     같은 층)를 montage 윗줄에, 그 tilt의 xz plane(가운데 row, 전체 depth)을
     아랫줄에 tile마다 tilt를 적어 놓는다. tomoxide `lamino_tilt_scan`이 streaming
     중에 그 층과 xz를 모아 `TiltViews`로 넘긴다. focus curve는 "for
     reference: its trend with tilt differs from run to run, no basis to
     decide"로 표시하고, 결정은 tile을 클릭해 고르고(그 tilt의 두 tile에
     테두리) "Decide selected tilt"를 눌러 eye로 한다. 고른 tile이 없으면
     결정하지 않는다.
     ALIGNMENT §6의 실패 방법은 메뉴에 두지 않는다.
   - **Shift curve.** "Auto curve"는 tree에서 고른 volume으로 method 칸의
     방식대로 job을 낸다. focus climb(기본)은 `align.curve_climb`, reprojection
     rounds는 `align.curve_loop`이고, "at most N rounds" 칸은 rounds일 때만
     켜져 `max_rounds`로 간다. rounds는 기본으로 `max_change_px`에서 멈춘다
     (`stop_rule: "change"`). 3D-XANES map을 만드는 에너지의 loop는 MCP나
     CLI에서 `stop_rule: "curve"`로 돌리고, map을 fit하기 전에
     `align.loop_report`로 그 volume들의 loop가 curve rule 안에서 멈췄는지
     확인한다. 이 둘은 GUI에 칸이 없다. new tag를 비우면 `<scan>_curve`부터 project에
     없는 첫 이름을 쓴다. stage curve 칸에 `align.stage_curve` artifact를 넣으면
     그것을 `seed`로 넘긴다: rounds는 round 0 전에 스테이지 runout을 빼고
     verdict에 round 0의 focus 변화를, climb은 오르는 곡선을 runout에 더하고
     seed만으로 band focus가 바뀐 정도를 덧붙인다. 칸 옆 "…"로 파일을
     고르거나 칸에서 Enter를 누르면 그 곡선의 평활 부분을 그래프에 그리고,
     stage curve면 source별 r을
     verdict에 적는다(0.8 아래면 경고). "Keep curve"는 마지막으로 보인 수렴한
     loop의 마지막 curve를 `align.stage_keep`으로 보관함
     (`$XDG_DATA_HOME/tomo-pal/stage`, 기본 `~/.local/share`)에 둔다.
     보관함은 스테이지 runout이 빔타임을 넘어 쓰이도록 project 밖에 있고, 그
     위치는 params가 아니어서 호출자가 정할 수 없다. 그 밖의 출력은 모두
     work_dir 안이다. "Stage curve…" 대화상자는 `align.stage_shelf`로
     보관함을 나열하고, 체크한 곡선(object 이동을 뺀 것)과 그 평균을 dx·dy
     그래프에, 각 곡선과 평균의 r을 표에 보인다. "Add files…"는 고른 curve를
     보관함에 넣고, "Make"는 체크한 곡선으로 `align.stage_curve`를 돌려 그
     artifact를 stage curve 칸에 넣는다. 보관함에서 빼는 것은 파일을 지운다.
     rounds가 끝나면 round별 띠 평균 focus curve와 center 변화, 수렴 여부를
     보인다. focus가 멈췄는데 수렴하지 않았으면 마지막 round의 `change_px`를
     적는다. loop의 `planes` 파일(`artifacts/<new_tag>_rounds.h5`)이 있으면
     viewer에 round별 띠의 층을 한 줄로(`round k`), 그 아래 줄에 띠의 xz
     단면을(`xz k`) montage로 보인다. 띠의 back-projection이지 `volume_out`의
     slice가 아니고, 마지막 쌍은 마지막 curve로 옮긴 frame의 띠, 곧
     `band_focus`를 잰 띠의 것이다. curve와 center가 띠 안의 시료를 옮기므로
     뒤 round의 쌍은 round 0의 층을 보이는 줄을 찾아 그 위로 옮긴 것이다
     (meta의 `slice`, `shift_px`, `match`).
     climb이 끝나면 단계(bin과 harmonics 또는 frames)별로 각 평가의
     band focus를 그 단계 시작값에 대한 비로 이어 그리고, 오른 center와
     focus 변화, 수렴 여부를 보인다. 단계는 L-BFGS-B가 수렴했거나, 평가 상한에
     멈췄어도 마지막 20번 평가에서 최고 focus가 0.1% 미만 올랐으면(`tail_gain`,
     curve rule의 `min_gain`) 수렴한 것이다. 수렴했으면 마지막 단계가 멈춘 까닭으로
     L-BFGS-B의 message를, focus가 평평해서였으면 마지막 20번의 상승도 함께 적는다
     (`converged (STOP: …, focus +0.02% over the last 20)`). 수렴하지 않았으면 경계에 닿은
     parameter를(셋이 넘으면 앞의 셋과 나머지 개수), 없으면 L-BFGS-B의
     message를 적는다.
     "Hold-out"은 같은 volume과 method 칸의 방식(climb 또는 loop),
     on GPU 칸으로 `align.curve_holdout` job을 낸다. new tag를 비우면
     `<scan>_holdout`부터 그 `_even`, `_odd`와 각각의 `_moved`가 project에
     하나도 없는 첫 이름을 쓴다. 끝나면 절반별 곡선의 `own_gain`, `held_gain`,
     `center_gain`을 그래프와 verdict에 보이고, 수렴하지 않은 절반이 있으면
     경고, `held_gain`이 `center_gain` 이하인 곡선이 있으면 잡음에 맞춘
     것으로 표시한다. 그 곡선은 Roll scan이 쓰는 loop의 curve를 바꾸지 않는다.
     "Roll scan"은 마지막으로 보인 loop의 tag와 마지막 curve로
     `align.roll_scan` job을 낸다. 화면에 roll scan이 나와도 그 curve는
     그대로다. 결과는 Tilt처럼 roll별 slice와 xz montage와 focus curve로
     보이고, resolved이면 찾은 roll을 녹색 marker로 표시한다. "Decide roll"은
     고른 tile의 roll을 eye로, 고른 tile이 없고 resolved이면 찾은 roll을
     focus로 프로젝트 roll로 정한다. "Apply roll"은 마지막으로 보인 loop의
     tag와 마지막 curve, loop volume의 recipe로 `align.roll_apply` job
     (`<new tag>_roll`)을 낸다. job 하나가 프로젝트 roll로 frame을 옮기고 돌려
     쓰고, 그 curve의 next center와 tilt로 재구성한다: loop의 다음 round에
     roll을 더한 것이다.
     new tag 칸 옆 "with roll"을 켜면 "Auto curve"가 `align.geometry_loop` job을
     낸다(`method`는 method 칸의 것, new tag를 비우면 `<scan>_geometry`부터).
     끝나면 마지막 cycle의 roll scan을 Roll scan처럼 montage로, cycle마다의
     roll scan을 그래프에(마지막이 검정) 보이고, scan을 돌린 roll을 녹색
     marker로 표시한다. 수렴했으면 "Decide roll"이 그 roll을 focus로 정하고,
     고른 tile이 있으면 그것을 eye로 정한다. "Keep curve"는 마지막 cycle의
     curve가 수렴했을 때 그 curve를 둔다. job 하나가 curve(`method`: climb 또는
     rounds)와 roll scan을 roll이 멈출 때까지 되풀이한다: center는 curve를 잰
     roll을 따라가므로, 둘을 한 번만 지나면 틀린 roll에서 잰 center가 남는다.
     tilt는 volume의 것 그대로다. `tilt_step_deg`를 주면 cycle마다 roll scan
     앞에 tilt scan을 하지만, 그 tilt는 focus가 고른 것이지 결정이 아니다:
     cycle의 tilt scan artifact를 눈으로 보고 정한다.
4. **Energy** (XANES)
   - series 선택 → 그 scan들을 E 순으로: E, tag, kind, bin, group, 기준 표시.
   - 선택한 E를 기준 에너지로(`energy.reference`), 또는 미정으로. sample
     band는 기준 에너지에서 정한다. center는 E마다 그 scan에서 따로 정한다.
   - zone plate 광학(`energy.optics`): 공칭 배율(series의 최저 E 기준)과 광축의
     detector (x, y). 초점거리가 E에 비례하므로 E마다 배율이 다르다; 표의 scale은
     기준 E 배율로 맞추는 값(tomoxide 보정계수의 비, 광축 기준).
   - 배율 보정(`energy.apply`): 선택한 E의 원본 frame을 광축 기준 scale로 한 번
     resample해 새 scan(`<scan>_m`)으로 쓰고, 그 scan이 series에서 그 E 자리를
     넘겨받는다(원본은 series에서 빠진다). shift curve를 주면 frame마다
     옮긴다. 새 scan의 center는 원본 scan의 것(curve가 있으면 curve의 next
     center)을 scale이 옮긴 자리로 기록한다. 표의 state에 corrected로 보인다.
   - 3D 정합(`energy.register`): E마다 최종 볼륨을 기준 E 볼륨에 sitk-rs로
     맞춘다(group sample band가 정해졌으면 그 band에서). 두 볼륨을 한 변이 256
     voxel 이하가 되는 cube 평균으로 읽고, 평행이동을 correlation으로 찾는다.
     이어서 band 가운데를 기준으로 한 회전과 배율 하나, B-spline 변형(y, x로
     최대 6 patch)은 값이 아니라 입자의 자리로 찾는다: 각 볼륨에서 99.5
     percentile의 0.3을 넘는 연결 조각이 입자이고, 두 볼륨의 입자를 짝지어 그
     중심들을 최소제곱으로 맞춘다. 입자 안에서 화학 상태가 달라지면 입자의
     겉보기 크기가 변해 값을 맞추는 정합은 그것을 배율로 읽지만, 중심은 그대로
     있기 때문이다. 짝이 8개 미만이면 평행이동만 찾고(particles 0), 변형의
     patch 하나는 평균 8개 이상의 짝을 가진다. 그 위에 stretch를 얹는다: 그
     변환으로 읽은 볼륨과 기준의 물체를 한 변 32 cube의 block(절반씩 겹침,
     물체가 15 %를 넘는 것, 최대 256개)으로 나누어, 값의 phase만으로 block마다
     남은 이동을 재고, 그 이동들에 배율 하나와 작은 회전·이동을 최소제곱으로(가장 벗어난
     block은 빼고) 맞춘다. 입자가 붙어 한 덩어리가 되어 짝을 못 찾는 시료에서
     E에 따라 변하는 배율이 여기서 잡힌다. 배율은 세 축 공통의 값 하나다: zone
     plate는 상을 고르게 키우고, 축마다 맞추면 block이 조금만 걸친 회전축
     방향이 따로 놀았다(261209 NCM 8335 eV: 단면 +0.2 %, 회전축 −0.03 %). block 셋 중
     하나는 맞추는 데 쓰지 않고 따로 둔다. 그 변환으로 다시 읽어 따로 둔
     block들의 남은 이동이 줄 때만 받아들이고 matrix·offset에 곱해 넣는다. 결과는 E마다 matrix·offset과
     변형 field다: 기준의
     voxel p가 그 볼륨의 matrix (p + field(p)) + offset에 있다. 찾은 변환으로
     읽은 뒤에도 따로 둔 block들에 남은 이동의 RMS가 residual이고(residual_by
     blocks), limit을 넘거나 잴 수 없으면 check. block이 12개 미만인 물체(떨어진
     입자, 얇은 band)는 stretch 없이 물체 mask가 물체 네 구역에서 찾는 남은
     이동의 RMS로 잰다(residual_by outline; 구역이 넷 미만이면 잴 수 없다).
     block이 있는 물체를 윤곽으로 재지 않는 까닭: 1/5 cube 단위로 네 번 읽을
     뿐이고, edge 아래에서는 윤곽이 기준과 달라, 261209 NCM의 8335 eV에서
     block의 남은 이동을 1.6에서 0.35 voxel로 줄이는 배율을 버리고 residual을
     1.0으로 읽었다. 표에 shift x, y, z(band 가운데의
     이동), fit(배율, 회전 °, 변형 최대 vox; tooltip에 stretch의 배율 %), residual을 보이고, 최종 볼륨이 다시
     만들어지거나 기준이 바뀌면 registration stale로 보인다.
   - 정합 stack(`energy.stack`): E마다 최종 볼륨을 정합 변환(이동, 회전, 배율,
     변형)이 가리키는 자리에서 cubic spline으로 한 번 읽어 기준 E의 voxel에
     놓고, xanes_tools 배치(`reconstructions/<E>`, `energies`)로 쓴다. 범위는
     정합한 band 안의 기준 E 물체 box와 그 둘레 full-resolution 24 voxel이고,
     모든 E 볼륨이 가진 voxel만 둔다. 정합이 없거나 어느 E에 더는 맞지 않거나
     check인 E가 있으면 거절한다. chem.fit이 읽는다.
   - XANES 피팅(`chem.fit`): stack의 voxel마다 post-edge 평균에서 pre-edge 평균을
     뺀 edge jump로 스펙트럼을 정규화해 e50(pre-edge 위에서 처음 0.5를 넘는 E),
     white line(범위 안 최대: 최대 표본 둘레 quadratic, 또는 Gaussian kernel
     국소 회귀), 농도(white line의 범위 안 위치)를 구한다. mask는 edge jump가
     99.5 백분위의 비율을 넘는 곳의 구멍을 메우고 가장 큰 물체만 둔다. `box`를
     주면 stack의 그 box만 피팅하고 백분위도 그 안의 것이며, `neck_vox`는 mask를
     그만큼 깎아 남은 가장 큰 core를 되키워 맞닿은 이웃 입자를 떼어낸다(결과
     map은 stack의 voxel 그대로고, `chem.texture`는 box 없는 fit만 읽는다). 백분위와
     mask는 모든 투영이 본 곳(기준 볼륨의 `volume.valid_fov` 원판) 안에서만
     잡는다: 그 밖은 일부 각도만 본 재구성이다. smoothing은
     E마다 3D gaussian이나 median, 이어서 스펙트럼마다 Savitzky–Golay·median.
     mask는 모든 voxel로 다듬은 edge jump에서 찾고, 피팅하는 스펙트럼은 mask 안
     voxel끼리만 다듬어 그 자신의 jump로 정규화한다. xanes_tools 배치
     (`energies`, `edge_jump`, `e50`, `peak_energies`, `concentration`, `mask`)와
     `xanes_fit.py`의 attrs로 쓴다. Chemistry 탭이 볼륨 전체를 읽지 않도록 z slice
     하나를 chunk로 두고 white line histogram(`histogram`, `histogram_edges`)과
     mask 평균 정규화 스펙트럼(`mean_spectrum`), 실행 파라미터(attr `params`)도
     쓴다. stack이 없거나 그 정합이 더는 맞지 않으면 거절한다.
   - 방향성 보정(`chem.texture`): 결정이 입자 반경을 따라 정렬된 입자는 선형
     이색성 때문에 white line map에 가짜 쉘이 생긴다. 빔 편광은 검출기 열
     방향, 시료면에서 ê(θ) = (cos θ, sin θ)다. 회전축이 편광에
     수직인 것은 tomo와 lamino가 같아 두 kind 모두에서 돌고, tomo의 무늬 투영은
     tilt 0(평행빔)으로 만든다. 밀도 ρ, 반경 방향 단위벡터 g,
     정렬 세기 k인 voxel은 frame 흡수에 계수(E) × k ρ (1/6 − (ê·g)²/2)를
     더한다. `chem.particles`가 기준 E 볼륨을 입자로 나누고(표면 깊이의
     watershed; 중심은 가장 깊은 voxel, 반경은 그 깊이; 그 원판을 벗어나는
     voxel이 있는 입자는 뺀다), `chem.texture_spectrum`이
     E별 계수를 frame에서 읽는다(구조 방향에 따른 edge jump 추종의 cos 2ψ 성분,
     64–128·128–256 px 구조). 빼는 것은 `chem.fit`의 `dichroism`이 한다:
     공간 평활한 voxel 스펙트럼(pre-edge를 뺀 것)을 mask 평균 스펙트럼, 그
     에너지 기울기, 계수 스펙트럼 셋에 최소제곱으로 맞추고 계수 스펙트럼
     몫만 뺀 뒤 white line을 구한다. 기울기 항이 있어 white line의 실제
     이동은 이색성으로 읽히지 않는다. voxel이 입자의 어디에 있는지는 쓰지
     않고, frame·볼륨·정합·stack은 그대로 둔다. 결과는 같은 series의 다른
     fit(`…_tex.h5`)이다. `chem.texture`는 `chem.particles`,
     `chem.texture_spectrum`, 이 fit을 잇고, 입자·층(r/R 0.3–0.55, 0.55–0.8,
     0.8–1.0, 1.0–1.15)별 적도(g_z² < 0.15)와 중위도(0.3–0.6)의 white line
     차를 보정 전·후로 낸다. 화학적 쉘은 이 차가 0이고 이색성만 0이 아니다.
     frame에 입자 모형의 무늬를 곱해 빼는 방식은 입자 안에 새 얼룩을
     더해서 버렸다. 계수 스펙트럼과 모양이 같은 실제 스펙트럼 변화는 함께
     빠진다.
   - 라미노 3D-XANES 보정(`chem.correct`, `chem.shift`; BL7C, 라미노 프로젝트만).
     빠진 원뿔이 층의 면마다 평균을 가져가서 공기가 입자 평균 스펙트럼을 뒤집은
     값을 읽고 밀도 낮은 voxel이 환원된 것처럼 읽힌다. 한 run 안에서 입자가
     E 사이에 따로 움직이면 입자 위·아래 겉면이 반대 부호의 dE를 읽는다.
     `chem.correct`는 E마다, 입자 층을 따른 높이마다 입자에서 떨어진 유효 영역
     공기의 중앙값을 0으로 한다. 층의 법선은 회전축에서 몇 도 기울어도 빠진 원뿔
     안에 있어서, 잃는 것은 slice의 평균이 아니라 층의 평균이다. 기울기는 label의
     입자 중심에 맞춘 평면에서 얻고(`layer_slope`), 그것을 따른 0이 slice마다의 0보다
     공기를 0에 더 가깝게 할 때만 쓴다(`planeair.slope`): 입자가 적으면 평평한 층의
     중심들도 우연히 기울어 보인다. 그 평면과 두 가지로 남은 공기 값은 결과의
     `layer_air`에 있다. `chem.place`는 맞출 때, `chem.repeats`는 쓰는 평균에도 같은
     규칙으로 공기를 0에 놓으며(`chem.place`가 쓰는 파일은 재구성된 그대로다), 기울기는 energy.stack의 stack을 읽는 단계가 정하고 그 결과를 읽는 단계는
     그것을 따른다(energy.stack의 stack을 `plane_air`를 끄고 고친 chem.correct는
     정하지 않으므로, 그 stack의 chem.shift는 공기에 직접 묻는다). `align`을 주면 입자마다 기준 E
     대비 강체 이동을 그 run에서 재서 모든 입자를 되돌린다. 기본은 `none`이다: BL7C 방법 v1의
     `per_energy`는 심은 움직임을 99 % 지우지만 진짜 위아래 화학 차이도 절반쯤 지우므로, 그것을
     준 run의 위아래 차이는 하한값이다. 출력은 energy.stack 배치라
     `chem.fit`(`corrected`)과 `chem.shift`가 읽고, stack이나 입자 표가 바뀌면
     거절된다. `chem.shift`는 voxel마다 μ(E) = a T(E − dE) + b를 맞춘다(T는 주어진
     것이거나 run 자신의 큰 입자 깊은 voxel 중앙 스펙트럼). 유효 영역 안의 온전한
     입자만 지도와 수에 쓰고, bottom − top, 겉 깊이별 대칭 S·반대칭 A, 무늬 vs 입자
     이동, 같은 깊이 밀도 기울기를 내고, `bl7c_v1`을 주면 BL7C 방법 v1의 판정(`v1_checks`)도 낸다.
     `particles.segment`가 입자를 찾은 원판이 자른 label은 온전한 입자로 세지 않고,
     그 원판 밖은 공기로 읽지 않는다(표의 `field`): 밖에는 label 없는 입자가 있다.
     지도에 드는 것은 그 원판 안의 온전한 입자이므로, `volume.valid_fov`의 `r_lateral`이
     기본 원판(`field_frac` 0.84)보다 넓으면 `field_frac`을 `r_lateral` / 반폭으로 준다
     (BL7C 2 mm scan에서 0.95: 온전한 입자가 493개에서 644개로).
     아래에 아무것도 없는 label(pre-edge 회색이 NCM label 중앙값의 1/4보다 낮은 것,
     `empty`)은 맞춤이 잡음이라 공기로 본다: 지도에 없고, 이웃도 아니고, 겉면 깊이에도
     들지 않는다. 표에서 NCM이 아닌 label은 template과 점검에서만 빠지고(`not_counted`)
     지도에는 남는다: 표는 입자를 맞추기 전의 stack에서 읽어서, 에너지 사이에 움직인
     작은 입자는 제 스펙트럼을 갖지 못한다(BL7C 분말에서 온전한 204개 가운데 29개).
     `particles.segment`는 입자의 밝기를 가장 밝은 20 %에서 읽기 시작해 두 번 고친다.
     입자가 드문 분말에서는 그 20 %가 거의 공기와 옅은 얼룩이라 두 번으로는 입자의
     밝기까지 오르지 못한다: 입자가 부피의 5 %인 BL7C 분말에서 label된 voxel의 절반이
     입자 밖에 있었다. 그래서 두 번째에도 25 % 넘게 오르고, 멈출 때까지 이어 간 값이
     Otsu가 가른 mask에서 읽은 값과 맞으면 그 mask에서 시작한다. 가장 밝은 20 %로는
     밝기를 아예 읽지 못하는 부피(입자가 아주 빽빽한 것)도 그렇다(결과의 `by_otsu`;
     `particles.table`과 `particles.pair`도 따른다). 얼룩의 밝기가 고르면 알아채지
     못하므로, label을 부피 위에 놓고 보아 얼룩까지 잡혔으면 `by_otsu` true를 준다.
     `dichroism`과 `cap`은 그대로이고 순서는 chem.correct → 맞춤 → cap이다. 두꺼운
     시료는 재구성 전에 `energy.light`로 더해진 빛을 뺀다. `fraction`은 셋업마다
     정한다(BL7C 2 mm의 0.002는 가장 어두운 화소에서 얻은 한계값). 템플릿은 빛을
     뺀 데이터로 만든다. 지도는 `hsv_r2g`(HSV 0 → 0.33, 낮은 끝 = 빨강 = 환원)로
     열리고(BL7C 2026-12-21), layer에서 coolwarm이나 `hsv_r2b`로 바꾸면 slice를 옮겨도
     그대로다. Chemistry 탭이 여는 것은 `chem.fit`의 지도이고, `chem.shift`의 지도는
     op의 그림이 같은 색으로 보인다(slice, z로 평균한 위 그림, xz plane; 지도의
     중앙값 ± 1 eV, 다른 입자를 보는 표면은 회색).
   - 라미노 3D-XANES의 반복 측정(BL7C 2026-12-22). 같은 자리를 여러 번 재면(시료를
     떼지 않고) `chem.place`가 반복 series의 E마다 최종 볼륨을 같은 E(0.1 eV 안)의 볼륨에
     맞추고(전체의 이동·회전·배율, 그다음 입자마다 강체 이동, 보간은 한 번; recipe가
     다르면 거절하고 밝기 비 `grey`를 낸다), `chem.repeats`가 공기 잡음의 1/σ²로
     voxel을 평균한다. 입자 평균은 내지 않는다. 순서는 energy.light → 재구성 →
     energy.register → energy.stack → particles.segment → particles.table → (반복:
     chem.place → chem.repeats) → chem.correct(`source`) → chem.shift다. 단계는 파일이 아니라 앞 단계의
     이름(`source`)으로 고른다. 각 파일의 기록에 읽은 파일들의 mtime과 크기가 있어, 앞
     단계나 입자 표, 반복의 최종 볼륨이 바뀌면 뒤 단계가 거절되고 다시 만들 op를
     말한다.
5. **Preview**
   - algorithm/filter/stripe/phase로 단일 slice와 ortho를 미리 본다. algorithm은
     CUDA laminography가 받는 fourierrec, fbp, linerec 셋뿐이다.
   - slider로 바꿀 때는 latest-wins다: 시작 전에 밀린 요청은 건너뛰고, 밀린
     요청의 결과는 버린다. 이미 도는 요청은 끊지 않는다(버튼은 묻는다, §6).
   - 비교 모드: variant를 추가하면 napari grid와 ROI 표(signal/noise ROI → CNR,
     noise σ; TXM-Pal `roiTableWidget` 방식)를 보여준다. ROI는 Shapes layer
     하나를 모든 variant에 공유한다.
   - even/odd split 버튼.
6. **Batch**
   - group 결정 × scan 선택으로 계획된 명령 목록을 만든다(CLI 그대로 복사 가능).
   - project의 GPU checkbox(모두 켜면 전부), 그 GPU들의 lock 상태, 실행/취소.
     실행은 scan마다 job 하나이고 GPU는 job이 시작할 때 잡는다(§5). GPU 선택은
     복사하는 명령의 `--gpu`에만 쓰인다(project의 GPU, 없으면 이 기계의 GPU).
7. **Volume**
   - h5를 dask로 lazy하게 열어 napari에 올린다(z slider). xz/yz ortho는 보조
     `QtViewer` 두 개로 보여 주고, `dims.events.current_step`으로 crosshair를
     연동한다. 보조 viewer는 볼륨을 transpose해서 올리므로 slider가 곧 자기
     축이다. 위치는 `[z, y, x]` 하나가 갖고, 그 값과 같은 step event는 무시한다
     (napari는 한 step에 event를 여러 번 보낸다).
   - focus-by-z curve(silx)에 peak와 band 경계 marker 두 개(끌어서 조정)를
     그리고, 제안 band와 air, z wrap을 음영으로 칠한다(`z_regions`). 기하는 볼륨
     provenance가 적은 것, 없으면 project의 것이다. air는 band 밖에서
     median-filter한 focus가 최소의 두 배 이하인 구간이다(그 두 배가 최대의
     절반에 닿으면 air는 없다). laminography의 band는 focus가 최대의 절반 이상인
     가장 긴 구간이다. Fourier reconstruction의 z는 주기적이라 볼륨 한쪽 끝에서
     잘린 sample은 반대쪽 끝에 나타난다: band를 품은 air보다 선명한 구간이 한쪽
     끝에 닿으면 반대쪽 끝의 선명한 구간이 z wrap이다. tomography에서는 slice가
     모두 같은 방식으로 재구성되어 focus가 물체와 공기는 가르지만 sample과
     mount는 가르지 못한다(260224 NCM needle: 밀한 needle이 입자보다 선명해 절반
     규칙은 needle 628–764를 골랐다). 그래서 band는 air보다 선명한 가장 긴 구간,
     곧 물체 전체(air가 없으면 볼륨 전체)이고 z wrap은 없다(같은 볼륨에서 입자와
     needle 288–796; ring만 보이는 위쪽 빈 slice 0–228은 band 밖). 사용자가
     band를 확정한다.
   - valid FOV 원과 z 한계는 napari Shapes overlay로 그린다. window 기본값은
     p0.5/p99.5(`contrast_limits`)이다.
   - 3D: 따로 둔 viewer page에 볼륨의 `export.bin` 결과 `<stem>_binned.h5`를
     scale 2로 올린다(이미 bin된 볼륨이면 그 자신을 그대로). 없으면 "Bin 2×2×2
     for 3D"가 그 job을 낸다. rendering은 mip / attenuated_mip / translucent / iso / average /
     minip로, cut plane은 `depiction = "plane"`으로 고른다.
8. **Chemistry** (XANES)
   - series의 최신 fit(`chem.fit`)을 보인다. 지금 stack의 fit인지 badge로
     보이고, 파라미터 칸은 그 fit을 실행한 값으로 채운다. tree에서 고른 fit도
     같은 식으로 보인다. Run fit은 stack이 없거나 지금 정합의 것이 아니면
     `energy.stack` job을 먼저 내고, 그 job이 끝나면 `chem.fit`을 낸다.
     Region의 Find grains는 `chem.particles`가 남긴 입자 중 stack 안에 온전히
     든 가장 큰 것들의 box를 보이고(입자가 없으면 그 job을 먼저 낸다), 고른
     입자의 box와 neck을 채운다. box가 있는 fit은 그 box의 가운데 z slice부터
     보인다.
   - map(napari viewer): 한 E의 흡수, edge jump, e50, white line을 layer
     하나씩, z slice 하나씩 그려 겹쳐 본다. mask 밖의 white line과 e50은
     투명하다. 클릭하면 그 둘레 3×3×3 voxel 평균 스펙트럼을 stack에서 읽어 자기 edge jump로 정규화하고, mask
     평균 스펙트럼과 그 voxel의 white line을 함께 그린다.
   - white line histogram에 start/split/stop marker를 끌어 놓는다. start와
     stop은 white line map의 색 범위이고, split 아래·위 voxel 비율을 보인다.
     white line과 e50 layer의 색 범위는 range에 숫자로도 적고, layer의
     contrast limits로도 정한다. 셋은 한 값이다.
   - Results의 3D view는 fit의 box를 따로 뜨는 창(`gui/charge3d.py`, vispy)에
     white line이나 e50 색으로 그린다. mask 밖은 투명하고, 그릴 때마다 색 범위는
     탭의 것(white line은 histogram의 start와 stop, e50은 그 range)을, colormap과
     gamma는 그 map 이름의 image layer의 것을 읽으며(창에 따로 두지 않는다), 긴 변이
     256 voxel을 넘으면 묶어서 그린다.
   - Save results h5는 fit을 복사하고 attr `input_file`을 새 위치 기준으로
     다시 쓴다.
   - Texture: Run texture correction이 `chem.texture`를 낸다. Show before /
     after는 같은 series의 이색성을 둔 fit과 뺀 fit을 오간다.
9. **Export**
   - z 범위 기본값은 group z-band이다. 16-bit window histogram 미리보기(silx),
     bin 출력.

쉽게 쓰기 위한 장치:

- 이 데이터에서 검증된 값이 기본이다: 정렬은 bin 2, fourierrec + parzen,
  tilt 시작값 20°.
- center 단위 환산은 자동이다.
- center가 정해진 scan만 batch에 들어간다: scan마다 자기 center로 재구성한다.
- 각 결정에는 근거 이미지가 붙어 남는다.

## 7. MCP 서버

`tomo-pal-mcp [--project PATH]`, Python `mcp` SDK 2.3의 `MCPServer`, stdio.
GPU op는 GUI처럼 project의 GPU 중 빈 것을 잡는다(§5). 아직 없는 경로면
`project_open`이 project를 만든다. New project 창처럼 raw root와
workflow(`kind` tomo|lamino, `xanes`)를 모두 받아야 만들고, 있는 project에 그와
다른 값을 주면 거절한다(바꾸는 것은 `project_workflow`).

**tool 생성.** registry를 순회하며 op마다 tool 하나를 만든다. 이름은
`align.center_sweep` → `align_center_sweep`, 설명은 op docstring(영문), 입력
schema는 pydantic 모델이다. 인자는 dispatcher가 검증하므로 잘못된 호출도
log에 `invalid`로 남는다. 고정 tool로 `project_open`, `project_info`,
`job_list`, `job_status`, `job_wait`, `job_cancel`, `job_result`와, 그 project에
열린 GUI를 움직이는 `gui_state`, `gui_show_tab`, `gui_select`, `gui_view`, `gui_graph`,
`gui_controls`, `gui_set`, `gui_press`, `gui_table`, `gui_layers`, `gui_click`, `gui_graph_click`,
`gui_graph_marker`, `gui_screenshot`(§6)을
더한다. 열린 GUI가 없으면 `gui_*`는 오류를 낸다.

**반환.**

- 구조화 결과(JSON)에 artifact 경로를 담는다. 배열은 넘기지 않고 경로/ID만
  주고받는다.
- 판단이 눈에 달린 op(rings, center_sweep, tilt_scan, center_compare,
  preview, compare, split, focus_by_z, slice, ortho, mip, chem.shift)는 PNG를
  `ImageContent`로 같이 돌려준다. 긴 변 ≤ 1568 px, 8-bit이고, window 값과
  panel 라벨은 캡션 텍스트로 붙인다. 원본 해상도는 artifact로 남는다.
- slice 여러 장을 눈으로 견주는 그림(center_sweep, tilt_scan, center_compare)은
  261003의 compare 스크립트처럼 slice마다 한 열에, 원 해상도 s×s 확대를 위에,
  s로 줄인 전체 slice를 아래에 둔다. s는 한 줄이 1568 px에 들어가는 크기이고,
  확대 위치는 0.92-FOV 원 안에서 slice들의 기울기 에너지를 s/4로 매끄럽게 한
  값이 가장 큰 곳이며, 캡션이 그 좌표를 적는다. center_sweep은 best, rival과
  sweep 범위에 고르게 놓인 candidate 5개를 보인다(261003의 눈 비교가 4–5개였다).
  tilt_scan은 compare_tilts.py처럼 같은 비율로 줄인 xz plane을 셋째 줄에 둔다
  (261003에서 xz로도 20°가 가장 깨끗했다).
- 이미지는 `artifacts/figures/`에도 저장되고, 구조화 결과의 `figure`가 그
  경로와 캡션을 담아 `scan_decide`·`group_decide` 근거로 인용하게 한다(클라이언트가 구조화
  결과만 보여도 남는다). job op의 이미지는 `job_result`가
  artifact에서 그린다.

**job 모델.** job op는 즉시 `{job_id, status, pool, last_run_s}`를 돌려준다.
`pool`은 GPU job이 잡을 수 있는 GPU이고, 잡은 GPU는 job state의 `gpus`에
시작할 때 적힌다.
`last_run_s`는 같은 op가 마지막으로 성공했을 때 걸린 시간(log 기준)이다.
`job_wait(job_id, timeout_s ≤ 45)`는 끝나거나 timeout이 될 때까지 기다린 뒤
job state를 돌려준다. Codex 기본 `tool_timeout_sec` 60보다 짧게 잡아 어떤 tool
호출도 timeout에 걸리지 않게 한다. MCP progress notification도 보낸다.

**resource / prompt.**

- resource: `lamino://project`(project.toml), `lamino://log`,
  `lamino://guide/alignment`(정렬 절차와, agent가 재시도하지 않게 검증에 실패한 방법).
- prompt: `align_mount(group)`(rings → sweep → tilt eye 확인 → decide),
  `reconstruct_group(group)`.

**안전.**

- raw root는 쓰기 금지(dispatcher 경로 검사).
- 덮어쓰기는 명시할 때만 한다.
- 취소가 끝내는 프로세스는 job state의 pid가 아직 그 job의 프로세스일 때뿐이다.
- agent 결정은 `by = "agent"`로 남는다.

**등록.** Claude Code:

```sh
claude mcp add tomo-pal --scope user -- \
  micromamba run -n tomo-pal tomo-pal-mcp \
  --project /path/to/project.toml
```

(또는 저장소 `.mcp.json`). Codex `~/.codex/config.toml`:

```toml
[mcp_servers.tomo-pal]
command = "micromamba"
args = ["run", "-n", "tomo-pal", "tomo-pal-mcp",
        "--project", "/path/to/project.toml"]
startup_timeout_sec = 30
tool_timeout_sec = 60
```

## 8. 저장소와 빌드

```
Tomo-Pal/
  Cargo.toml  src/{lib.rs, bl7c/, bind.rs, prep.rs} # tomo_pal_core
  lib/tomoxide/                                     # submodule, physwkim/tomoxide pin
  pyproject.toml                                    # maturin, python-source = "python"
  python/tomo_pal/ …                              # §5
  env.yaml  tests/  docs/DESIGN.md
```

```sh
micromamba create -f env.yaml        # python 3.12, numpy 1.26.4, h5py, silx 3.2.0rc1,
                                     # napari 0.6.6, dask, pyside6, pyopengl, matplotlib,
                                     # tifffile, pillow, maturin, mcp, pydantic
git submodule update --init
maturin develop --release           # pyproject의 features: extension-module, cuda
```

CLI와 MCP 서버는 Qt 없이 돈다. GUI 의존성(pyside6, silx, napari, dask,
pyopengl)은 extra `gui`이고(`pip install '.[gui]'`), 실행은
`tomo-pal-gui [--project PATH]` 또는 `python -m tomo_pal.gui`이다.

core와 CLI가 같은 submodule 커밋에서 빌드되므로, preview(프로세스 안)와
batch(CLI)의 geometry가 같은 코드다. CLI는 `recon.run`이 그 커밋에서 처음 쓸 때
cargo로 빌드해 `$XDG_CACHE_HOME/tomo-pal/<커밋>/tomoxide`(기본 `~/.cache`)에
복사해 두고, 이후 job은 어느 CARGO_TARGET_DIR에서든 그 사본을 쓴다. job마다 커밋을
담은 `tomoxide --version`을 out.log에 남긴다.

## 9. 시험

- Rust(`cargo nextest run --no-default-features`): `.dat`/metadata 해석, fly R 판정, binning, units.
- 구조:
  - registry의 op 집합 = MCP `list_tools`(고정 tool 제외) = GUI action 표.
  - 모든 op 호출이 log.jsonl에 남는다.
  - 두 writer가 동시에 `Project.commit`해도 revision이 단조 증가한다.
  - job 취소는 자기 프로세스와 그 자식만 끝낸다.
- `units`: bin-2 504 ↔ 1008.5.
- GUI(`tests/test_gui.py`, `QT_QPA_PLATFORM=offscreen`, `QT_API=pyside6`): op마다
  action, None을 받는 필수 param, latest-wins와 버튼의 취소 질문, 상단 bar의 결정 출처와 다음 탭,
  instant op figure와 job 끝, Volume slider 한 번에 동기화 한 번과 3D 볼륨,
  Export z 범위가 band를 따르고 손으로 고친 값은 유지, agent 명령(탭, tree 선택,
  camera, graph 범위, 빈 viewer와 graph 거절), 다른 프로세스의 짧은 op 결과가 그
  탭에 나오고 그 channel의 자기 호출을 버림, Auto curve가 보이는 volume과 비어 있는
  새 tag로 loop를 내고 그 마지막 curve를 Roll scan이 씀. `tests/test_remote.py`: project당 GUI 하나가 socket을 열고 죽은
  GUI의 socket은 넘겨받고, 다른 프로세스의 결과는 배열과 함께 닿고 파일을 남기지 않는다. `QT_QPA_OFFSCREEN_NO_GLX=1`로
  DISPLAY와 무관하게 GL 없이 돈다.
- 렌더링(`tests/test_render.py`): Qt platform은 process에 하나이므로
  `tests/gl_render.py`를 xcb의 별도 process로 돌린다(창은 `WA_DontShowOnScreen`).
  layer가 든 model에 나중에 만든 canvas가 layer를 받으며 만든 canvas와 같은
  pixel을 그린다(2D grid, 3D). 손으로 정한 camera는 첫 draw 뒤에도 남는다.
  DISPLAY에 GLX가 없으면 skip한다; 이 기계에서는
  `DISPLAY=:0`.
- pytest는 `tomo_pal`에서 나는 DeprecationWarning만 오류로 만든다. GUI
  stack(napari, npe2, app_model, matplotlib)이 import 때 내는 경고는 우리 것이
  아니어서 그 범위 밖이다.

## 10. 마일스톤

- **M0.** 저장소 골격, env.yaml, 빈 core maturin 빌드, registry + dispatcher +
  project + log.
- **M1.** tomoxide T1(필수), T2, T3.
- **M2.** `bl7c` import/discover/adopt, units, golden import 시험.
- **M3.** raw/align op + GUI Data/Raw/Align 탭.
- **M4.** preview/compare/split, job runner + `recon.run`(4 GPU), Batch/Volume
  탭.
- **M5.** MCP 서버, 등록, e2e. export와 3D 탭.
