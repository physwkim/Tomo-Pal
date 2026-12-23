# Tomo-Pal GUI 사용 설명서

스캔 폴더 가져오기부터 16-bit TIFF 내보내기까지, 한 mount group을 GUI로
처리하는 순서다. 캡처는 빈 프로젝트 `~/work/lamino_pal_guide`(raw root
`~/work/261003_Lamino_test`)에서 시작해 `step800`, `step1000`을 가져오고 group
`mount_step`으로 묶어 끝까지 진행하며 찍었다.

```
tomo-pal-gui --project ~/work/lamino_pal_guide/project.toml
```

`--project`의 `project.toml`이 없으면 **New project** 창이 뜬다. `--project`
없이 띄우면 **Open…**(기존 `project.toml`)과 **Create…**(같은 New project 창)
중 하나를 묻는다. New project 창에서는 raw root와(Create…에서는 작업 폴더도)
네 workflow 중 하나를 고른다: Geometry Tomo/Lamino × Energy Single/XANES.
raw root에서 찾은 scan의 energy가 여럿이면 XANES를 미리 고른다(0.15 eV 안의
값은 한 energy: step scan의 E0는 설정값, fly scan의 것은 읽은 값이다). tilt는
metadata에 없어서 geometry는 직접 고른다. 띄운 뒤에는 File ▸ Open project…로
바꾼다. GUI는 그 프로젝트로 다시 실행된다. New project 창이 떠 있는
동안 agent의 `gui_*` 호출은 창이 사용자를 기다린다는 말과 함께 거절된다. 그 사이
agent가 `project_open`으로 같은 `project.toml`을 만들면 창이 닫히고 GUI가 그
프로젝트로 열린다.

## 0. 화면 구성

![시작 화면](01-start.png)

- **왼쪽 트리**: group ▸ scan(`step1000 (step, bin 2)`) ▸ 그 scan에서 만든
  프로젝트 폴더의 volume(최종 volume, 3D용 축소판 `_binned.h5`), 그리고
  `Artifacts`(정렬·비교 결과 파일). 항목을 누르면 그 대상이 현재 문맥(context)이 된다. volume은 Volume
  탭에서, artifact는 그 파일을 만든 작업의 탭에서 열린다.
- **workflow 줄**(맨 위): 작업 폴더 이름(경로는 툴팁), **Geometry**
  Tomo|Lamino와 **Energy** Single|XANES 버튼, workflow 이름(Tomo, Lamino,
  XANES 3D, Lamino XANES), 그리고 `project.toml`에 적힌 모양. 버튼을 누르면
  `project.workflow`로 바뀌고 탭과 Align 구역이 따라 바뀐다. tilt가 정해진 채
  Tomo로 가면 tilt를 지울지 먼저 묻는다(결정 기록은 남는다). energy series에 든
  scan이 있으면 Single로 갈 수 없고, 그 이유가 아래 상태 표시줄에 나온다.
- **상태 줄**(그 아래): 현재 group과 결정값 `center`, `tilt`, `roll`, `z band`. tilt와
  roll은 프로젝트에 하나라 모든 group이 같이 쓴다. roll은 정하지 않아도 되며
  (frame을 돌리지 않는다) 그때는 회색 `undecided`로 나온다. 괄호는 그
  값을 정한 방법이다. `(rings)`·`(sweep)`·`(eye)`·`(focus)`·`(user)`는 사람이 정한
  것(초록), `(agent)`는 agent가 고른 것(주황), `undecided`는 미정(빨강)이다.
  agent가 고른 값이 있으면 **Confirm agent decisions** 버튼이 나타난다.
  `finals n/m`은 group의 scan 중 최종 volume이 있는 수이고, **Next: …** 버튼은
  다음에 할 탭으로 이동한다(center·tilt 미정이면 Align, 최종 volume이 없으면
  Batch, z band 미정이면 Volume, XANES에서 정합이 없으면 Energy, 피팅이 없으면
  Chemistry, 다 되면 Export). 같은 자리를 다시 잰 series는 `chem.place`로 첫 측정에
  올리고 나면 정합도 피팅도 묻지 않는다. 버튼 글자에는 그 탭에서 할
  일이 붙는다(`Next: Align — decide center and tilt`).
- **탭**: Data → Raw → Align → Energy → Preview → Batch → Volume → Chemistry →
  Export 순서로 진행한다. Energy와 Chemistry는 XANES 프로젝트에만 보인다.
- **오른쪽 Parameters**: 현재 탭의 입력과 버튼. 이미지 viewer가 있는 탭에서는
  그 아래에 napari의 **layer controls**(선택한 레이어의 도구·contrast·색)와
  **layer list**(레이어 목록, 눈 아이콘으로 표시/숨김, 휴지통 버튼으로 삭제, 맨
  아래 줄 오른쪽 집 아이콘이 Reset view)가 붙는다. layer list와 그 버튼들은 지금
  보이는 탭의 viewer에 작용한다. 이 오른쪽 열은 창 높이 전체를 쓰고, 각 칸은
  내용만큼 높이를 받으며 남는 높이는 layer list가 갖는다. 창이 낮아 모자라면
  칸 안에서 스크롤된다(Align, Preview의 Parameters는 1600×1000 창에서 아래 버튼이
  가려져 스크롤해야 보인다). 창을 탭 내용보다 작게 줄이면 탭도 스크롤된다.
- **layer controls**는 영상 레이어의 것이 기본이다. 윤곽선·십자·몽타주 테두리
  같은 덧그림 레이어가 생겨도 선택은 영상에 남는다. ROI처럼 직접 그리는
  레이어는 그것을 만든 버튼이 골라 준다.
- **그래프**: 결과가 없는 그래프는 제목에 그것을 채우는 버튼을 적는다(예:
  `Focus by z draws each slice's focus here`). 선과 음영의 뜻도 제목에 색 이름으로
  적힌다. 곡선의 끝과 봉우리는 테두리에서 떨어지게 축 범위가 잡힌다. 실패
  메시지는 제목에 줄바꿈되어 다 나오고, 그만큼 그래프가 높아진다.
- **이미지 viewer의 마우스**는 silx 그래프와 같다. layer list 아래 버튼 줄 맨
  왼쪽의 두 버튼이 silx 툴바의 Zoom 모드와 Pan 모드다. Zoom 모드(2D 기본)에서는
  왼쪽으로 끌어 그린 사각형으로 확대하고, 오른쪽 클릭 메뉴의 **Zoom Back**으로
  그 전 화면(더 없으면 전체 맞춤)으로 돌아간다. 영상이 바뀌면(새 결과, 다른
  volume) Zoom Back 기록은 지워진다. Pan 모드에서는 왼쪽으로 끌어 옮긴다. 두
  모드 모두 가운데 버튼으로 끌면 옮기고, 휠은 커서를 중심으로 확대·축소한다.
  사각형을 그리는 레이어(ROI)가 선택돼 있으면 왼쪽 끌기는 그 레이어가 쓴다.
  3D는 6절 5번에 있다.
- **아래 Jobs / Log**: 탭 아래에 있다. GPU 작업의 상태·진행률·남은 시간·GPU와
  진행 메시지. GPU 칸은 작업이 시작하며 잡은 GPU이고, 여럿이면 쉼표로
  나뉜다. 몇 번 돌지 미리 모르는 정렬 작업(curve climb·loop, geometry
  loop, holdout, center halves)은 진행률이 시간에 비례하지 않아 남은 시간이
  비어 있다. 끝난(`done`) 작업의 메시지 칸은 비고, 결과는 그 작업의 탭에
  나온다. MCP나 `tomo-pal run`이 낸 작업도 그렇다. 실패하거나 취소된 작업은 멈춘 곳의 메시지를 남긴다. 작업을 고르고
  **Cancel selected**로 취소한다. MCP나 `tomo-pal run`이 돌리는 짧은 op도
  도는 동안 맨 위에 `running`으로 나오고, 같은 버튼으로 취소한다. 그 op가 끝나면
  결과가 그 op의 탭에 버튼으로 돌린 것과 같이 나오고, 창이 그 탭과 그 scan이나
  volume으로 넘어간다. Log 탭은 실행한
  op의 기록이다.
- **창 맨 아래 상태 막대**: 안내와 거절·오류는 20초, 작업 접수(`job … queued`)는
  10초, 작업 진행률은 5초 동안 나왔다가 지워진다.
- **Tools ▸ Run op…**: 아무 op나 고르고(`탭 · op 이름 [cost, GPU]`) 입력을 채워
  **Run**으로 실행한다. 입력은 현재 문맥으로 미리 채워진다. 작업 op는 Jobs에
  올라가고, 나머지는 바로 돌아 결과 JSON과(그 op에 그림이 있으면) 그림을 보여 준다.

## 1. Data: 스캔 가져오기와 group 지정

1. Data 탭을 처음 열면 raw root(읽기 전용) 아래의 스캔 폴더를 자동으로
   찾는다(**Discover**와 같다). 표에는 폴더, tag, 종류(step/fly), 투영 수 N(각도마다
   k장씩 찍은 step 스캔은 `N ×k`; 가져올 때 k장을 평균해 투영 한 장으로 만든다),
   flat 수, 회전 범위, 속도, 노출, 에너지, 이미 가져온 tag(`imported`), 그 scan의
   group이 나온다(오른쪽 칸은 가로 스크롤). TIFF 대신 카메라 h5
   (`TOMO__*.h5`, `FF_bff__*.h5`, `FF_aff__*.h5`)와 `metadata_from_db.txt`만 남은
   fly 폴더도 fly 스캔으로 나오고, 그 TIFF 사본과 같은 h5로 가져온다.

   ![Discover](02-discover.png)

2. 가져올 폴더 행을 고른다(Ctrl/Shift로 여러 개). tag 칸은 더블클릭해 고칠
   수 있다. **bin**(기본 2)을 정하고 **Import selected**를 누르면 폴더마다
   `scan.import` 작업이 하나씩 돈다. Jobs에 `811/811 frames`처럼 진행이
   나오고, 끝나면 `imported` 칸에 tag가 들어가며 트리의 `(no group)` 아래에
   scan이 생긴다.

   ![가져오기](03-import.png)

3. 가져온 행을 고르고 Mount group의 **group** 칸에 이름(`mount_step`)을 쓴 뒤
   **Assign selected**를 누른다. 표의 `group` 칸이 채워지고, 트리에서 scan이 그
   group 아래로 들어가며, 상태 줄에 그 group(`finals 0/2`,
   `Next: Align — decide center and tilt`)이 나온다. 트리에서 group을 누르면 상태 줄이 그 group의 것으로 바뀐다.
   **Ungroup selected**는 group에서 뺀다. 이미 만든 h5는 **Adopt an h5…**로
   들인다.

   ![group 지정](04-assign.png)

## 2. Raw: 원본 투영 확인

1. 트리에서 scan을 고르고 Raw 탭으로 간다. 슬라이더로 투영을 넘기며, 위
   글줄에 투영 번호와 각도, 그리고 한 바퀴의 투영 수·각도 범위·간격과
   "first + 360°"에 해당하는 투영 번호가 나온다(`full turn: 1001 projections,
   0.00° to 360.00°, step 0.3600° (±0.0600), first + 360° at 1000`).

   ![원본 투영](05-raw.png)

2. **Mean**(every n-th)은 n장마다의 평균 투영을 만든다.
3. **Drift**는 360° 뒤의 투영을 첫 투영과 비교한다. 첫 투영은 초록(`first`),
   360° 뒤 투영은 자홍(`turn`)으로 겹쳐지고, 버튼 아래에 어긋남이 나온다
   (`projection 1000 against 0: dy +0.4 px, dx -12.8 px (full resolution)`).

   ![드리프트](06-drift.png)

4. **Tilt flow**는 optical flow로 tilt를 어림한다. tilt scan의 교차 확인용이고
   결정값이 되지 않는다.

## 3. Align: 회전 중심과 tilt 결정

### 3.1 Center estimate

**Estimate center**를 누른다. tomo 프로젝트는 먼저 **method**에서 **Vo**(sinogram의
Fourier 대칭), **Entropy**(slice의 entropy 최소), **Phase correlation**(첫 투영과
180° 반대편 투영의 거울상) 중 하나를 고른다. lamino 프로젝트는 **Rings**뿐이라
method 줄이 없다. 어림한 중심은
3.2의 **center px**에 채워지고, 다른 scan을 고르면 지워진다. Vo·Entropy·Phase
correlation은 `Vo: center 1009.11 px on slices 540–549, the sweep's center`처럼
보여 주며, 그림이 없으므로 결정은 sweep에서 한다.

**Rings**는 **every n-th**(10)와 **row bands**(4)를 정해 투영의 링에서 중심을
어림하고 `center 992.11 px, prominence 3.1; bands 987.4, 991.5, 989.3, 996.8
(spread 9.4 px), the sweep's center`처럼 보여 준다. prominence가 8 미만이면 주황
글씨다(믿기 어려움). 이 값을 쓰려면 **Decide center (rings)**를 누른다. viewer는
평균 투영 위에 전체 중심(노랑)과 band별 중심(청록) 선을 그린다.

![rings](07-rings.png)

### 3.2 Center sweep

1. **center px**(비우면 group 값, 없으면 rings 값, tomo는 Vo 값), **± px**, **step px**,
   **tilt °**(비우면 프로젝트 값, 없으면 20), **slice**(viewer에 보일 slice,
   비우면 z band 가운데)를 정하고 **Sweep**을 누른다. group에 z band가 있으면
   focus는 그 band 전체 slice의 평균이고(slice마다 봉우리 중심이 달라서다.
   후보마다 band를 한 번씩 재구성하므로 몇 분 걸린다), 없으면 그 slice 하나의
   값이다. 위 글줄에 판정과 실제로 쓴 값이 나온다.
   `resolved`(초록)는 봉우리가 하나로 분명한 것, `ambiguous`(주황)는 경쟁
   후보가 가까운 것, `railed`(주황)는 봉우리가 범위 끝에 걸린 것이다. 예:
   `ambiguous: center 1009.11 px on slice 545 at tilt 20° (center from rings);
   rivals 976.11 (−5.2%): compare them by eye`. `railed`이면 **Widen range**
   버튼이 나타나 그 봉우리를 중심으로 두 배 범위로 다시 sweep한다.
2. viewer에는 후보 중심마다의 slice가 쌓이고, 왼쪽 위에 그 후보의 중심값과
   `(best)`·`(rival)`이 붙는다. 아래 그래프에는 중심별 focus 값과 best(초록 선),
   경쟁 후보(주황 선)가 나온다.

   ![center sweep](08-sweep.png)

3. 후보는 슬라이더, 그래프 클릭 중 하나로 고른다. 고른 후보는 그래프에 파란
   선(picked)으로 나온다.

   ![후보 고르기](09-pick.png)

4. **Compare by eye**는 best와 그 경쟁 후보, 고른 후보를 각각 전체로 재구성해
   band 가운데 slice를 타일로 나란히 보여 준다(작업). 각 타일 안에 중심값이
   붙고, 아래 그래프는 중심별 focus다. 타일이나 그래프를 눌러 고르면 그 타일에
   파란 테두리가 생긴다.

   ![눈으로 비교](11-compare.png)

5. 고른 후보로 **Decide selected center**를 누르면 상태 줄의 center가 바뀐다.
   `resolved` sweep의 best를 그대로 정하면 `(sweep)`, 그 밖에는 `(eye)`가 붙는다.

### 3.3 Tilt

**tilts °**에 후보를 공백으로 쓰고(`16 18 20 22 24`) **Tilt scan**을 누른다(작업).
위 줄은 tilt별 band 가운데 slice, 아래 줄은 같은 tilt의 xz 단면이며 각 타일에
tilt가 붙는다. 아래 그래프의 tilt별 focus는 회색의 참고값이다. 그 추세는
실행마다 달라 tilt를 정할 근거가 되지 않으므로(그래프 제목에 적혀 있다) 타일을
눈으로 비교한다. 타일이나 그래프를 눌러 고르면 그 타일에 파란 테두리가 생긴다.
**Decide selected tilt**를 누른다. tilt는 프로젝트에 하나라 모든 group이 같이
쓴다: 이미 정했으면 다른 group에서는 이 단계를 건너뛴다.

![tilt scan](13-tilt.png)

### 3.4 Shift curve와 roll

1. 프로젝트 트리에서 그 scan을 재구성한 volume을 고른다. Align 탭으로 돌아와
   **Auto curve**를 누른다(작업).
   - 작업은 매 round 다음 일을 한다: 각 frame이 volume의 재투영과 얼마나
     어긋났는지 재고, 그만큼 frame을 옮겨 새 scan으로 쓰고, 그 scan을
     다시 재구성한다.
   - frame마다 잰 값으로 그 frame을 옮긴다. 이웃 frame들의 중앙값에서 5 px
     넘게 벗어난 frame은 정합에 실패한 것으로 보고 평활 곡선(1°)으로 옮긴다.
   - 한 round가 평활 곡선을 0.1 px보다 덜 움직이면 멈춘다. Auto curve 옆
     칸의 round 수(`at most 12 rounds`)를 다 돌아도 멈추는데, 그때는
     수렴하지 않은 것이다.
   - **new tag**를 비우면 `<scan>_curve`부터 아직 없는 첫 이름이 새 scan이
     된다.
   - **stage curve** 칸에 스테이지 곡선을 넣으면 round 0 전에 스테이지 흔들림을
     먼저 빼고 시작한다. 칸 옆 **…**로 파일을 고르거나 칸에서 Enter를 누르면
     그 곡선이 아래 그래프에 그려진다.
   - **Stage curve…**는 보관함의 곡선 목록을 연다. 곡선을 체크하면 각 곡선과
     평균이 dx·dy 그래프에, 각 곡선이 평균과 닮은 정도(r)가 표에 나온다. r이
     0.8 아래로 주황색이면 다른 스테이지·검출기이거나 수렴하지 않은 곡선이니
     체크를 푼다. **Make**를 누르면 체크한 곡선의 평균이 stage curve 칸에
     들어간다. **Add files…**로 다른 곡선 파일을 보관함에 넣는다.
   - **Keep curve**는 마지막으로 보인 Auto curve가 수렴했을 때 그 마지막
     곡선을 보관함에 넣는다. 보관함은 프로젝트 밖
     (`~/.local/share/tomo-pal/stage`)이라 다음 빔타임에도 쓴다. 곡선을
     빼려면 그 폴더에서 파일을 지운다.
2. 끝나면 아래 그래프에 round별 띠 평균 focus가 그려진다. 마지막 점은 마지막
   round의 곡선으로 옮긴 frame, 곧 저장된 scan의 것이다. viewer에는 round마다
   그 round가 잰 띠의 한 층이 한 줄로(`round 0`, `round 1`, …), 그 아래 줄에
   같은 띠의 xz 단면이(`xz 0`, …) 나란히 나온다. 마지막 쌍이 저장된 scan의
   것이다. 곡선이 시료를 띠 안에서 옮기므로 뒤 round의 그림은 `round 0`의
   층을 찾아 그 자리에 맞춘 것이다. 재구성한 volume의 slice가 아니라 round가 back-projection한 띠이고,
   그 파일(`artifacts/<new tag>_rounds.h5`)이 없으면 나오지 않는다.
   위 글줄에는 몇 round를
   돌았는지와 center 변화(`center 1055.76 → 1047.00 px`), focus 증가율, 수렴
   여부가 나온다. round는 곡선이 0.1 px 미만으로 움직이면 멈춘다. `not converged
   within 12 rounds: the curve still moving 1.70 px`처럼 끝까지 곡선이 크게
   움직였으면 frame과 맞지 않는 층을 잰 것이니 그 곡선은 쓰지 않는다.
   - **Hold-out**는 method 칸의 방식이 이 시료에서 스테이지의 움직임을
     찾는지, frame의 잡음에 맞추는지 가린다(작업, Auto curve 한 번만큼 걸린다).
     짝수 frame과 홀수 frame을 `<new tag>_even`, `<new tag>_odd` scan으로 써서
     따로 정렬하고, 각 절반의 곡선을 그것을 보지 못한 다른 절반에 매긴다.
     new tag를 비우면 `<scan>_holdout`부터 아직 없는 첫 이름을 쓴다. 그래프와
     위 글줄에 곡선마다 띠 focus 증가율 셋이 나온다: 자기 절반, 보지 못한
     절반, 그 절반을 곡선의 center만으로 옮긴 것. 앞의 둘이 비슷하고 셋째보다
     훨씬 크면 곡선은 스테이지의 것이다. 둘째가 셋째 이하이면 잡음에 맞춘
     곡선이라 빨간 글씨로 알린다.
3. **Roll scan** 옆 칸에 roll 후보를 쓰고(`-0.4 -0.2 0 0.2 0.4`) **Roll scan**을
   누른다(작업).
   - 마지막으로 보인 Auto curve의 마지막 curve로 frame을 옮긴 뒤, roll마다
     돌려서 재구성한다. Auto curve 결과가 없으면 artifacts 아래의 그 curve
     파일을 트리에서 골라 불러온다.
   - 결과 화면은 Tilt scan과 같다. 위 줄은 roll별 slice, 아래 줄은 xz 단면이다.
   - `resolved`이면 찾은 roll이 그래프에 녹색 선으로 나온다.
4. **Decide roll**은 고른 타일의 roll(`eye`)을, 고른 타일이 없고 `resolved`이면
   찾은 roll(`focus`)을 프로젝트의 roll로 정한다. 상태 줄의 `roll`에 나온다.
5. **Apply roll**은 작업 하나로, 마지막으로 보인 Auto curve의 마지막 curve로
   frame을 옮기고 정한 roll만큼 돌려 `<new tag>_roll` 새 scan을 쓴 뒤, 그 curve의
   다음 center와 같은 tilt·레시피로 재구성한다. 다른 group에서는 Auto curve를
   돌린 뒤 Roll scan 없이 Apply roll만 누른다.

6. roll이 큰 장착에서는 new tag 칸 옆 **with roll**을 켜고 **Auto curve**를 누른다
   (작업). 곡선을 구하고 roll을 scan하는 일을 roll이 더 움직이지 않을 때까지
   되풀이하고, frame을 곡선으로 옮기고 그 roll만큼 돌린 새 scan
   (`<scan>_geometry`)과 그 volume을 남긴다. center는 곡선을 구한 roll에 따라
   달라지므로, 3–5를 한 번만 지나면 roll 0에서 구한 center가 남는다
   (0.6° 돌린 quartz에서 0.45 px). 곡선을 한 번 더 구하는 만큼 오래 걸린다.
   - 끝나면 마지막 cycle의 roll scan이 Roll scan 화면처럼 나오고, 그래프에는
     cycle마다의 roll scan이(마지막이 검정) 나온다. 녹색 선이 새 scan을 돌린
     roll이다.
   - 수렴했으면 **Decide roll**이 그 roll을 프로젝트의 roll로 정한다. 새 scan은
     이미 그 roll로 돌린 것이라 Apply roll은 누르지 않는다.

## 4. Preview: 레시피 확인과 품질 비교

1. Preview 탭을 열면 현재 문맥으로 미리보기가 돈다(지난번 뒤 입력이 바뀌었을
   때만). 위 글줄에 쓴 중심·tilt·단면 위치·volume 깊이·레시피가 나오고
   (`center 1009.11 px, tilt 20°, z 545 y 512 x 512 of depth 1090;
   algorithm=fourierrec, filter_name=parzen, …`), z·y·x 세 단면이 격자로 나온다.

   ![미리보기](15-preview.png)

2. Parameters에서 **Recipe**(비우면 프로젝트 레시피: algorithm, filter_name,
   remove_stripe_method, retrieve_phase_method, more fields에 JSON),
   **Geometry**(비우면 group의 center px, 프로젝트의 tilt °), **Planes**(z 슬라이더, y,
   x)를 바꾸면 다시 계산한다. **Preview**는 입력이 같아도 다시 계산한다.
3. CNR을 재려면 **Add ROI layer**를 누른다. `ROI` 레이어가 사각형 그리기
   상태로 골라지고, 아래 상태 막대에 "draw the signal rectangle first, the
   background second"가 나온다. z 단면 위에 신호 영역을 먼저, 배경 영역을
   그다음에 끌어 그린다. ROI가 없으면 비교는 돌지만 CNR 칸이 빈다.

   ![ROI](16-roi.png)

4. **Compare recipes** 칸에 레시피 변형을 한 줄에 JSON 객체 하나씩 쓴다
   (비우면 기본값들). 예:

   ```
   {"filter_name": "parzen"}
   {"filter_name": "shepp"}
   {"remove_stripe_method": "fw"}
   ```

   **Compare**를 누르면 작업으로 돈다. Jobs에 `filter_name=parzen: row
   1090/1090`처럼 변형별 진행이 나온다.

   ![비교 실행 중](17-compare-running.png)

5. 끝나면 위 글줄이 `3 variants at z 545, xz at y 512; pick a row`가 되고, 표에
   variant, signal μ, background μ, background σ, CNR(= |μs − μb| / σb), window가
   나온다. 행을 고르면 그 변형의 z slice와 xz 단면이 그 변형의 window로 보인다.
   이 예에서는 parzen 0.1758, shepp 0.09929, fw 0.06258이다.

   ![CNR 표](18-cnr.png)

6. **Even/odd split**(Compare 아래, Parameters를 스크롤)은 투영을 짝수·홀수
   절반으로 나눠 각각 재구성하고(작업), 위 글줄에 두 절반의 투영 수, 상관계수,
   FRC 해상도를 보여 준다(`halves 501/500 at z 545, correlation 0.729, FRC
   resolution 13.8 px`). 아래 그래프는 FRC 곡선과 회색 1/7 기준선이다. 두 절반은
   `half even`, `half odd` 레이어이며(처음엔 even만 보임) layer list의 눈
   아이콘으로 바꿔 본다.
   - step scan의 마지막 360° 투영은 첫 투영과 같은 각도라서 빼고 나눈다. 위
     예는 빼기 전의 값이고, 지금은 `halves 500/500`이 된다.

   ![FRC](19-frc.png)

Compare/Split 결과(표, 변형 레이어)는 위 입력을 바꾸거나 **Preview**를 누를
때까지 남는다. 트리의 Artifacts에서 결과 파일을 누르면 다시 보인다. 결과
파일(`<tag>_recipes_c<center>_t<tilt>_<hex>.h5`, `<tag>_split_…`, Align의
`<tag>_centers_…`, `<tag>_tilts_…`) 이름 끝의 6자리 hex는 입력 전체의
digest라서, ROI·z·후보를 바꿔 다시 돌리면 앞 결과를 덮지 않고 새 파일이 된다.
입력이 같고 그 작업 뒤 프로젝트와 데이터가 바뀌지 않았으면 다시 돌리지 않고 그
작업의 결과를 보여 준다. 그 사이 프로젝트가 바뀌었으면(예: 값을 Decide함) 같은
입력은 `… exists; pass overwrite to replace it`으로 거절되고, GUI는 `… exists.
Replace it?`라고 물어 Yes면 그 결과 파일을 덮어쓰며 다시 돌린다.

## 5. Batch: 최종 volume 재구성

1. 위 머리글에 group과 적용될 레시피가 나온다(`group mount_step: recipe [recon]
   algorithm = 'fourierrec', filter_name = 'parzen', dtype = 'float32'`). 표는
   group의 scan마다 center px, tilt °, algorithm, filter, 출력 파일, 상태(`exists`,
   `to make`, `not recorded`, `not a final volume: <이유>`)다. 아래에 프로젝트가
   쓰는 GPU의 사용 여부가 나온다. GUI·MCP·작업의 GPU op는 모두 이 GPU들 중 빈
   것을 그때그때 잡고, 다 차 있으면 빌 때까지 기다린다(GUI 몫으로 남겨 두는 GPU는
   없다). **project GPUs**의 checkbox로 쓸 GPU를 고른다. 모두 켜면 기계의 GPU
   전부이고(기본), 하나는 남아야 한다.

   ![batch](20-batch.png)

2. 만들 scan을 고르고 **Run selected**를 누르면 scan마다 작업이 하나씩 돈다.
   작업은 시작할 때 빈 GPU를 잡는다. tomoxide가 여러 GPU에 나눠 빨라지는
   경우에만 GPU를 여럿 잡는다: laminography의 fbp·linerec, phase retrieval을 켠
   평행빔 fbp·linerec. 그때는 기다리는 다른 작업과 빈 GPU를 고르게 나눠 잡고,
   혼자면 쓸 수 있는 만큼 잡는다. 기본 레시피(fourierrec)를 비롯한 다른 경우는 GPU
   하나를 잡는다. 이미 있는 volume을 다시 만들려면
   **overwrite an existing volume**을 켠다. 실행 중인 행의 상태는 `running`이고
   아래 줄에 쓰는 GPU가 `busy`로 나온다.

   ![실행 중](21-batch-running.png)

3. 끝나면 상태가 `exists`, 상태 줄이 `finals 2/2`가 된다. z band가 아직
   미정이므로 다음은 `Next: Volume — read the z band`이다.

   ![완료](22-batch-done.png)

   만든 volume은 project에 그 scan의 최종 volume으로 적히고, 에너지 정합,
   texture, chemistry는 이 기록만 읽는다. 기록이 생기기 전에 만든 volume은
   상태가 `not recorded`이고 `finals`에 세지 않는다. 그 행을 골라 **Adopt
   selected**를 누르면 그 scan의 최종 volume으로 한 번 적힌다(`recon.adopt`).
   그 scan 전체의 volume이 아닌 파일은(다른 bin, 일부 slice나 frame, 앱 밖에서
   바뀐 기록된 파일) 상태가 `not a final volume: <이유>`이고, 최종 volume이 없는
   것으로 세며, 그것을 읽는 작업은 이유를 들어 거부된다.

4. 다른 컴퓨터에서 돌리려면 **copy for GPU**를 고르고 **Copy commands**로 셸
   명령을 복사한다. 명령은 스캔마다 작업 폴더의 `batch/<tag>.json`에 적어 둔
   인자를 읽고, GPU는 `--gpu`에 프로젝트의 번호로 준다(고를 수 있는 것은
   프로젝트가 쓰는 GPU, 모두 켜 두었으면 이 기계의 GPU). 손으로 고칠 때
   `--gpu 1,2`처럼 쉼표로 여럿을 주면 작업은 그중에서 GPU를 잡는다.

## 6. Volume: 결과 보기와 z band 결정

1. 트리에서 최종 volume을 누르면 Volume 탭에서 열린다. 머리글에 파일, 크기,
   dtype, tag, bin, center, tilt가 나온다(`1090×1024×1024 float32; tag step1000,
   bin 2, center 1009.11 px, tilt 20°`). Slices 페이지에는 z slice, xz, yz 단면과
   그 아래 focus 그래프가 있고, 노란 십자가 세 단면의 교차점이다. 초록 글은
   시야(FOV) 분석이다(`every projection saw a disk of up to 504 px; its whole
   disk on slices 184-906 (the cyan lines)`). 청록 원과 선이 그 범위다. z band가
   미정이면 first/last slice는 volume 전체(0–1089)다.

   Windows에서는 volume을 열 때 파일 전체를 메모리로 읽는다(4.3 GiB에 수 초).
   Windows는 프로세스가 열거나 매핑한 파일을 교체하지 못하므로, 보는 동안에도
   job이 그 파일을 덮어쓸 수 있게 파일을 잡아 두지 않는 것이다. 그래서 거기서는
   메모리에 들어가는 volume만 열 수 있다.

   ![volume](23-volume.png)

2. 한 단면을 더블클릭하면 십자가 그 점으로 옮겨지고 다른 두 단면이 따라간다.

   ![십자 이동](24-cross.png)

3. z band: **every n-th slice**를 정하고 **Focus by z**를 누르면 slice별 focus
   그래프가 나오고 **first slice**, **last slice**가 제안 band로 채워진다(이
   예에서는 376, 1072). 그래프의 음영은 제안 band(회색), 시료 밖 공기(파랑),
   z wrap(주황)이고, 회색 선은 focus 봉우리(peak), 두 파란 선은 first/last
   slice이며 끌어서 옮길 수 있다. tomography 프로젝트에서는 z wrap이 없고, 제안
   band가 공기보다 선명한 가장 긴 구간, 곧 시료를 받친 needle 같은 mount까지
   포함한 물체 전체이므로 시료만 남기려면 first/last slice를 옮긴다. 값을 확인하거나 고친 뒤 **Decide z band**를
   누르면 그 범위(양 끝 포함)가 group의 z band가 되어 상태 줄이 `z band:
   376–1072 (bin 2) (focus)`, `Next: Export — export the finals`가 된다.

   ![focus by z](25-focus-by-z.png)

4. 3D: **Bin 2×2×2 for 3D**로 이 volume의 축소판 `<stem>_binned.h5`를
   만든다(작업). 끝나면 3D 페이지에 `3D` 레이어가 생기고, **rendering**(mip 등)과
   **depiction**(volume/plane)을 고른다. contrast는 rendering이 z 방향으로 그리는
   상(mip은 최댓값 투영)의 0.5–99.5% 구간이고, rendering을 바꾸면 다시 정해진다.
   3D 페이지에서는 layer controls/list가 3D 레이어의 것으로 바뀌고, Slices로
   돌아가면 다시 z slice의 것(controls는 영상의 것, list는 영상과 덧그림 cross,
   fov)이 된다.

   ![3D](26-3d.png)

5. 3D에서는 첫 버튼이 Rotate 모드가 된다. 왼쪽으로 끌어서 돌리고, Pan 모드나
   가운데 버튼, Ctrl+왼쪽으로 끌어서 옮기고, 휠로 커서 아래 점을 향해 확대한다.
   **Save the view**는 지금 보이는 화면을 `artifacts/figures` 아래 PNG로 저장한다.

   ![3D 회전](27-3d-rotated.png)

## 7. Export: 내보내기

1. **Slices [z0, z1)**에는 group의 z band가 채워진다(z band 376–1072 →
   z0 376, z1 1073; z1은 포함하지 않음). 그래프는 각 버튼이 채운다.

   ![export](28-export.png)

2. **Window**는 그 범위를 8 slice마다 읽어 히스토그램과, TIFF가 0–65535로
   옮겨질 창(p0.1–p99.9, 파란 선)을 계산한다(`slices [376, 1073), every 8th:
   window [-0.002827, 0.002943] → 0–65535`).

   ![window](29-window.png)

3. **Maximum intensity projections**는 z, y, x 방향 MIP를 만든다(작업).
   결과는 `artifacts/<stem>_z<z0>-<z1>_mip.h5`다. y, x 방향 MIP의 행은 z0부터
   센 slice다.

   ![MIP](30-mip.png)

4. **16-bit TIFF**는 그 범위를 window로 16-bit BigTIFF
   `<stem>_z<z0>-<z1>_16bit.tif`(프로젝트 폴더)에 쓴다(작업). 끝나면 volume을 적은
   머리글 아래 줄에 작업, 파일, slice 수, window가 나온다(`…_z376-1073_16bit.tif,
   697 slices, window [-0.002827, 0.002943]`). MIP도 같은 줄에 나온다.

   ![TIFF](31-tiff.png)

## 8. XANES: energy series, Energy, Chemistry

XANES 프로젝트(Energy 버튼이 XANES)에서만 보이는 부분이다. 한 시료를 흡수단을
지나는 여러 energy로 찍은 scan들을 한 series로 묶고, 기준 energy에 맞춰 정합한
뒤 voxel마다 스펙트럼을 피팅한다. 순서는 series 지정(Data) → 기준 energy와
광학(Energy) → 기준 energy에서 center·tilt·z band 결정(Align, Volume) → 배율
보정(Energy) → energy마다 최종 volume(Batch) → 3D 정합(Energy) → 피팅(Chemistry)이다.

### 8.1 Data: energy series 지정

가져온 scan 행들을 고르고 Energy series의 **series** 칸에 이름을 쓴 뒤 **Put
selected in series**를 누른다(`energy.series`). 표의 `series` 칸이 채워진다.
한 series는 energy마다 scan을 하나만 가진다. **E (eV)** 칸을 비우면 가져올 때
적힌 energy를 쓰고, 값을 쓰면 고른 scan에 위에서부터 하나씩 준다. **Take
selected out**은 series에서 뺀다.

### 8.2 Energy: 기준 energy, 배율 보정, 3D 정합

위의 **series**에서 series를 고르면 그 scan들이 energy 순으로 나온다: E, tag,
kind, bin, group, scale, shift x, y, z, fit, residual, state. 오른쪽 위 badge는 기준
energy다(`reference: undecided`는 빨강).

1. **Reference energy**: 행을 고르고 **Make selected the reference**를
   누른다(`energy.reference`). center와 sample band는 이 energy에서 정하고
   다른 energy는 모두 여기에 맞춘다. **Clear the reference**는 미정으로 되돌린다.
2. **Zone-plate optics**: **magnification**(series의 최저 energy에서의 공칭
   배율)과 **optical axis px**(광축이 detector와 만나는 x, y, full-resolution
   px; 비우면 detector 가운데)를 쓰고 **State the optics**를
   누른다(`energy.optics`). zone plate의 초점거리가 energy에 따라 커져서
   energy마다 배율이 다르다. 표의 `scale`이 기준 energy의 배율로 맞추는 값이다.
3. **Magnification correction**: 행을 고르고 **Correct selected**를 누르면
   (`energy.apply`, 작업) 그 energy의 원본 frame을 광축 기준으로 scale만큼
   다시 읽어 새 scan으로 쓴다. **new tag**를 비우면 `<scan>_m`(이미 있으면
   `_m2`, …)이다. 새 scan이 series에서 그 energy 자리를 넘겨받고 원본은
   series에서 빠지며, state에 `corrected`로 보인다. **shift curve**에 그
   scan의 `align.curve_measure` 결과(`…` 버튼으로 고른다)를 주면 frame마다
   그 curve만큼 함께 옮긴다.
4. energy마다 Batch에서 최종 volume을 만든다(5장).
5. **3D registration to reference**: **Register all to …**를 누르면
   (`energy.register`, 작업) energy마다 최종 volume을 기준 energy의 volume에
   평행이동, 회전, 배율, 변형의 순서로 맞춘다(group의 sample band가 정해졌으면
   그 band에서). 회전, 배율, 변형은 두 volume에서 짝지은 입자들의 중심으로
   찾으므로, 입자 안의 화학 상태 차이가 배율로 읽히지 않는다. 짝이 8개
   미만이면(물체가 한 덩어리인 시료 등) 평행이동만 찾는다. 그 위에 물체를
   작은 block으로 나누어 block마다 남은 이동을 재고, 거기서 세 축 공통의 배율 하나와
   작은 회전(stretch)을 찾아 얹는다. 남은 이동이 줄 때만 쓰며, `fit` 칸에 마우스를
   올리면 그 배율의 %가 보인다. 표의 `shift x, y, z`(voxel)는 band 가운데가 옮겨진 양이고,
   `fit`은 찾은 배율(`x1.00000`), 회전(°), 변형의 최대 길이(voxel)다.
   `residual`은 맞추는 데 쓰지 않고 따로 둔 block(셋 중 하나)에 찾은 변환으로
   읽은 뒤에도 남은 이동의 RMS로, 정합을 맞추지 않은 곳에서 확인한 값이다(값
   뒤에 `blocks`). 입자가 떨어져 있거나 band가 얇아 block이 12개 미만인
   시료는 물체 윤곽이 네 구역에서 어긋난 양으로 잰다(`outline`). **residual limit vox**(기본 0.5)를
   넘으면 state가 `check`(주황)다.
   최종 volume을 다시 만들거나 기준을 바꾸면 `registration stale`로 바뀌고
   숫자가 지워진다. 다시 정합한다.

### 8.3 Chemistry: 피팅과 결과 보기

위의 **series**에서 series를 고르면 그 series의 가장 새 fit이 나온다. 오른쪽 위
badge가 `of the stack as it stands`(초록)이면 지금 정합의 것이고, `of an earlier
stack or registration: Run fit again`(주황)이면 다시 돌려야 한다. 파라미터 칸은
그 fit을 돌린 값으로 채워진다.

1. **Edge jump**: **pre-edge below**와 **post-edge above**(eV)를 쓴다. 그 아래와
   위 energy들의 평균 차가 edge jump고, 스펙트럼은 이것으로 정규화한다.
2. **Mask**: edge jump가 99.5 백분위의 **jump fraction**(기본 0.25)을 넘는
   voxel만 남기고 구멍을 메운다. **Largest connected component**는 가장 큰
   덩어리만 둔다. 모든 투영이 본 원판(기준 볼륨의 valid FOV) 밖은 mask에
   들지 않는다: 일부 각도만 본 곳이라 값을 믿을 수 없다.
3. **Region**: 입자가 여럿 맞닿은 시료는 전체를 한 번에 피팅하면 어느 입자의
   것도 아닌 결과가 된다. **Find grains**는 기준 energy 볼륨을 입자로 나눈
   것(`chem.particles`; 아직 없으면 그 작업을 먼저 낸다)에서 stack 안에 온전히
   든 가장 큰 입자들의 box를 큰 순으로 보이고, **grain**에서 하나를 고르면
   **box**(z, y, x의 시작-끝 voxel)와 **neck**이 채워진다. box를 직접 써도
   된다. neck은 Largest connected component와 함께, mask를 그 voxel만큼 깎아
   맞닿은 이웃을 떼어낸다. box를 비우면 stack 전체를 피팅한다.
4. **Smoothing**: 둘을 차례로 한다. **voxels**는 energy마다 volume을 3D
   Gaussian(**sigma**, 0이면 안 함)이나 3D median(**size**, 홀수)으로 다듬는데,
   mask 안 voxel끼리만 써서 입자 가장자리가 바깥 배경과 섞이지 않는다.
   **spectra**는 그 뒤 voxel마다 스펙트럼을 Savitzky–Golay나 median(**width**,
   홀수)으로 다듬는다. None이면 안 한다.
5. **Fit**: **metric**은 white line을 찾는 법이다. quadratic은 최대 둘레 **fit
   points**개 energy에 2차식을 맞추고, Gaussian kernel은 **kernel sigma eV**의
   국소 회귀다. **WL range**(from, to eV)는 white line을 찾는 범위고, 농도는 그
   범위 안에서 0..1이다.
6. **Run fit**을 누른다(`chem.fit`, 작업). 정합된 stack이 없거나 지금 정합의
   것이 아니면 `energy.stack` 작업이 먼저 돌고, 끝나면 피팅이 이어진다. 정합이
   없거나 stale이거나 `check`인 energy가 있으면 stack이 거절된다. Energy 탭에서
   먼저 고친다.

결과는 세 그래프다.

- **map**(napari viewer): Absorbance(**absorbance at**에서 고른 energy의
  stack), Edge jump, e50, White-line energy가 layer 하나씩이다. 처음에는
  Absorbance 위에 White-line energy가 보이고, 나머지는 layer list에서 켠다.
  겹쳐 보기, 투명도, contrast, colormap은 다른 탭의 viewer처럼 layer list와
  layer controls에서 정한다. **z** 슬라이더로 slice를 옮긴다. mask 밖의 white
  line과 e50은 투명하다. layer list에서 White-line energy나 e50을 고르면
  **range**에 `from, to` eV를 적어 그 layer의 색 범위를 정한다(layer controls의
  contrast limits와 같은 값이다). e50이 있는 voxel이 하나도 없으면(측정한
  energy가 edge의 절반 지점을 건너뛰면) e50 layer는 비고, fit 정보 줄에 그
  까닭이 적힌다.
- **spectrum**: map을 클릭하면 그 둘레 3×3×3 voxel의 평균 스펙트럼(검정)이
  mask 평균(회색 점선), 그 voxel의 white line(빨강)과 함께 나온다. 제목에 그
  자리의 white line과 e50이 적힌다.
- **white-line histogram**: start, split, stop 세 선을 끌어 옮긴다. start와
  stop은 white-line map의 색 범위고(**range**에 적은 값과 같다), 아래 줄에 split 아래·위 voxel 비율이
  나온다(`<n>% below <split> eV, <m>% above, of the mask's <N> voxels with a white line`).

**Save results h5**는 보이는 fit을 고른 곳에 복사한다(peak_energies,
concentration, e50, edge_jump, mask, energies, histogram).

**3D view**는 보이는 fit의 box를 따로 뜨는 창에 3D로 그린다. voxel마다 white
line(또는 **map**에서 e50)의 색이고 mask 밖은 투명하다. 색 범위, colormap,
gamma는 그 map의 layer를 따른다: 범위는 white line이 histogram의 start와 stop,
e50이 e50 layer의 **range**이고, colormap과 gamma는 각 layer controls에서 고른
것이다. 창을 연 채로 바꿔도 바로 따라간다. **opacity**를 낮추면 속이 비쳐 보이고, **cut away**로
z, y, x 한 slice의 한쪽을 덜어내 단면을 본다. 끌면 돌고 휠로 확대한다.

### 8.4 Chemistry: 방향성(texture) 보정

결정이 입자 반경을 따라 정렬된 입자는, 조성이 고르더라도 white-line map에서
테두리의 white line이 높게 읽힌다(가짜 쉘; 기본 색 hsv_r2g에서는 초록 쪽 테두리). 빔이 수평 편광이라 결정 방향에 따라 흡수가
달라지기 때문이다(선형 이색성). **Texture** 칸이 이를 voxel마다의
스펙트럼에서 뺀다.
CT(tomo) 프로젝트와 laminography 프로젝트에서 똑같이 쓴다.

1. series를 fit까지 마친다(8.3).
2. **Run texture correction**을 누른다(`chem.texture`, 작업). 입자를 나누고,
   energy별 이색성 계수를 frame에서 읽은 뒤, series의 가장 새 fit을 같은
   설정으로 다시 하되 voxel마다 스펙트럼에서 이색성 몫을 먼저 뺀다.
   재구성과 정합은 다시 하지 않는다. 결과는 같은 series의 fit
   `…_tex.h5`이고 원래 fit은 그대로 남는다.
3. 끝나면 이색성을 뺀 fit이 보인다. **Show before / after**로 보정 전과
   후를 오간다. 상태 줄에 층별(안쪽부터 넷) "적도 − 중위도" white line 차가
   보정 전·후로 나온다. 0에 가까울수록 방향성이 남지 않은 것이다.

white line이 실제로 이동한 것은 보존되지만, 이색성 계수 스펙트럼과 모양이
같은 실제 스펙트럼 변화는 함께 빠진다. 입자가 서로 맞닿은 곳의 값은 보정
후에도 믿기 어렵다.
