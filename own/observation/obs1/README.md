# Observation 1 · 보정음을 이용한 두 좌석 추정

N01 A1 16채널 재생 녹음의 측정 코드, 구간별 CSV, 논문 그림, 기존 배포 ZIP을 옮긴 작업본이다. 이전 baseline 디렉터리와 원본 WAV는 보존했다. 측정 코드와 그리기 코드는 이 폴더에 출력하고 baseline/observations/uma16-n01의 공용 모듈을 재사용한다. [측정 방법 및 재현 명령](METHODS.txt)

세 개 개념 그림은 a1-localization-{a-setup,b-individual,c-joint}, 성능 그림은 a1-overlap-retrieval-{a-seat-spacing,b-level-gap}, 보정 비교는 a1-seat-signatures이다. 이전에 개별 삭제한 합본과 (d)는 작업본에 복원하지 않았다. 기존 ZIP은 옮길 당시의 아카이브이므로 (d)를 포함한다. 작업본의 LaTeX 예시는 현존하는 a·b·c 개별 PDF를 직접 참조한다. draw.py와 draw_experiment.py의 전체 재생성 명령은 역사적 합본도 다시 내보낼 수 있다.

### 개별 좌석과 좌석 쌍의 점수는 어떻게 다른가?

[투영 도식 및 실측 비교 (PDF)](a1-seat-fitting-geometry.pdf) · [600 dpi PNG](a1-seat-fitting-geometry.png)

위쪽 화살표는 한 시간·주파수에서의 투영을 단순화한 개념도다. $x$는 16개 마이크의 복소 관측값이고, $h_k$는 좌석 $k$에서 보정음을 재생해 얻은 단위 길이 공간 패턴이다. $a,b$는 시간·주파수마다 크기와 위상을 맞추는 계수다. 점선은 관측값과 가장 가까운 추정값 사이의 잔차다.

- **(a)** 좌석 하나가 설명하는 에너지는 $|h_k^H x|^2$이다. 같은 녹음으로 9개 좌석을 각각 채점해 상위 두 좌석을 고른다.
- **(b)** 두 좌석이 함께 설명하는 에너지는 $|h_i^H x|^2 + |q_{j\mid i}^H x|^2$이다. $q_{j\mid i}$는 $h_j$에서 $h_i$ 방향 성분을 빼고 길이를 1로 맞춘 방향이다(Gram–Schmidt). 두 번째 항은 첫 좌석으로 맞추고 남은 신호에서 추가로 설명한 에너지다. 36개 쌍을 모두 채점해 가장 높은 한 쌍을 고른다.

아래 막대는 ICSI Bmr031을 재생한 UMA-16 녹음의 864.270–864.492초 실측값이다. 20개 프레임과 300–3,200 Hz 대역에 걸쳐 에너지를 합산한 뒤 같은 구간의 관측 에너지로 나눴다. 그림에는 두 방식의 선택이 달라진 이유를 보여주는 후보만 표시했다. 오른쪽 막대는 각 쌍의 점수에서 2번 단독 점수(84.35%)를 뺀 차이다. [전체 45개 후보 점수](excerpt_scores.csv)

재생성은 저장소 루트에서 `own/baseline/.artifacts/env/lseend/bin/python own/observation/obs1/draw_fitting_geometry.py`를 실행한다.

[숫자로 보는 좌석 추정 · 영문 그림 6장 PDF](seat-fitting-walkthrough/all-six.pdf)에서는 (a)–(e)가 설명용 3마이크 예시이며, (f)는 위 UMA-16 구간의 실측 결과다. (c)와 (d)의 회색 막대는 같은 관측값 (2, 2, 1)이고, 색 막대는 각 후보 패턴에 최소제곱 계수를 적용한 결과다. 각 장의 PDF와 1200 dpi PNG는 [개별 그림 폴더](seat-fitting-walkthrough/)에 있다. 재생성은 `own/baseline/.artifacts/env/lseend/bin/python own/observation/obs1/draw_seat_fitting_example.py`로 실행한다. 영문판은 Times New Roman을 사용한다. (f)의 파란 막대는 2번 단독으로 설명한 에너지에 각 좌석이 더한 양이다.
