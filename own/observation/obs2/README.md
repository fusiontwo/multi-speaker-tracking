# Observation 2 · Dynamic microphone channel selection

[한국어 결과 보고서](REPORT.md) · [실험 명세](SPEC.md) · [실측 결과](results/) · [논문 그림](figures/)

[마이크 조합 선택 개념도](figures/obs2-quality-based-microphone-selection.pdf)는 같은 화자 위치에서 중앙 2×2 채널을 고정한 예시(6·7·10·11번)와 화자에 가까운 네 채널을 고르는 예시(2·3·4·7번)를 비교한다. 채널 번호는 설명용 배열의 행 순서다.

## 실행

저장소 루트에서 `bash own/observation/obs2/run.sh`를 실행한다. baseline의 기존 Python 환경, ffmpeg, PDF 점검용 Poppler를 쓴다. 데이터셋이나 obs1 원본에 출력하지 않는다. 재현 스크립트는 현재 디렉터리의 결과 및 로그를 갱신한다. CPU 정보, 배열 좌표, 입력 WAV 해시, 패키지 버전과 분할 기준은 config.json에 기록했다.

`experiment.py`는 의도적으로 BLAS 스레드 수 1, worker 4개로 실행한다. 16채널 검증 후 K=4를 우선 처리한다. 16개 조합 단위로 완성된 NPZ를 원자적으로 저장하며 조합 ID가 일치하는 블록부터 재사용한다. 시작 보정 공분산과 분석 창 공분산 캐시는 cache 아래에 있다. 최초 일부 표본을 처리한 뒤 최종 실험에서 모든 K를 전수 평가했다. 원 실행의 run.log와 expansion.log에 단계별 경과가 있다. 최종 결과에는 전수 조합만 집계했다. 다른 원본, 보정 또는 알고리즘으로 실험할 때는 새 출력 디렉터리와 새 캐시를 사용한다.

`repeat.py`는 동일한 B1 스트림을 별도 파일로 디코딩한 뒤 B1 시간에 대응하는 창을 계산한다. repeat/alignment.csv의 두 좌석별 시간차와 유효성 플래그로 정렬을 확인할 수 있다. A1 주 실험에 B1 학습 자료를 섞지 않는다. B1 비교에는 A1 결정 전달과 B1 혼합 음성으로 재선택한 결과를 모두 제공한다.

## 표와 체크포인트

- `results/subsets-K.csv`는 조합당 한 행이다. channels는 1부터 시작하고 mask의 최하위 비트는 마이크 1이다. accuracy와 recall은 CSV에서 0–1, 그림에서 %로 표시한다. K=2 공동 추정은 식별 불가로 성능 열을 생략한다. K별 무작위 성능은 전수 분포 평균이며 분산은 해당 열의 모집단 분산(ddof=0)이다.
- `predictions-K-{individual,joint}.csv.gz`는 조합 × A1 평가 시각의 원 예측이다. 열 이름은 16 kHz capture tick, 셀은 pair_lookup.csv의 0부터 시작하는 무순서 좌석 쌍 인덱스다. K=2의 joint 체크포인트 값 255는 미정의다. repeat/joint-*.npz는 B1의 원 예측이다. cache/k*-*.npz는 원 예측에 더해 각 창 최고 공동 점수와 1·2위 차이, 조합별·좌석쌍별 기하 진단을 보관한다.
- `metrics-K.csv`에는 개별·공동, 전체·개발·후반, 인접 여부, 5개 레벨 구간, 인접×레벨 교차별 전략 결과가 있다. 그룹별 n은 창 수다. weak/strong은 해당 좌석이 예측한 두 자리 중에 포함된 비율, either는 하나 이상 포함된 비율이다. gain_all/loss_all은 같은 방법의 전체 16채널 대비 성공으로/실패로 바뀐 비율(분모는 해당 그룹 전체)이다. recover_given_failure/lose_given_success는 각각 전체 16채널 실패/성공만 분모로 삼는다. 해당 분모가 0이면 조건부 비율은 비워 둔다.
- `oracle`의 exact-pair 값은 한 조합이라도 성공하는 창의 비율이다. 기타 oracle recall은 대표 조합에 따른다. 일반적으로 첫 성공 조합을, K=4 공동에서는 성공한 조합 중 마진 최대를 선택한다. 모두 실패하면 정렬된 첫 조합을 대표로 삼는다. 무작위 정책은 모든 조합을 동일 가중한 정확한 기댓값이다.
- `median_joint_margin`은 창마다 계산한 정규화 최고–차점 점수차의 중앙값이다. tie 기준은 1e-9. 유사도는 보정 벡터 내적 절댓값 제곱, 조건수는 단위 보정벡터 두 열을 갖는 행렬의 특잇값 비다. 주파수·좌석 쌍을 모두 포함한 조합 요약 및 4채널 좌석 쌍별 요약을 별도 보관한다. stft_rank.csv는 관측 STFT 자체의 조건수·rank로 구분한다.
- `windows.csv`, `hold.csv`, `policy_hold.csv`, `envelope_hold_cost.csv`는 평가 창, 선택 유지 및 전환 기록이다. `envelope_model.npz`의 후보 ID는 catalog-4.npz 행, mean/scale은 전처리, coefficients/intercept는 후보별 선형 회귀 파라미터다. `heldout_strata.csv`는 Fig. 4–5에 사용한 시간 분리 평가 표, `envelope_windows.csv`는 Fig. 6에서 사용한 시간별 채널 결정이다.
- `timing_windows.csv`, `envelope_timing.csv`는 같은 후반 평가 창에서 세 개마다 하나씩 추출한 174개의 CPU 시간이다. 원본 mmap에서의 창 읽기, RMS/파일럿 선택, 선택 채널 FFT와 투영을 포함한다. 보정 행렬, 후보 및 모델은 준비된 상태다. 방법별 실제 채널 접근량이 다르며 전력, 오디오 수집 대기, 전체 구간에서의 VAD, 장치 전원 전환 비용은 측정하지 않았다. B1에서는 물리적 재현성을, A1 시간 분리에서는 알려진 대화·방의 시간 변화에 대한 성능을 평가한다.
