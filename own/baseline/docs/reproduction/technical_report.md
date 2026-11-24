# 16종 음성 베이스라인 독립 재현 감사

이 보고서는 11월 24일 실행 당시의 판단을 보존한다. 우리 모델의 기준선 선정에는 [현재 16종 재현 행렬](audit_matrix.md)과 [검증 등급](../../results/reproduction/grades.json)을 사용한다.

2026년 11월 24일, Linux x86-64, RTX 5080 16 GB. 비교 단위는 특정 모델 버전·학습 가중치·입력·정답·채점의 조합이다. 집계는 [16종 재현 행렬](matrix.md), [판정 규약](protocol.json), [원인별 분석](failure_analysis.md), [체크아웃 실행법](runbook.md)을 따른다.

Track A의 원음 기준 대표 경로에서 Community-1, 단채널 DiariZen, DiCoW turbo 세 모델이 공개 표의 정밀도를 충족했다. 7종은 공식 추론, DOVER-Lap과 PhaseCoder는 부분 파이프라인, 3종은 로컬 검증, Beyond DER은 성능 미검증 재구현으로 판정했다. DOVER-Lap의 공식 입력 RTTM 결합 자체는 원 논문 수치와 해시까지 재현했다. [11월 24일 판정과 근거 파일 해시](../../results/reproduction/grades_20261124.json)

## 어느 경로를 신뢰할 수 있는가

AMI 단채널에서 공식 Community-1의 19.9095%는 같은 오디오 샘플, 모델, 16개 녹음, zero collar와 overlap 포함 규칙에서 다시 나왔다. 같은 출력의 pyannote.metrics 연속시간 DER은 19.908608%, JER은 27.061433%였고 공통 scorer의 DER과 소수점 이하 10자리 이상 일치했다. dscore와의 DER 차이는 0.000892%p로 둘 다 카드 정밀도에서 19.9%다. DiariZen v1 10.3994%와 v2 13.9199%는 각각 다른 평가 주석을 사용한다. DiCoW v3.3 turbo의 AMI 5 s tcpWER는 89,875단어에 16,697오류다. Community-1, DiariZen 두 버전과 turbo는 등록한 AMI 16회의 화자 구간 또는 시간표시 ASR 출력이 각각 16/16 일치했다. [Community-1 dscore](../../results/reproduction/track_a/community1_score.json) · [pyannote.metrics](../../results/reproduction/track_a/community1_native_metrics.json) · [v1 저자 채점](../rebuild/ami_diarizen_v1_author.json) · [v2](../../results/reproduction/track_a/rescore_ami_diarizen.json) · [DiCoW](../../results/reproduction/track_a/rescore_dicow.json)

Nemotron은 160개 NOTSOFAR 단채널 장치 녹음 전체와 AMI 16개 전체를 네이티브 경로로 실행했다. 배치 크기 1과 2에서 두 회의의 RTTM이 달랐다. 같은 batch 2에서 실제 입력 순서만 뒤집으면 두 RTTM은 각각 바이트까지 같았다. 원 AMI 공개값과 0.0169%p 차이를 보인 한 원인 후보는 배치 계산이며, 해당 연산자와 저자 배치 구성을 확인해야 인과를 정할 수 있다. DOVER-Lap은 논문 시점의 커밋을 복원했다. 동일한 공식 입력 RTTM 세 개로 두 번 결합하여 당시 저자 출력 그대로 DER 20.5030%를 얻었다. 2023년 버전에서 동일 입력과 정답으로 19.8647%가 나온 차이는 결합 코드의 변경까지 좁혔다. 원음부터 세 입력계를 복원하는 과제는 별도다. LS-EEND는 공식 예제의 출력 해시가 일치했다. LS-EEND의 별도 AMI 정답을 바꾸면 같은 출력에서 DER이 3.94%p 움직였다. [NeMo 순서와 배치](../../results/reproduction/track_a/nemo_order.json) · [DOVER 논문 시점 증거](../../results/reproduction/track_a/dover_paper.json) · [예제 해시](../../results/reproduction/track_a/example_hashes.json) · [장기 화자 ID](../../results/reproduction/track_a/ls_long_ids.json)

SPATEX의 기준 마이크 SI-SNRi와 모든 마이크의 평균 SI-SNRi는 서로 다른 열이다. 500개씩 재생성한 fixed/matched/unmatched의 기준 마이크 값은 13.205/14.404/13.460 dB다. 저자 원 WAV와 동일성은 확인되지 않았다. 물리 배열을 달리한 공식 demo 세 개에서 추정 지배 방향을 넣으면 두 장면은 다른 방향을 선택했다. 타깃을 특정할 단서가 필요한 연구 설계다. [시뮬레이터 결과](../../results/rebuild/spatex/metrics) · [방향 통제](../../results/reproduction/track_a/spatex_estimated.json) · [원 표](https://arxiv.org/html/2611.03119v1)

Beyond DER에서 녹음별 generator를 적용해 EDA의 순서 의존성을 제거했다. 로컬 TA의 화자 수 붕괴는 여전히 관찰된다. 원 방법은 최대 8화자로 사전학습했으며, 10인 회의는 학습 범위를 벗어난다. 이 장비의 4/40-update 실행 차이를 6.4억 예제 방문에 선형 적용하면 약 8,840 GPU시간이다. 데이터 합성, 분산 통신, 원 데이터 분포에 따른 차이는 이 외삽에 포함되지 않는다. 16 kHz mono PCM16 혼합만 9.216 TB이고, 감사 시점 여유 디스크는 약 109 GiB였다. [실측과 산식](../../results/reproduction/track_a/beyond_compute.json) · [원인 분석](failure_analysis.md)

LibriCSS의 7채널 원음 60개 전체에서 GSS와 공개 ESPnet으로 4,414구간을 인식했다. 4채널에서 추정한 화자 시간 마스크로 초기화한 조건의 cpWER은 9,724/107,383 = 9.0554%였다. 60회의 편집거리와 화자 할당을 독립 계산해 MeetEval과 대조했다. 논문의 6.53%와 비교할 때 GSS 초기화의 동일성 및 두 저에너지 구간의 휴지 분할 차이가 남는다. [전체 결과](../../results/reproduction/track_a/gss_corpus_score.json) · [원 Table 1](https://arxiv.org/html/2506.16228v1)

Dixtral_QA에서는 NSF-QA 정답 화자 활동을 사용한 758개 요약에 대해 공식 참조 3,790개를 채점했다. ROUGE-L은 plain 38.38, Porter 40.74로 공개값 41.4와 달랐다. ASR 전용 체크포인트에 AMI의 추정 활동을 준 별도 16회의 cpWER은 17,596/89,875 = 19.5783%였다. [요약](../../results/reproduction/track_a/dixtral_summaries_score.json) · [전사](../../results/reproduction/track_a/dixtral_asr_score.json) · [원 논문](https://arxiv.org/html/2606.18134v1)

## 다중화자 복구 연구에 적용할 수 있는 범위

실제 8–10명이 함께 참여한 장시간 자연 대화의 UMA-16 WAV와 시간 정렬된 화자별 전사는 취득 전이다. 연구자가 보유한 다른 녹음도 없음을 확인했다. 따라서 **Track B 본시험은 16종 모두 BLOCKED**이며 본시험 DER·cpWER·누락 발화·RTF 결과는 비어 있다. 자연 대화가 확보되면 등록 시 16개 원 채널, 참가자 명단, 녹음 시간 범위, 원본과 참조 해시를 검사한다. 통합 runner는 모델별 실제 채널·가중치·추정 마스크·oracle 조건과 출력 종류를 기록한다. [16종 실행](../../scripts/uma16_benchmark.py) · [등록·평가 진입점](../../evaluation/rebuild/uma16.py)

별도 예비실험은 Earnings-21 화자 10명의 음성을 물리적으로 재생하고 UMA-16으로 녹음한 1,249.625초 파일 한 개다. 19개 발화, 145개 RTTM 활동구간, 시간 정렬이 불확실한 발화 4개가 있다. 화자 순열 cpWER는 MOSS 654/3,653, DiCoW turbo 1,228/3,653, ASR 전용 Dixtral 1,060/3,653이었다. 화자 활동에 대해서는 Community-1이 8개 ID, DiariZen v1이 7개, NeMo가 6개를 냈다. 비적응 MCA 4-stream에는 첫 물리 7채널을 주었다. 원음에서 추정한 10개 ID를 연결한 DER은 11.981%, 실행 초기화를 포함한 시간은 119.22초였다. 이 한 녹음으로 실제 참여 화자 수 회수율이나 자연 대화 배치 성능을 추정할 수 없다. [예비실험별 점수와 계산비용](../../results/reproduction/track_b/summary.json)

연구용으로는 **Community-1/DiariZen**에서 겹침을 보존한 활동 마스크를 산출하고, 추정 마스크의 오류를 포함한 **DiCoW turbo**에서 화자별 전사를 측정할 수 있다. **MOSS**는 별도 end-to-end 전사 조건을 제공한다. 스트리밍 실험은 Nemotron에서 buffer와 batch를 고정할 수 있다. 선택한 7채널에서의 SpatialNet 출력과 목표 방향을 제공하는 SPATEX/PATSE는 각각 별도 분리 실험이다. DAS·SI-SDR에 필요한 clean reference, QA 정답·지정 대상, DOA·마이크 순서 등은 태스크별로 기록해야 한다. [UMA 예비 결과](../../results/reproduction/track_b/summary.json) · [16종 학습·입력 계약](model_contracts.md)

## 제3자 재현성

배포용 코드의 독립 checkout에서 기본 회귀시험 224개가 통과했고 별도 JAX 환경에서 건너뛴 PhaseCoder 시험 1개도 통과했다. 같은 checkout에서 모든 모델을 포함한 실행 설정과 채점기를 불러올 수 있다. 로컬 네 체크포인트는 배포 압축 스트림에서 각각 SHA-256을 다시 계산했다. [테스트 로그와 실행 커밋](../../results/reproduction/clean_revision_tests.json) · [모델별 가중치 압축 검산](../../results/reproduction/local_weights_archive.json)

외부 코드 커밋, 탑재 가중치의 해시, 사용자 제공 데이터 경로와 독립 세션 명단을 고정했다. Community-1과 DiariZen v2는 서로 다른 새 가상환경에서 각각 전 세션을 추론했다. DiCoW는 전체 16회의 독립 반복 외에 새 DiariZen/DiCoW 환경에서 한 원 WAV를 추정 마스크 생성부터 전사까지 연결해 확인했다. 전체 16회의 DiCoW 디코더 입력에서 이전 v1 추정과 새 추정의 1 ms 직렬화 구간이 일치했다. 그 밖의 모델은 개별 실행 환경과 미검증 범위를 기록했다. 실제 자격이 필요한 공개 모델, 사용자 제공 음성, 별도 구매 음성은 각 배포처 조건을 따라 확보한다. 현재 머신에서 원 가중치·설정 명세 117개와 보조 자산 4개, 총 121개 SHA-256이 일치했다. 4개의 과거 부재와 3개의 변경은 예전 commit의 144개 해시를 직접 복구·대조했다. 로컬 가중치는 별도 파일로 제공한다. [환경](environments) · [121개 자산 검증](../../results/reproduction/assets_all_verified.json) · [과거 이력](../../results/reproduction/history.json) · [실행 절차](runbook.md)

과거 차이 7개 중 4개는 이전 PDF 생성기와 PDF/receipt의 보관 정리, 3개는 16종 목록 교체, 과거 문서에 재실행 커밋·새 진입점 명시, 6개 기존 모델을 따로 조회하도록 변경한 감사 인덱스다. 과거 보고서에서는 당시 커밋을, 현재 결과에서는 새 16종 코드를 사용한다. [정리 명세](../rebuild/cleanup.json) · [해시별 복구 커밋](../../results/reproduction/history.json)
