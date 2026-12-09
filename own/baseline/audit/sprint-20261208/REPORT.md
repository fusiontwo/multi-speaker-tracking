# 12월 8일 재현 스프린트

16:58 KST 원장 대비 공개 inference 8/8, Strict 35/126, Practical 69/126, 전체 split 실측 88/126, 필수 구성요소 6/8이다. 논문 평가 조건에 추가 승인된 결과는 없다. 인수한 브랜치에는 기준 커밋 이후의 디스크 복구와 Gemma Adam 2,955까지의 실제 진척이 들어 있었다. 아래 수치는 로컬 가중치에서 읽은 시점별 측정값이다. [조건별 원장](../../PRACTICAL_REPRODUCTION_LEDGER.csv) · [Strict 원장](../../FINAL_REPRODUCTION_LEDGER.csv)

| 모델 | 이전 Practical | 신규 | 현재 Practical | 이번에 확인하거나 수정한 항목 | 남은 문제 | 종결 |
|---|---:|---:|---:|---|---|---|
| Community-1 | 7 | 0 | 7/12 | RAMC 보류 ID와 참조 확인 | RAMC와 제한 자료 4건 | 부분 |
| DiariZen | 12 | 0 | 12/16 | RAMC 두 등록 조건 구분 | RAMC와 DIHARD3 | 부분 |
| DiCoW v3.3 | 20 | 0 | 20/20 | 동결 | 없음 | 가능 |
| Dixtral_QA | 4 | 0 | 4/10 | Plaza 녹음 음량 개입으로 반복 종료·3,711오류 감소 확인 | NOTSOFAR cpWER, QA·요약 4건, Mixer 6 | 부분 |
| Nemotron-3 | 16 | 0 | 16/32 | 카드에 기재된 헤드셋 혼합과 현지 80개 중복 파형쌍 대조 | 입력 계약 8건, 제한 자료 8건 | 부분 |
| LS-EEND | 2 | 0 | 2/17 | Oracle SAD 잔여 오차를 회의별로 분리 | Oracle SAD 2건, 제한·합성 자료 13건 | 부분 |
| SPATEX | 8 | 0 | 8/12 | fixed-4의 단일 GPU gradient 누적·표본 순서·난수·BatchNorm 재개 수정 | 독립 G3 7/16, fixed-4 저자 가중치 | 부분 |
| PhaseCoder | 0 | 0 | 0/7 | Small 평가용 중심 마이크·개발 정답 수정, Gemma 로컬 11,000 완료·등록 G3 8/8 | Small G4, 6M 분모, Gemma 거리 일반화·공식 평가 | 불가 |

## 디스크와 학습

작업 파일시스템은 `/dev/nvme0n1p2`의 ext4이고 프로젝트·환경·모델 캐시·학습 데이터·체크포인트·/tmp가 같은 파일시스템에 있다. 인수 시 가용 50.92 GB였다. 같은 NVMe 장치의 별도 NTFS 볼륨 `/dev/nvme0n1p4`의 가용량은 284.49 GB였다. 승인된 26,131,138,618바이트 보관 파일을 이전한 커밋에서 옛 경로를 보존했다. 이번에 옛 경로로 전량을 읽어 SHA-256 `b6742c4aa631248ec05f3968f9207c3daf738d5c7fba42edcc4019191872f9fb`를 다시 확인했다. 43.50 GB guard와 약 0.284 GB 체크포인트 임시 쓰기 요건을 충족했다. [이전 기록](snapshot-move.json)

실제 로컬 크기는 학습·평가 산출물 80 GiB, 환경 65 GiB, 데이터 44 GiB, staging 21 GiB 정도였다. 모델·데이터·유일한 optimizer·평가 증거를 보존했다. 공용 디스크 여유가 49.59 GB로 줄었을 때 작업 종료 후 보관 중이던 Nemotron CUDA allocator 진단 텐서 5개(6,420,691,876바이트)를 같은 NTFS의 사용자 전용 폴더로 옮겼다. 원래 경로의 링크 5개로 각각 기존 SHA-256 전체를 검산하고 PyTorch에서 3개 텐서·192,566,306개 원소를 열었다. 이전 직후 ext4는 56.01 GB, NTFS 볼륨은 278.07 GB였다. [다섯 파일의 기존·새 경로와 SHA](nemo-captures-move.json) · [이전 코드](move_nemo_captures.py) 보관 파일의 전량 검증 시 파일 캐시 점유를 줄이도록 읽기를 블록 단위로 변경했다. 원래 경로·이동한 복사본·해시를 확인하는 코드는 같은 스크립트에 있다. [검증 코드](move_snapshot.py)

12월 9일 새벽 같은 디스크에서 다른 작업의 쓰기가 계속되어, 종료된 Nemotron 비교 실행의 posterior 52개와 연산 추적 2개를 NTFS로 추가 이동했다. 파일 길이 합계는 9,717,016,882바이트, ext4 할당량은 8,611,774,464바이트였다. 이동 전후 SHA-256 54개가 모두 일치했고 원래 경로에서 PyTorch 텐서 5,268개를 읽었다. 예측 파일 52개에서는 녹음 ID 수도 기존 채점 기록과 일치했다. 이전 중 다른 쓰기를 포함해 ext4 여유는 51.35 GB에서 59.93 GB로 증가했다. [파일별 해시와 기존 채점 근거](nemo-comparison-inventory.json) · [원래 경로 읽기와 디스크 실측](nemo-comparisons-move.json)

같은 작업 디스크에 남아 있던 11월 25일 Git 복구 번들 9,198,905,127바이트를 같은 스냅샷의 비공개 보관 디렉터리로 옮겼다. 당시 보관한 SHA-256과 일치했고 이전 경로에서 Git이 19개 참조 및 원래 HEAD를 읽고 복구 번들을 검증했다. 이전 직후 ext4 여유는 55.53 GB에서 64.71 GB로 증가했다. [스냅샷 번들 검증](history-snapshot-move.json)

12월 9일 06:54 KST에는 같은 날 따로 만든 백업 번들 9,198,897,561바이트를 옮겼다. 백업의 원래 HEAD와 참조 19개, 전체 SHA-256을 원래 경로에서 읽고 `git bundle verify`를 통과했다. ext4는 52.14 GB에서 61.32 GB로 늘었고, NTFS에는 244.38 GB가 남았다. [백업 번들 검증](history-backup-move.json) · [두 번들의 재실행 코드](move_history_bundle.py)

| 디스크 분류 | 확인한 대상과 크기 | 처리 |
|---|---|---|
| 보존하는 원본·실행 상태 | 데이터 44 GiB, 모델 디렉터리 11 GiB, 산출물 안의 Gemma·Granite 모델 21 GiB, 활성 Adam 약 284 MB | 원음·배포 가중치·활성 체크포인트를 원래 경로에서 사용 |
| 삭제 없이 이동한 보관본 | 11월 스냅샷 26.13 GB와 별도 Git 복구 번들 두 개(각 9.20 GB), 닫힌 NeMo 진단 5개와 비교 파일 54개 | 별도 NTFS 볼륨에서 SHA-256과 기존 경로의 실제 로딩 검증 |
| 재생성할 수 있는 산출물 | LS-EEND의 A·B 및 3개 dither 변환에서 만든 8 kHz WAV 170개, 단일 하드링크 할당량 5.394 GB | 당시 변환 manifest의 파일·PCM 해시와 함께 보존 |
| 중복·승인 범위 | 11월 데이터 백업의 AISHELL-4, RAMC 등 주요 파일은 이미 하드링크를 공유한다. 과거 bytecode 정리 96.53 MB는 이번 작업 이전 값이다 | 추가 삭제에 의존하지 않고 가용 공간을 확보. 시스템 설정과 다른 작업의 원음은 보존 |

공유 ext4 여유가 56.35 GB로 줄어든 뒤 완료된 Nemotron CUDA 12·13 평가의 예측 파일 39개를 같은 전용 NTFS로 추가 이전했다. 파일 합계는 5,581,621,360바이트, ext4 할당량은 4,641,992,704바이트다. 이전 후 원래 경로에서 SHA-256 39개, PyTorch 텐서 1,236개, 고유 녹음과 채점 파일의 녹음 수를 대조했다. 직후 ext4 여유는 61.27 GB, NTFS 여유는 253.58 GB였다. [사전 해시](nemo-native-inventory.json) · [원래 경로를 통한 검증](nemo-native-move.json)

12월 9일 17:28 KST에 Gemma가 Adam 11,000을 저장했다. SHA-256은 `bd2b89fac468b9a911189dcebfa6fe23751a1139cf6a9ef5cec0a57f869cbc87`이다. 저장본과 원래 sampler에서 88,000번의 제시를 대조했다. 아래 고유 수는 장면 ID와 질문 번호의 조합이다. [최종 Adam·표본 순서·체크포인트 경로](gemma-terminal/optimizer.json)

| 실제 학습 표본 | T1 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|
| 누적 제시 | 25,222 | 20,964 | 14,364 | 27,450 |
| 고유 장면·질문 | 2,799 | 2,500 | 2,710 | 5,000 |

| 학습 경로 | 시작 → 확인 체크포인트 | 신규 update | 실측 학습 시간 | 독립 개발 성능 |
|---|---|---:|---:|---|
| Gemma 로컬 SFT | 16:58 기준 2,000 → 11,000 | 9,000 | 17.906 GPU-h, 저장·평가·대기 제외 | 개발 과제별 4개 회전 쌍에서 원래 mono·잔향 mono 각각 T1 4/4, T2 4/4, T3 4/4, T4 3/4 |
| 위와 동일한 연속 경로의 인수 후 구간 | 2,955 → 11,000 | 8,045 | 15.160 GPU-h | 같은 4개 회전 쌍의 T4 전사는 원래 mono 59/183, 잔향 mono 38/183 단어 오류 |
| SPATEX 연구용 전이 | 공개 epoch 85 → 별도 Adam 8 | 8 | CPU 0.407 h, GPU 0 h | 독립 16장면에서 quiet 30/32 → 30/32, 원 혼합의 방향 두 개 모두 정답 15/16 → 15/16 |
| SPATEX 단일 목표 FP32 누적 대조 | 기존 fixed-4 Adam 750 → 각 경로 Adam 758 | 각 8, 같은 64개 표본 | loss를 먼저 나눈 경로 CPU 0.996 h, 역전파 뒤 평균한 경로 CPU 0.986 h, GPU 0 h | 두 경로 모두 작은 화자 0/32, 자연 혼합에서 두 방향 동시 적중 0/16. [저장 가중치와 장면별 점수](spatex-rank-continuation.json) |
| PhaseCoder Small 연구용 전이 | 공개 6M의 첫·마지막 블록과 각 2개 헤드 → Small 전이 가중치 256 | 256 | CPU 전체 경과 27.68초, GPU 0 h | 4채널·7채널에서 초기 전이 가중치 8/125·9/120 → 학습 후 5/125·4/120. 동일 음성에서 공개 6M은 83/125·83/120. [가중치 해시와 개발 결과](phase-transfer.json) |
| PhaseCoder Small | 정상 98,656 고정 | 0 | 0 GPU-h | 새 seed에서 가상 배열 적용 후 4채널 5/123, 7채널 2/121 |
| PhaseCoder Small 고정 250 ms 음성 | 정상 Adam 98,656 → 독립 99,168 두 개 | 각 512, 독립 분기 | 전체 CPU 실행 139.1초, GPU 0 h | 미사용 방·화자 4·7채널의 네 패널에서 방향 출력과 ±10° 적중을 함께 만족한 수는 고정 좌표 75/979, 좌표 재추출 42/979, 시작점 54/979, 공개 6M 617/979. [발화별 예측](phase-fixed-clips-predictions.npz) |

최종 체크포인트에서 독립 등록 G3는 2,000의 3/8에서 8/8로 올랐다. T1~T4에서 각각 2/2다. 8개 장면의 방 크기 8조합·배정 발화 14개·화자 11명·실제 발화 전사 13개를 학습·개발 자료와 대조해 겹침이 없었다. 등록 점수는 각 입력의 답변이 대응하는 정답을 더 잘 따랐는지를 측정한다. T4의 빈 위치 질문 1건에서는 모델이 문자 그대로의 `none`을 생성하지 못했다. [기존 G3 판정](../final-20261206/gemma/original-g3-11000/g3-verdict.json) · [독립 확인 코드](gemma_heldout.py)

전체 개발 128문항에서 원래 입력과 공간 projector를 제거한 입력 모두 종료 토큰까지 생성했다. 실제 두 화자가 있는 T1 30장면에서 정상 입력의 방위·극각·거리는 42/60·36/60·10/60, 공간 제거는 1/60·7/60·8/60이다. 두 화자 여섯 필드 전체 일치는 양쪽 0/30이다. 180° 회전 시 실제 61개 위치 전부에서 두 응답 방위가 각각 자기 참조를 더 잘 따랐고 46/61개는 정확히 180° 변했다. 개발 T2 이진 응답은 정상 28/32, 제거 25/32다. T3의 시간순 두 발화 전사는 46/1,208 대 96/1,208 단어 오류였다. T4의 지정 화자 전사 완전 일치는 13/26 대 7/26, 해당 화자 없음에 문자 그대로 `none`인 응답은 5/6 대 1/6이었다. 별도 조건으로 실제 발화·모노를 고정하고 두 음원 위치를 교환하면 과제별 양방향 적중은 T1 3/4, T2 0/3, T3 3/4, T4 3/4였다. T2는 두 위치에 모두 no를 생성했다. [개발 전수 채점](gemma-terminal/full-development.json) · [회전 전수](../final-20261206/gemma/t1-controls-11000/bearings-summary.json) · [물리적 위치 교환](gemma-terminal/source-exchange.json)

Gemma GPU 시간은 각 update에서 입력 준비·순전파·역전파·Adam을 수행한 경과시간의 합이다. 체크포인트 쓰기, 평가와 자원 대기는 제외했다. Adam 5,000에서 40,000개 표본을 실제 순서와 대조했다. T1 21,143개, T2 8,572개, T3 10,285개, T4 0개다. 인수 이후 각각 2,972·8,572·4,816·0개다. 5,001의 Adam 기록에는 예정된 다음 8개 중 T2 2개와 T4 6개가 들어 있다. 체크포인트 SHA-256은 `c41c7872d816a82bd834bd3447a006f15a0500851c09903fa415775890c619fc`이다. [optimizer·scheduler·난수·다음 표본](gemma-5000/optimizer.json) · [실제 update 원장](../final-20261206/gemma/commits.jsonl)

Adam 6,000의 보관 체크포인트에서 누적 48,000개 표본의 ID와 학습률을 복원했다. T1은 22,091개, T2는 10,315개, T3는 11,212개, T4는 4,382개였다. T2의 정답은 yes 5,164개와 no 5,151개였다. T4는 서로 다른 장면·질문 조합 2,202개에서 첫 발화 전사 1,797회, 둘째 발화 전사 1,646회, `none` 939회였다. T4의 실제 프롬프트에 표시된 거리와 방위, 또는 해당 영역과 비교 관계를 마이크 중심과 음원의 좌표에서 다시 계산해 목표 화자와 전사 정답을 검산했다. 두 화자가 모두 들리고 전사를 요청한 학습 질문 3,913개의 음원 위치를 바꾸자 3,913개 모두 반대 화자를 가리켰다. 이 수치는 학습 정답의 정합성을 측정한 것이다. [체크포인트 SHA·과제별 실제 학습량](gemma-6000-answers.json) · [위치와 전사 독립 검산](gemma_progress.py)

Adam 6,500의 52,000개 표본은 T1 22,490개, T2 11,224개, T3 11,657개, T4 6,629개였다. T4의 정답은 첫 화자 전사 2,708회, 둘째 화자 전사 2,519회, 해당 화자 없음 1,402회였다. 저장본 SHA-256은 `d15a98036129946eda3cdea2dd5be15358d5b3e885ab32ca48efa3cd2cfed8e9`다. 6,501 뒤 새 worker가 다른 실제 입력에서 기존 방식과 음향 출력·마스크·CPU/CUDA 난수의 일치를 확인했다. 같은 입력의 처리 시간은 0.315초에서 0.099초가 됐고 이 worker의 다음 Adam도 저장됐다. [두 번째 프로세스의 비교](../final-20261206/gemma/audio-host/comparison-1.json) [optimizer와 실제 표본 검산](gemma-6500-answers.json)

Adam 7,000의 저장본 SHA-256은 `7b374219bcca8b09a33e888cbb629029fe61f2f3f16f0fa49452e3c5761322eb`이다. 실제 T1·T2·T3·T4 제시는 22,922·12,111·12,092·8,875회로 총 56,000개였다. 6,912의 고정 개발 4장면에서 원본·회전 8개 응답의 방위 9/16, 극각 5/16, 거리 3/16이 맞았다. 회전 시 방위 8/8이 바뀌었고 여섯 필드 전체 일치는 0/8이었다. [7,000 저장본의 표본·Adam 검산](gemma-7000-answers.json) · [6,912 자유 생성 원본](../final-20261206/gemma/matched-dev/dev-06912.json)

Adam 8,000에서 실제로 학습한 64,000개 표본은 T1 23,810개, T2 13,905개, T3 12,952개, T4 13,333개였다. 독립 개발 T4에서 질문이 가리킨 발화를 정확하게 전사한 응답은 13/26개였다(첫 화자 5/8, 둘째 화자 8/18). 공간 projector를 제거하면 7/26개였다(3/8, 4/18). 목표 화자가 없는 별도 6문항의 `none` 응답은 각각 4개와 3개였다. 32문항 전체의 단어 오류는 정상 286/520, 공간 제거 501/520이었다. 동일한 모노 발화·질문을 유지하고 두 화자의 공간 위치만 교환했을 때 T4는 4/4쌍에서 출력이 달라지고 각 조건의 목표 전사를 선호했다. 같은 교환에서 T2의 세 거리 질문은 두 조건에 모두 no를 출력해 0/3쌍이었다. [실제 Adam과 전체 표본](gemma-8000/optimizer.json) · [32문항 응답과 전사 검산](gemma-8000/full-development.json) · [위치 교환](gemma-8000/source-exchange.json)

Adam 9,000 저장본에서 72,000개 제시를 검산했다. T1·T2·T3·T4는 24,257·16,226·13,434·18,083개였다. 8,001–9,000의 실제 1,000 update는 1.594 GPU-h가 걸렸다. Adam 8,960의 고정된 T1 개발 4장면에서 원래·회전 8개 응답의 방위는 11/16, 극각 9/16, 거리 0/16이었다. 회전 시 방위 필드 8/8이 바뀌었다. [9,000 체크포인트·다음 표본·과제별 학습량](gemma-9000-answers.json) · [자유 생성 원본](../final-20261206/gemma/matched-dev/dev-08960.json)

Adam 10,000 저장본의 실제 T1·T2·T3·T4 제시 횟수는 24,752·18,601·13,888·22,759회다. 9,001–10,000의 1,000 update는 1.578 GPU-h가 걸렸다. Adam 9,984에서 같은 4개 개발 장면의 원래·회전 자유 생성 8건은 방위 13/16, 극각 11/16, 거리 4/16, 두 화자 여섯 필드 동시 일치 0/8이었다. 회전 시 방위 필드 8/8이 변했다. [저장된 가중치·Adam·표본](gemma-10000-answers.json) · [자유 생성 원본](../final-20261206/gemma/matched-dev/dev-09984.json)

T2에서 실제로 학습한 13,905개 정답은 질문에 인쇄된 기준값과 마이크 중심·화자 위치에서 독립적으로 계산한 결과와 일치했다. 두 화자 거리 비교 2,758회 가운데 거리 클래스가 다른 두 화자가 2,217회, 같은 클래스가 421회, 한 명 이상이 없는 경우가 120회였다. 원래 질문과 모노를 고정한 T2 위치 교환 세 쌍 중 두 쌍은 서로 다른 거리 클래스에 속했다.

같은 15개 개발 위치 교환에 공개 6M의 거리 head를 적용했다. 두 위치에서 모두 화자 거리 순서를 맞힌 쌍은 기존 화자별 음량 보정에서 2/15, 두 화자·양쪽 위치에 공통인 음량 보정에서도 2/15였다. T2 거리 질문은 두 처리 모두 0/3쌍이었다. 창별 출력을 시간순 화자 구간 안에서 집계했고, 무출력 또는 최빈값 동률은 실패로 집계했다. 거리 클래스 자체의 적중은 6/60에서 9/60으로 달라졌으나 양쪽 순서가 개선되지 않아 학습 입력을 유지했다. 재합성한 원래 음성·특징의 해시 또는 값이 기존 위치 교환 자료와 일치했다. 이전 CPU archive의 1,145개 창에서 화자별 히스토그램 30/30이 같았다. 다른 GPU archive에서 최빈 거리까지 일치한 화자는 23/30이었다. 이 결과의 적용 범위는 동일 CPU에서 렌더링·인코딩한 두 조건이다. [15쌍·화자별 거리 분포](gemma-t2-range.json) · [물리 정답과 별도 환경 검산](gemma_t2_range.py)

T1 개발 32장면 중 실제 두 화자가 발화하는 30장면에서, 2,000과 8,000의 방위는 38/60 → 40/60, 고도는 25/60 → 35/60, 거리는 7/60 → 10/60이었다. 두 화자의 여섯 필드를 모두 맞힌 장면은 두 시점 모두 0/30이었다. 전체 32장면에서 여섯 필드가 일치한 1건은 두 화자가 모두 없는 장면이었다. 8,000의 공간 제거 대조는 같은 30장면에서 방위 0/60, 고도 3/60, 거리 9/60이었다. 보관된 자유 생성 응답을 별도 설치의 두 번째 scorer에서 다시 읽어 화자 수와 정답을 대조했다. [2,000 저장 응답](gemma-development-t1-2000.json) · [8,000 저장 응답](gemma-8000/full-development.json)

실제 GPU worker가 교체될 때 Adam 5,122의 저장본과 다음 worker가 처음 쓴 5,123을 보존했다. 동일한 학습 이력, 다음 여덟 표본, 학습률, 434개 파라미터의 Adam 상태를 확인했다. 두 저장본의 1차 모멘트에서 복원한 gradient로 2차 모멘트를 독립 계산한 상대 L2 오차는 3.54×10⁻⁸, 모멘트를 초기화한 계산은 0.99547이었다. 이전 가중치와 저장된 모멘트로 재계산한 파라미터의 실제 update 대비 상대 L2 오차는 0.00004198, Adam을 새로 시작하면 3.73985였다. 모멘트가 없는 공유 KV 파라미터 60개는 동일했고, 첫 update에서 CUDA RNG 상태가 진행됐다. 이 비교에 추가 학습 프로세스를 사용한 횟수는 0이다. [worker 시작·첫 커밋](gemma-resume-inputs.json) · [저장본 SHA-256·독립 계산](gemma-resume-update.json)

독립 개발 T4 32문항에서 실제 위치와 질문으로 복원한 정답은 첫 화자 8개, 둘째 화자 18개, 해당 화자 없음 6개다. T4 학습 직전 Adam 5,000의 고정 개발 패널에서 원래 위치의 첫 화자를 요청한 두 응답은 67단어 중 39오류, 둘째 화자를 요청한 두 응답은 56단어 중 46오류였다. 전사를 정확히 생성한 횟수는 각각 1/2·0/2였다. 별도 설치의 채점기로 재검산했다. [질문과 원본 응답 해시](gemma-5000/t4-source-verification.json) · [독립 채점기](verify_gemma_transcripts.py)

Adam 6,248 이후 동결된 음성 인코더의 269개 파라미터 텐서와 108개 버퍼를 CPU에 한 벌 유지한다. 각 forward에서 같은 CUDA 연산을 실행한 뒤 GPU 사본을 해제한다. 기존 worker의 실제 입력에서 전체 음향 출력과 패딩 마스크의 SHA-256이 각각 일치했고 실행 뒤 CPU·CUDA RNG도 일치했다. 기존 방식과 새 방식의 같은 한 입력 처리 시간은 0.292초와 0.101초였다. 매 update의 GPU→CPU 가중치 복사 10.90 GB를 줄였다. 실제 Adam 6,121–6,248과 6,249–6,376에서 128회씩 비교한 평균 학습 시간은 7.252초와 6.480초였다. 과제 구성 34개에서 매 구간 84회 분량으로 가중치를 일치시킨 평균은 7.141초와 6.336초였다. 공유 장비에서 측정한 값이며 답변 길이는 표본마다 다르다. [원본과 비교한 입력·출력 해시](../final-20261206/gemma/audio-host/comparison-0.json) · [실제 update 시간 비교](gemma-audio-timing.json) · [학습 코드](../final-20261206/gemma_audio_host.py)

Adam 6,621을 복원한 worker에서 같은 음성과 패딩 마스크의 동결 인코더 출력을 최대 2 GiB의 호스트 메모리에 유지했다. 첫 실제 재사용은 서로 다른 두 발화가 포함된 `train-s02933`의 11번째·31번째 호출이었다. 원본 FLAC에서 계산한 444,080개 샘플(0이 아닌 값 439,097개)의 특징·마스크 SHA가 실제 GPU 입력과 일치했다. 그 입력을 다시 계산한 결과와 저장한 결과의 두 텐서가 비트 단위로 같고 CPU·CUDA 난수는 변하지 않았다. 같은 입력의 순전파는 0.11134초, 호스트에 보관한 출력을 되돌리는 복사는 0.000092초였다. 입력 해시 계산과 LM 학습 시간은 이 두 시간에서 제외했다. 해당 worker에서 실제 Adam 6,656과 체크포인트 저장을 확인했다. [실제 호출과 원음 검산](gemma-audio-reuse-check.json) · [메모리 처리](../final-20261206/gemma_audio_reuse.py)

음성 출력 재사용을 적용하기 직전 128 update의 순수 학습 평균은 6.522초였다. 적용 후 첫 128회는 6.334초, 7,000까지의 마지막 128회는 6.366초였다. 마지막 구간에서 네 과제의 개수가 같은 조합 39개를 공통 가중치로 맞추면 각 84회 상당의 평균은 6.439초와 6.282초다. 두 worker 각각 첫 1,024번의 음성 호출 중 재사용은 211회·219회였다. 09:13 KST에 SPATEX 2초 CPU 역전파 대조를 병행하던 중 메모리 압력 guard가 두 작업을 중지했다. 그 대조는 Gemma 뒤로 되돌렸고, 기존 서비스가 마지막 저장 Adam 6,759를 복원해 6,760부터 이어갔다. [실제 시간과 표본 구성](gemma-audio-reuse-timing.json) · [자원 기록](../completion-20261203/resources/bounded-events.jsonl)

같은 개발 4장면의 원래 입력과 회전을 합쳐 방위 정답은 Adam 5,000의 12/16에서 6,144의 9/16, 6,272의 7/16으로 낮아졌다. 세 시점 모두 회전하면 두 화자의 방위 응답 8/8이 바뀌었다. 6,272의 극각은 7/16, 거리는 6/16, 여섯 필드 전체 일치는 0/8이었다. [6,272의 자유 생성 원본](../final-20261206/gemma/matched-dev/dev-06272.json)

Adam 5,000의 독립 개발 T2는 정답이 yes인 16개 중 14개, no인 16개 중 15개를 맞혔다. 같은 질문에서 공간 projector 출력을 0으로 두면 각각 13개와 12개였다. 공간 입력이 바꾼 네 답변은 모두 올바른 단일 화자 방위 응답이었다. 거리 질문의 점수는 두 조건이 같았다. 좌표 회전의 두 응답을 함께 비교하는 별도 개발 패널에서 T2는 Adam 3,500의 원래 mono 0/4에서 5,000의 3/4로 올랐다. 잔향 mono에서는 4/4였다. T3의 정상 전사는 원래 mono 8/274, 잔향 mono 24/274 단어 오류였고, T4의 두 회전 답변은 양쪽 모두 0/4였다. [32개 질문과 독립 채점](gemma-5000/full-development.json) · [입력·과제별 회전 대조](gemma-5000/development.json)

Gemma Adam 4,000까지 실제 제시 수는 T1 19,995, T2 2,873, T3 9,132, T4 0이다. 인수 뒤 1,045회에 해당하는 표본은 각각 1,824·2,873·3,663·0개다. 총 32,000개의 표본 순서, 다음 8개 표본 ID, 490개 LoRA 텐서, projector 4개, Adam 상태 434개, 스케줄 학습률과 RNG 4종을 검산했다. 16:58 기준 2,000, 중간 3,500, 최신 검산 4,000을 별도 보관했다. [체크포인트 SHA-256과 표본 검산](gemma-progress.json)

학습·개발의 발화 경로는 각각 7,261개·223개, 화자 ID는 251명·39명, 방 크기 조합은 5,400개·128개이며 각 교집합은 0이다. 고정된 4개 T1 개발 장면의 동일한 dry mono·원래/회전 공간 입력에서 Adam 2,000의 방위·고도·거리는 13/16·7/16·5/16이었다. Adam 2,944에서 12/16·11/16·7/16이었다. Adam 3,200에서는 11/16·10/16·6/16, 여섯 위치 필드 전체 일치는 1/8이다. Adam 3,500에서는 방위 11/16, 고도 9/16, 거리 4/16, 여섯 필드 전체 0/8이었다. 더 큰 32장면에서 실제 projector 제거를 검증한 시점은 Adam 2,000으로, 방위는 42/64에서 2/64로 내려갔다. [개발 답변과 필드 집계](gemma-development.json) · [32장면 제거 대조](../final-20261206/gemma/t1-controls-2000/summary.json)

실제 들리는 음원의 전사도 독립 채점기의 단어 정규화를 적용해 대조했다. 학습 장면의 음원 8,931건에서 서로 다른 전사가 7,029개, 개발 장면의 음원 228건에서 216개였고 두 집합에 공통인 전사는 0개였다. [학습·개발 집합 대조](gemma-5000/development.json)

Adam 3,968의 같은 4개 T1 개발 장면에서는 방위 11/16, 극각 6/16, 거리 5/16이 정확했다. 90° 회전 시 두 화자의 방위 응답은 8/8 바뀌었고 두 위치의 여섯 필드가 함께 일치한 응답은 0/8이었다. [단계별 원래 입력과 회전 입력의 검산](gemma-development.json)

T1은 두 화자 위치, T2는 조건 질의, T3는 위치와 화자별 전사, T4는 지시된 대상 전사다. 로컬 정답은 논문 부록 D의 허용 문자열을 적용해 방위각 0–350°, 극각 0–180°(수평 90°), 거리 코드는 데시미터로 표현한다. 부록 D의 한 대화 예시는 같은 허용 목록에 없는 고도 −79를 표시한다. 저자 SFT에서 실제 사용한 정답 표기는 미확인이다. 원래 188개 공간 토큰과 188개 음향 토큰, 정답과 EOT 부분의 loss를 사용한다. T2는 3,501에서 실제로 시작됐다. T4의 첫 예정 update는 5,001이다. 각 단계 끝에 T1–T4의 dry mono와 잔향 입력 자유 생성을 측정한다. 첫 단계의 등록 G3는 2,000의 3/8이고 공식 metric cell은 0/24다. [입력 및 loss 검사](../practical-20261208/gemma-tasks.json) · [학습과 평가 코드](../final-20261206/gemma.py)

T3의 등록 공간 쌍 판정은 화자별 방위각을 사용한다. 전사 품질은 시간 순서로 고정한 두 화자의 단어 삽입·삭제·치환으로 별도 검산했다. Adam 2,000의 원래 mono에서 T3는 299오류/274참조단어, T4는 170/183이었다. 잔향 mono에서는 각각 353/274와 158/183이었다. Adam 3,500에서 같은 개발 답변을 다시 채점하니 T3는 6/274·14/274로 개선됐다. T4는 169/183·163/183이었다. 화자 두 명의 발화를 각 시간 슬롯에 고정해 채점했고 별도 파서와 RapidFuzz가 네 패널의 오류 수와 분모를 모두 재현했다. 3,500의 자유 생성 공간 쌍 적중(T1·T2·T3·T4)은 원래 mono 4·0·4·0, 잔향 mono 4·0·4·1로 과제당 4쌍이다. [개발 점수](gemma-development.json) · [독립 전사 검산](verify_gemma_transcripts.py) · [기존 G3 쌍 정의](../completion-20261203/gemma/paired_verdict.py)

Adam 2,000의 등록 독립 G3는 T1·T2·T3·T4 각각 2·0·1·0/2였다. 실제 projector 제거로 답이 바뀐 수는 2·1·2·2/2였다. T4에서 원래 채점기의 화자 귀속 정확도는 2/2였지만 빈 위치에서 생성한 1,024토큰의 비영문 답변은 EOT 없이 끝났고 영문 정규화에서 전부 사라졌다. 해당 질문에서 실제 `none` 응답은 0/1이다. 종료 토큰과 실제 답을 별도로 검산했다. [독립 8문항·공간 개입별 집계](gemma-heldout-2000.json) 등록된 8장면에는 고유 방 크기 8개, LibriSpeech 발화 ID 14개, 화자 ID 11개, 실제 발화된 정규화 전사 13개가 있다. 네 항목 모두 학습·개발과 교집합이 0이었다. 발화는 split 경로를 제거한 원래 ID로 비교했고, 화자 ID는 발화 파일명의 화자와도 대조했다. · [검산 코드](gemma_heldout.py)

Adam 5,000에서 독립 개발 T2 32문항, 11,000에서 T1–T4 각 32문항을 원래 dry mono와 동일 질문으로 자유 생성한다. 각 응답은 원래 공간 입력·projector 제거 두 조건에서 각각 EOT 또는 1,024토큰까지 보존한다. 기존 T1 제어에서 EOT에 이미 도달한 동일 입력의 응답을 재사용한다. Adam 2,000 원래 T1 32문항으로 두 채점기를 검증했다. 발화가 실제 존재한 61개 화자 슬롯에서 방위 적중은 원래 입력 39개, 공간 제거 0개였다. 부재 슬롯 3개를 포함한 기존 64슬롯 집계는 42개와 2개다. 두 입력 모두 32/32개 답변이 종료됐다. [개발 생성과 독립 검산](gemma_full_development.py) · [2,000 기준 결과](gemma-development-t1-2000.json)

기존 좌표 회전 대조에서는 무음 공간 토큰도 마이크 좌표에 따라 달라진다. 개발 15문항에서 두 화자의 실제 위치를 서로 바꾸고 방·마이크·발화·시간 순서·질문을 고정하는 평가를 추가했다. 기준은 원래 질문에 대한 두 답변이 각각 올바른 화자 위치 또는 전사를 더 잘 따르는지다. 모델 출력을 열기 전에 원래 개발 목록에서 T1·T2·T3·T4 각각 4·3·4·4문항을 선택했다. 학습 5,400개·개발 128개 장면의 공간 토큰 수가 모두 실제 샘플 수를 2,560으로 나눈 올림과 일치했다. 선정한 15개 실제 모노 파형의 Gemma 프런트엔드와 subsampling 마스크에서 2,560샘플(160 ms) 간격의 유효 위치 1,190개가 공간 토큰과 일치했다. 좌표를 두 번 교환하면 15개 정답이 모두 복원됐고 두 입력에 같은 정답을 복사한 대조는 0/15였다. [재현 코드](gemma_source_exchange.py) · [평가 대상 선정](interventions.md)

개발 15쌍의 8채널 RIR과 공간 임베딩을 실제 생성하고 새 CPU 프로세스에서 재생성해 동일한 파일을 확인했다. 원래 위치와 교환한 위치 사이에서 방·마이크·무음 패딩·질문·화자의 발화 순서를 고정했다. 별도 설치에서 FFmpeg로 각 발화를 읽어 dry mono와 유효 토큰 1,190개의 정렬을 검증했다. 예전 개발 임베딩과 CPU로 다시 계산한 원래 위치의 유효 토큰 평균 절대 차이는 장면별 0.0160–0.0591이었다. 같은 CPU에서 화자 위치를 교환한 평균 절대 차이는 0.2217–2.2228이었다. 과거 GPU 저장본과의 차이는 장면별 교환 효과의 2.55–10.17%다. CPU의 두 조건은 무음 패딩이 비트 단위로 같고 과거 저장본과의 무음 최대 절대 차이는 0.00538 이하다. 두 CPU 입력에 대한 실제 답변을 8,000과 11,000에서 비교한다. [15쌍의 입력과 해시](gemma-source-exchange.json) · [독립 입력 읽기](gemma_source_exchange.py)

기존 GPU 학습 서비스가 11,000과 G3 결과를 쓴 뒤, CPU에서 최종 optimizer와 다음 표본, 다섯 단계의 실제 자유 생성 답변, 제거·회전 대조, G3 통과 시 기존 로컬 24셀을 검산한다. 결과는 `audit/sprint-20261208/gemma-terminal/REPORT.md`와 `result.json`에 기록한다. `baseline-sprint-gemma-evidence.service`는 이 파일, 단계별 개발 생성 답변, 최종 G3의 원본 JSON과 학습 원장을 지정된 원격 브랜치에 게시한다. CPU 수집기는 2,000의 실제 checkpoint와 G3를 읽어 검증했다. [최종 검산 코드](finalize_gemma.py)

Adam 4,352에서 중간 개발 평가가 완료되기 전에 GPU 프로세스가 두 번 다시 초기화됐다. 4,353을 저장하기까지 361초가 걸렸고 마지막 여덟 문항을 평가한 시간은 114초였다. 개발 평가기가 이제 각 장면의 두 자유 생성과 여섯 teacher-forcing 조건을 저장한다. 재개할 때 체크포인트, 질문, 렌더링한 공간 입력, 원래 임베딩과 음향 특징의 SHA-256을 대조한다. CPU 중단 회귀시험에서는 네 번째 장면 직전에 멈춘 뒤 먼저 끝낸 세 장면을 재사용하고, 음향 특징 하나를 바꾸자 해당 장면만 다시 처리했다. 실제 Adam 5,376의 여덟 장면·16회 자유 생성이 87.64초에 저장됐고, 각 장면 파일과 집계의 입력 해시·출력·프로세스 ID가 일치했다. 이어서 Adam 5,377이 저장됐다. [평가 재개 코드](../final-20261206/gemma.py) · [실제 개발 응답](../final-20261206/gemma/matched-dev/dev-05376.json)

## 수정과 성능

| 문제 | 확인한 원인 | 수정·실험 코드 | 수정 전 → 후 | 독립 검증 |
|---|---|---|---|---|
| Gemma의 T2·T4 미학습 | 2,000까지 제시된 16,000개가 모두 T1이었다. 앞서 두 화자를 가리킬 수 있던 위치 질문 6건을 교정했다. 이번에 실제 훈련에 사용한 T2·T4 답과 목표 화자를 확인했다 | [6개 질문의 수정 이력](../resolution-20261207/gemma-question-binding.json) · [좌표로 검산한 목표 화자](gemma_t4_targets.py) · [기존 trainer와 평가 복구](../final-20261206/gemma.py) | 2,000 → 11,000, 등록 G3 3/8 → 8/8 | T4 개발 회전 쌍 0/4 → 3/4. 독립 G3 2/2, 개발 T2 거리 위치 교환은 0/3. [고정 등록 표본](../final-20261206/gemma/original-g3-11000/g3-verdict.json) |
| Gemma 전체 평가 재개 시 반복 읽기와 RSL 메모리 | 원래 NumPy archive에서 매 소스마다 같은 전체 배열을 다시 풀었다. RSL 조각은 각자 별개의 전체 PCM 배열을 붙잡았다 | [기존 생성 작업의 저장소 읽기](gemma_eval_store.py) · [평가 진입점](../final-20261206/gemma.py) | Synthetic 시작 시 배열 복사량 290.783 GB → 80.394 MB. RSL PCM 조각의 원본 유지량 8.751 GB → 24.308 MB | Synthetic RIR 3,617개와 RSL 원음 조각 360개를 별도 ZIP·NPY reader로 전량 바이트 대조. 이미 생성한 Synthetic 문항 25개의 모노 입력 SHA-256이 일치했다. [전체 분량과 원본 해시](gemma-evaluation-loader-check.json) |
| Small 개발셋의 무음 방향 정답 | 데이터 생산자는 plan의 무음 정책을 읽고 개발셋 생성자는 기본값만 사용 | [학습·개발 생성기](../../recipes/phasecoder_1p5m_retrain_20261202.py) | 6,144개 개발 표본 중 모순 1 → 0 | 모든 마이크 수와 clean/noisy에서 비교. 같은 RNG로 파형 재료·정상 표본 정답 일치. 재개·무음·기하 회귀시험 8개 통과. [결과](phase-validation-labels.json) |
| Small의 음성 도달 전후 정답 | 1.79초 dry context 전체에 음성이 있어도 실제 RIR을 거친 목표 화자가 250 ms 출력에 기여하지 않을 수 있다. 기존 clean 검사에 더해 noisy 개발에서 이 사례를 발견했다 | [RIR의 비영 탭과 음원의 도달 구간을 검사하는 생성기](../../recipes/phasecoder_1p5m_retrain_20261202.py) | 개발 6,144개 중 3채널 noisy 80번의 잘못된 방향·고도·거리 16/10/3 → 무음 37/17/12. 3채널의 직접 컨볼루션 출력은 모두 정확히 0 | 별도 학습 6,144개에서 기존 정답이 모두 유지됐다. 실제 다른 학습 화자의 연속 두 창을 한 샘플 이동하자 마지막 잔향이 남은 채널이 3개에서 0개로 줄었고 두 판정 모두 일치했다. CPU 두 설치에서 결과를 재생성했다. [실측](phase-rir-support.json) · [검산 코드](phase_validation_labels.py) |
| Small 평가의 비유한 posterior | 중심 마이크의 반지름 0에서 공식 구면좌표 각도가 정의되지 않는다. 독립 Small 평가기가 이전에 보정한 공개 CLI와 다른 함수를 호출했다 | [공통 좌표 임베딩](../../recipes/phasecoder_validity_20261130.py) · [Small 평가 진입점](../../recipes/phasecoder_1p5m_eval_20261202.py) | 독립 화자 3명, 3·5·7채널에서 NaN 228/228 → 0/228 | 6프레임에서 방향 출력 3개, 무출력 3개. 보관 RSL·LOCATA의 입력 A·B 각각 40/40 임베딩 비트 일치. 위치 추정 G4 미통과. [체크포인트·파형·출력](phase-small-evaluator.json) |
| Small 학습 전 마이크 임베딩 검사 | 최대 오차 누적에서 NaN이 사라져 전체 NaN인 참조가 오차 0으로 통과했다 | [임베딩 검산](../../recipes/phasecoder_1p5m_retrain_20261202.py) | 참조 전체 NaN에서 0.0 → 예외, 정상 공개 코드에서 최대 차이 9.51×10⁻¹⁶ | 3–8채널의 24가지 유한 입력과 손상된 참조를 구별했다. 중단·재개 포함 9개 회귀 검사 통과. [검사](../../tools/test_phasecoder_1p5m_resume.py) |
| PhaseCoder 저장 예측의 비유한 값 | NumPy argmax가 NaN인 posterior를 유효 방향으로 처리했다 | [공통 디코더](../../recipes/phasecoder_validity_20261130.py) · [독립 채점](../../recipes/phasecoder_1p5m_rescore_20261202.py) | 정답 −180°에서 38개 NaN을 적중으로 집계 → 손상 위치에서 중단 | 두 설치에서 6M·Small의 저장 posterior 1,962,392행 및 기존 점수를 검산했다. [검산 결과](phase-saved-posteriors.json) |
| Small의 배열 일반화 | 배열 기하 변화에 민감하나 훈련 정사각형으로의 신호 보간만으로 복구되지 않음 | [배열 보간과 물리적 순열 검사](phase_interpolation.py) | 잔향 4/7채널 seed 61553에서 1/125·2/120 → 4/125·5/120 | 새 seed 41173에서는 7/123·7/121 → 5/123·2/121. 해당 개입 종료. [실측](phase-interpolation.json) |
| SPATEX fixed-4의 방향 선택 | 독립 학습본에서 발화와 음량에 의존. 고정 4채널 단일 목표 학습 8회로는 이미 학습된 방향 선택 기능이 소실되지 않았다 | [64개 새 훈련 표본, 공개 가중치 전이](spatex_transfer.py) | 독립 학습본 quiet 1/32. 별도 전이 전·후 모두 30/32 | 자연 혼합과 두 음량 조건에서 두 방향 모두 정답인 장면은 각 15/16. 세 조건 모두 13번 장면에서 실패했다. [장면별 두 목표의 SI-SNR](spatex-transfer.json) |
| SPATEX의 단일 장치 학습 재현 | 8개 DDP rank가 각각 역전파한 뒤 평균하는 연산을 기존 경로가 loss에서 먼저 나눴다. 기존 순차 샘플러와 dropout 스트림도 원본과 달랐다 | [학습과 재개](../../tools/spatex_fixed4_compat/mid_epoch.py) · [rank별 상태](../../tools/spatex_fixed4_compat/replica_accumulation.py) | 동일 파형·난수에서 첫 clipped gradient의 원본 대비 상대 오차 0.761760% → 0.00000705%. 두 update 후 가중치 상대 오차 0.51446% → 0.00377% | 실제 CPU Gloo 프로세스 8개와 단일 fixed-4 비교. 중단·복원 전후 모델 텐서 749개·Adam 텐서 2,211개와 훈련·검증 호출 24개가 비트 일치. [수정 전](spatex-loss-first-reference.json) · [수정 후](spatex-replica-resume.json) |
| Dixtral Plaza/Beth 반복 | 원본 decoder 입력의 음향 교환에 따라 반복이 이동. 입력 로더와 특징 추출의 추가 차이는 검출되지 않음 | [WAV·mel 독립 재구성](dixtral_frontend.py) | 두 장치 모두 원본 PCM 일치, 각각 12개 전체 청크의 native mel 최대 절대 오차 0 | Plaza의 포화 PCM 75샘플, Meetup 0. 마지막 민감 청크 4의 RMS는 −17.62/−25.19 dBFS. 공식 cpWER 25.677269%. 음량만 바꾼 결과는 다음 행에 있다. [청크 결과](dixtral-frontend.json) |
| Dixtral Plaza/Beth의 원본 반복 | 같은 파형의 전체 음량이 반복 진입에 인과적으로 작용했다. 스펙트럼, 상대 화자 음량, 마스크, decoder를 고정했다 | [원음 gain 재구성과 원본 추론](dixtral_full_gain.py) | Plaza 4,019/1,349 오류 → 308/1,349 | Beth가 444토큰에서 EOS. Meetup 3개 원본 토큰열 보존, native scorer와 독립 순열 점수 일치. [평가 증거](dixtral-full-gain.json) |
| Small의 최종 분류기 | 정상·붕괴 Small의 독립 방 음성에서 기존 분류기만 교체해도 방향 회복이 일어나지 않았다. 두 모델 모두 class token에서 선형으로 복원한 방향도 낮았다 | [기존 native 연산과 실제 azimuth head 교체](phase_room_readout.py) | 정상 54/979 → 43/979, 붕괴 51/979 → 30/979 | 두 seed·4/7마이크. 동일 입력의 공개 6M 617/979, 학습 없는 GCC-PHAT 방향 추정은 642/979. 2,048개 원래 class 결정쌍을 이전 독립 실행과 대조했다. [저장 가중치 해시·block별 판독](phase-room-readout.json) · [행별 독립 검산](verify_phase_room_readout.py) |

### 공개 6M과 독립 Small의 코드·설정 대조

공개 Git revision은 `7db2e47c`다. Small은 그 revision의 모듈에 논문의 Small 설정을 적용한 1,533,253개 파라미터 모델이다. 저자의 Small 가중치와 학습 코드는 미공개다.

| 항목 | 공개 구현·논문 | 독립 Small의 실행 경로 |
|---|---|---|
| 입력 특징·마이크 순서 | 16 kHz의 250 ms 입력에 256점 STFT, hop 128. 각 프레임의 마이크별 magnitude와 phase를 한 patch에 묶는다. 별도 마이크 쌍이나 수동 IPD 부호는 사용하지 않는다. [배포 특징 함수](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/phasecoder_jax/utils.py#L23) | 동일한 특징 함수를 호출한다. 위치와 음파에 동일한 마이크 부분집합·순서를 적용하고, 좌표계를 바꿀 때 마이크와 소스에 같은 변환을 적용한다. [assemble](../../recipes/phasecoder_1p5m_retrain_20261202.py#L517) |
| 좌표·geometry embedding | 마이크 centroid를 원점으로 두고 미터 단위 반경과 두 각도를 256차원 MPE로 변환한다. [공개 MPE](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/phasecoder_jax/phasecoder_model.py#L330) | 반경 0의 임베딩은 0으로 연장한다. 유한한 24개 입력에서 공식 함수와 최대 차이 9.51×10⁻¹⁶이다. [mpe_batch와 검산](../../recipes/phasecoder_1p5m_retrain_20261202.py#L440) |
| 가변 배열·attention mask | 토큰 수는 CLS 1개 + 프레임 수 × 실제 마이크 수다. self-attention에 별도 마이크 mask 인자를 넘기지 않는다. [블록](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/phasecoder_jax/model_transformer.py#L66) | 한 microbatch 안에서는 실제 채널 수를 하나로 고정하고, 다음 microbatch에서 3–8개 중 다시 뽑는다. 같은 블록에 패딩 없는 토큰을 전달한다. [Producer](../../recipes/phasecoder_1p5m_retrain_20261202.py#L813) |
| 토큰·좌표 결합 | 프레임 우선 순서로 patch를 펴고 MPE는 마이크별로 반복한다. [공개 forward](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/phasecoder_jax/phasecoder_model.py#L217) | 공식 호환 경로는 같은 repeat를 쓴다. 4채널 132개 중 96개의 인덱스가 다르다. tile로 정렬한 별도 분기도 기존 G4에 실패했다. [forward_logits](../../recipes/phasecoder_1p5m_retrain_20261202.py#L608) · [인덱스 회귀 검사](../completion-20261203/phasecoder/geometry_regression.py) |
| Transformer | 5개 블록, 4개 head, 임베딩·FF 폭 256. attention의 QKV 전체 폭은 `embed_dim * num_heads`다. [배포 파라미터](https://github.com/google-deepmind/phasecoder/blob/7db2e47c4653041d5a526236f6f61e44debf3efa/phasecoder_jax/model_hparams.py#L50) | 2개 블록, 2개 head, 임베딩·FF 폭 256. 같은 블록 코드에서 QKV 전체 폭이 1,024에서 512로 바뀐다. [SMALL과 MEDIUM](../../recipes/phasecoder_1p5m_retrain_20261202.py#L66) |
| DOA·loss | 방위 38개, 거리 13개, 고도 18개 출력이며 마지막 클래스는 무음이다. 논문은 가장 가까운 grid에 one-hot 정답을 부여한다. [논문 부록 B](https://proceedings.mlr.press/v306/dementyev26a.html) | 방위·고도·거리 순서의 정답과 각 head를 명시적으로 연결한다. 교차엔트로피 가중치는 1·1·0.5다. [grid](../../recipes/phasecoder_1p5m_retrain_20261202.py#L141) · [loss](../../recipes/phasecoder_1p5m_retrain_20261202.py#L641) |
| 데이터 분포·optimizer | 13종 벽 재질, 150만 RIR, 400만 음성 조각. AdamW, 전역 배치 512, clean 670k와 distractor 30k. [논문 3.2절](https://proceedings.mlr.press/v306/dementyev26a.html) | 방별 단일 흡음계수와 축소 RIR ring, 128개씩 4회 누적. clean 최고 LR 1e-4, distractor 1e-5. 단축 실험에서는 cosine 기간도 단축됐고 논문 미기재 AdamW 값에는 로컬 기본값을 썼다. [RIR](../../recipes/phasecoder_1p5m_retrain_20261202.py#L147) · [scheduler](../../recipes/phasecoder_1p5m_retrain_20261202.py#L795) |

논문 Table 1의 Small Acc@10은 RSL dev 28.03%, RSL test 45.73%, LOCATA 40.00%다. 저자는 Small이 마이크 배열 변화에 취약했다고 보고한다. 저자 측 실측과 로컬 개발방의 실패는 각자의 입력·분모로 기록했다. [논문 Table 1 및 부록의 모델 설정](https://proceedings.mlr.press/v306/dementyev26a.html)

훈련방과 훈련 화자의 2,048개 입력으로 azimuth head만 새로 맞춘 뒤 개발방 1,024개 장면에서 모든 방향 출력과 무출력을 채점했다. 정상 Small의 방향 분류기 입력에서 두 좌표를 선형 복원한 방위 MAE는 87.99°, 훈련 정답 순서를 섞으면 88.27°였다. 붕괴 Small은 각각 92.02°·91.82°였다. 같은 훈련 자료·개발 자료를 사용한 공개 6M에서는 세 번째 블록의 class token에서 89.30°, 네 번째 블록 25.35°, 다섯 번째 블록 22.05°, 분류기 입력 20.35°였고 마지막 입력의 섞은 정답은 91.82°였다. 원본 위상 특징과 실제 마이크 좌표로 GCC-PHAT를 계산하면 18.81°였다. 이 실험은 실제 입력에 방향 단서가 존재하고 두 Small의 분류기만으로는 복구되지 않음을 확인했다. Small 블록 내부의 비선형 방향 정보나 저자 가중치의 동작은 미확인이다. [979개 유성 프레임의 실측](phase-room-readout.json) · [프레임별 방향과 예측](phase-room-readout-predictions.npz)

기존 전역 배치 512 실측은 clean 464.32, distractor 340.13 step/min이다. 두 단계의 원래 step 수에 적용하면 25.52 GPU-h이고 공식 진척은 0/700,000이다. [처리량](../completion-20261203/resources/training-costs.json) · [기존 G4 판정](../final-20261206/phase/registered-gate4/)

로컬 RIR 생성기 3개 프로세스가 완료한 414개 shard에는 26,496개 방의 52,992개 다채널 소스 응답이 있다. 생성 작업의 실측 경과시간은 9,058.8초였다. 같은 속도·직렬화 형식으로 논문의 150만 개를 준비하면 생성 약 71.23시간, 전체 동시 보관 약 241.15 GB가 필요하다. 스트리밍하면 동시 보관량이 줄고 GPU 연산과 RIR 생성을 겹칠 수 있다. 4,646개 방에는 image-source order 상한이 적용됐다. 논문은 400만 개의 250 ms 음성 조각을 기술한다. 로컬 학습기는 update별 난수로 RIR·발화·시작점을 다시 뽑으므로 같은 크기의 고정된 음성 목록을 재생하지 않는다. 저자의 실제 음성 목록과 13종 벽 재질 분포는 미확인이다. [기존 shard와 시간 기록 대조](phase-rir-cost.json) · [산출 코드](phase_rir_cost.py)

정상 Small 98,656은 알려진 배열·직접파에서 Acc@10 92.97%, 새 회전각에서 83.01%였다. 같은 4채널 직접파 실험에서 마이크 간격을 0.75–1.25배로 바꾸면 기존 정상 모델의 동종 개발 Acc@10이 29.88%로 내려갔다. 해당 간격으로 4,000회 별도 학습한 뒤 50.78%까지 회복했다. 연속 임의 평면 배열에서는 6.64%에서 4.49%로 떨어졌고, 실제 방과 다른 화자에서도 낮은 성능이 지속됐다. [간격별 저장 점수](../final-20261206/phase/spacing/endpoint.json) · [평면 배열 대조](../final-20261206/phase/planar/endpoint.json) 이번 개발방 패널에서는 방 파형을 가상 정사각형으로 보간해도 두 seed에 걸친 개선이 없었다. 별도의 48k 붕괴 분기에서 원시 phase의 방향쌍 RMS 차이는 2.402, 입력 projection은 1.757, 두 블록 후 class token은 0.01850과 0.000175, logits은 0.000118이었다. 그 분기의 마지막 표현을 독립 화자에서 선형 판독한 Acc@10도 임의 배열에서 5.63%였다. 98,656/122,656 가중치 간 Transformer 이식에서도 임의 배열 적중률은 7.03%에 머물렀다. 방향 정보 약화는 확인되지만 이를 일으킨 단일 구현 결함이나 충분한 공식 훈련량은 아직 특정할 수 없다. [분기별 층간 추적](../completion-20261203/phasecoder/trace.json) · [화자 분리 probe](../completion-20261203/phasecoder/readout/frozen-probe.json) · [정상·붕괴 가중치 이식](../resolution-20261207/phase-graft.json)

PhaseCoder 논문 3.2절은 400만 개의 250 ms 조각을 기술한다. 로컬 생성기는 같은 음성을 다시 쓸 때도 참조 좌표를 다시 뽑을 수 있다. 같은 정상 Adam과 같은 학습 음성 512개·같은 미니배치 순서로 고정 좌표와 매 제시 시 회전한 좌표를 비교했다. 회전할 때에는 파형과 채널 순서를 고정하고 마이크와 방향 정답을 함께 회전했다. 처음 32 update의 가중치·Adam 해시는 같았다. 이후 480 update 뒤 개발 A의 4·7채널은 고정 20/251·23/244, 재추출 12/251·15/244였다. 개발 B는 각각 13/243·19/241과 5/243·10/241이었다. 두 패널은 같은 미사용 방 은행에서 서로 다른 음성 조각과 기하를 뽑았다. 원래 3–8채널 G4 개발 입력을 CPU에서 다시 렌더링해 2,912개 음성 프레임을 모두 채점하자 고정 방식의 강제 방향 Acc@10은 5.7005%(Wilson 95% 하한 4.9153%), 재추출은 6.5591%, 시작점은 5.1511%였다. 고정 방식은 37개 중 19개 방향을 내고 한 방향에 39.0%가 집중됐다. 좌표를 잘못 짝지었을 때 하락은 0.7898%p였다. 두 분기를 종료했다. 이번 CPU 렌더의 파형 SHA와 기존 G4 실행의 SHA는 달랐고, 2,000/6,000 단계 비교에 해당하는 공식 G4 실행은 추가하지 않았다. 저장한 두 Adam을 다시 읽어 각 1,536개의 최종 출력이 같았고, 독립 NumPy 환경에서 전체 12,288행의 적중·오차를 검산했다. [학습·체크포인트](phase-fixed-clips.json) · [전체 G4 개발 입력의 점수](phase-fixed-validation.json)

저자의 `97.pt` 평가 CSV와 제공받은 원본 4채널 테스트 묶음을 500개 ID로 결합했다. 메타데이터에서 목표가 마지막 간섭 화자보다 작았던 262장면 중 260장면에서 첫 마이크 SI-SNRi가 양수였고 평균은 14.057 dB였다. 나머지 238장면은 233개 양수, 평균 12.304 dB였다. SIR은 합성기의 마지막 간섭 화자와의 비율이며 범위는 ±5 dB다. 로컬 ±9 dB 방향 전환 평가와 측정 조건이 다르다. 저자 고정배열 모델이 자연 음량 조건에서 작은 목표 음성을 향상시켰다는 독립적인 비교 근거다. [배포 CSV·데이터 revision과 전체 집계](spatex-published-sir.json)

같은 500장면의 독립 fixed-4 Adam 750 결과를 두 설치에서 저장한 CSV로 확인했다. 장면별 SIR, 방의 RT60, 목표 방위각, 채널 수가 배포 메타데이터와 500/500개 일치했다. 목표가 마지막 간섭 화자보다 작은 262장면 중 SI-SNRi가 양수인 수는 로컬 45개(평균 −1.420 dB), 저자 fixed-4 260개(+14.057 dB), 저자 variable-array 255개(+13.809 dB)였다. 나머지 238장면에서도 로컬 7개(−3.098 dB), 저자 fixed-4 233개(+12.304 dB)였다. 로컬 fixed-4의 손실은 원래 훈련 범위인 ±5 dB에서도 나타났다. 이 집계는 보관된 추론 결과만 사용했으며, 방향별로 어느 화자를 선택했는지는 개발셋의 두 방향 질의로 측정한다. [같은 장면의 비교와 입력 해시](spatex-published-sir.json)

고정배열 4채널의 저자 학습 예시는 GPU 8개에 각 장면 하나씩 배분한다. Adam 750과 실제 8장면에서 로컬 순차 누적과 장면별 독립 복제의 화자 임베딩 및 공유 encoder에 도달하는 activity gradient가 비트 일치했다. 단일 장치에서 8장면을 함께 정규화하면 gradient는 상대 L2 3.248% 달라졌다. 기존 단일 장치 sampler와 배포 DDP sampler는 같은 10,000장면을 사용했으나 첫 epoch의 같은 위치에 놓인 항목은 0개였다. [구성별 손실·gradient 및 표본](spatex-rank-batch.json)

8-rank 수정을 적용하자 전체 학습 실행기가 이전 셸 파일의 SHA-256을 요구해 초기화에서 종료됐다. 기존 `config.json`이 있으면 새 sampler 설정도 건너뛰었다. 상위 실행기를 검증한 새 셸 파일에 연결하고, 아직 학습하지 않은 기존 설정은 단일 장치 8-rank 설정으로 전환하도록 수정했다. 이미 checkpoint가 있는 기존 학습 기록은 원래 설정과 함께 보존한다. 원본·반경 보정 두 진입점에서 CPU로 실제 trainer 로딩을 확인했다. 신규 설정, 과거 설정 전환, 동일 설정 재개, 다른 설정의 checkpoint 보호를 회귀시험했다. 기존 G3·G4에 따라 전체 학습을 시작한 횟수는 0이다. [상위 실행기](../completion-20261203/spatex/single/training_route.py) · [전체 학습 설정](../../tools/spatex_fixed4_compat/full_config.py) · [복원 시험](../../tests/test_spatex_fixed4_resume.py)

SPATEX의 8회 전이에는 epoch 1의 100–163번 표본을 사용했다. 학습 시 유효한 4채널을 사용하고, 개발 시 기존 패딩·마스크를 포함한 동일 파형으로 두 모델을 비교했다. 두 소스의 ±9 dB 변화에서 quiet 적중은 각각 15/16이었다. 개발 16장면의 방·화자는 학습 집합과 분리되어 있다. 이 결과로 독립 학습의 원인이 학습량 하나라고 결론 낼 수 없다. 기존 독립 모델의 실제 GPU 학습은 450→750회에서 1,000장면 개발 SI-SNRi −2.671→−2.381 dB였고, 이어진 진단 분기에서는 등록 G3가 7/16으로 남았다. 전이 없이 원래 125,000회를 수행할 예상 시간은 실측 6.398 step/min 기준 325.6 GPU-h이다. 공식 학습에 산입한 step은 0이다. [실측 비용](../completion-20261203/resources/training-costs.json) · [방·발화 교환](../resolution-20261207/spatex-crossed-scenes/)

동일한 공식 단일 목표 학습의 원래 두 저장점 Adam 450·750을 개발 16장면에서 직접 비교했다. ±9 dB의 32개 혼합에서 두 저장점 모두 방향을 어느 화자로 지정해도 큰 목소리를 선택했다. 작은 목소리 적중은 0/32 → 0/32이고, 세 화자의 자연 혼합에서도 두 방향을 모두 맞힌 장면은 0/16 → 0/16이다. 원래 1,000장면의 평균 SI-SNRi 개선 0.29 dB에는 이 패널의 방향 선택 개선이 수반되지 않았다. 192회 CPU 추론에 약 44.53분이 들었고, 원래 학습 가중치는 고정했다. 독립 채점에서 요청 방향별 모든 참조 SI-SNR 순위와 사전 등록한 혼합의 음량 관계를 대조했다. [두 가중치의 장면별 출력 점수](spatex-native-curve.json) · [계산과 독립 재채점](spatex_native_curve.py)

기존 Adam 750의 모델·optimizer에서 시작해 독립된 두 경로를 실제 758까지 저장했다. 같은 64개 학습 장면을 같은 순서·rank별 난수·단일 목표 loss로 제시했고, 각 장면의 파형 SHA-256을 두 경로에서 대조했다. 2초 전체 파형에서 loss를 8로 나눈 경로와 역전파 후 gradient를 평균한 경로 모두, 독립 개발 16장면의 ±9 dB 조건에서 작은 화자 0/32, 자연 혼합의 두 방향 동시 적중 0/16이었다. 별도 채점이 192개 출력의 SI-SNR 순위, 각 optimizer의 8회 update와 두 체크포인트의 해시를 확인했다. gradient 평균 수정은 원래 DDP의 수치 연산을 복원했지만 이 구간에서 방향 선택을 복구하지 못했다. 해당 수정 하나를 근거로 125,000회 학습을 시작할 수 없다. 독립 holdout은 기존 절차대로 보존했다. [훈련과 개발 원자료](spatex-rank-continuation.json) · [독립 채점](spatex_native_curve.py)

Dixtral의 3,953단어 반복을 한 구절까지만 남겨 오류에 귀속한 기존 대조에서 Plaza 구간은 4,019오류(361S, 45D, 3,613I)에서 465오류(67S, 384D, 14I)가 됐다. 전체 기준 3,554/235,726 = 1.508%p다. 이 대조는 논문과의 1.377269%p 차이를 설명할 만큼 크다. 공식 decoder 출력과 원장에는 원래 점수가 들어 있다. 원래 CUDA 배치에서 첫 100토큰을 재현한 뒤 원음 전체 RMS를 맞춘 −7.273046 dB를 적용했다. 동일한 Beth 입력에서 17번 토큰부터 달라지고 47번에서 시작하던 11토큰 반복이 사라졌다. 원본 모델·배치 구성·마스크·멈춤 규칙·4,000토큰 한도를 유지하고 Plaza 세 화자 모두 같은 음량으로 전체 재생성했다. Beth는 원래 4,000토큰에서 중단됐고, 개입 후 444번째 토큰에서 EOS를 냈다. Linda는 원래 441토큰과 완전히 같고 Rachel은 646→642토큰이었다. Meetup 세 화자의 전사는 모두 토큰 단위로 같았다. Plaza 오류는 4,019(3,613I·361S·45D) → 308(32I·191S·85D)이었다. 160개 녹음에서 Plaza 한 건의 결과를 교체한 진단 cpWER는 56,817/235,726 = 24.102984%로 1.574285%p 감소했다. 독립 최소 편집거리 채점으로 3!개 화자 배정을 전부 비교해 두 녹음의 원본·변경 후 오류 수를 재현했다. 이 음량 조정은 저자 평가에서 확인된 공통 입력 처리 규칙이 아니어서 공식 cpWER는 60,528/235,726 = 25.677269%다. [원래 100토큰 대조](dixtral-native-gain.json) · [전체 종료·오류 구성](dixtral-full-gain.json) · [실행·독립 검산 코드](dixtral_full_gain.py) · [원음 특성](dixtral-frontend.json)

Dixtral이 지정한 데이터 준비 저장소는 `240629.1_eval_small_with_GT`를 사용하며 Lhotse 단일채널 분기에서 각 장치의 `ch0.wav`를 연다. 원본 cpWER를 구성하는 실제 160개의 cut을 각 실행 manifest 해시로 식별했다. 160/160이 시작 0의 전장 16 kHz 단일채널 cut이고 녹음 transform이 없었다. 모든 원본 WAV의 전체 SHA-256과 크기가 Microsoft 배포 LFS 객체와 일치했다. 문제의 두 녹음은 각각 12개의 mel window가 decoder에서 저장한 값과 완전히 같았다. 공개 입력 경로에서 Plaza 음량을 다른 마이크 RMS에 맞추는 처리는 확인되지 않았다. [160개 원음과 두 모델 입력 연결](dixtral-release-inputs.json) · [발표 구현의 데이터 준비](https://github.com/BUTSpeechFIT/mt-asr-data-prep/blob/276833f793b77a1e2f25f2509adfcf31a64f57c4/dataset_scripts/prepare_notsofar.sh) · [배포 단일채널 로더](https://github.com/Lakoc/lhotse/blob/7d6fc89c0eff347c050d653d9b9ed5acd4027290/lhotse/recipes/notsofar1.py)

LS-EEND의 Oracle SAD 혼동은 eval에서 IS1009b·EN2002c·IS1009c의 39,369·24,286·18,580단위, dev에서 IB4002·IS1008d·IS1008b의 63,583·27,891·24,729단위가 가장 크다. 풀링 분모는 eval 3,071,388, dev 3,155,865다. 공식 AMI의 zero collar와 median 1을 유지했다. 원래 DER는 17.306410%·17.836695%다. 앞선 커밋의 인접 posterior 사용 결과는 수정된 추론으로 기록했다. 저자 회의별 출력과 wav.scp가 없어 특정 회의가 논문 대비 초과분을 일으켰는지는 판단할 수 없다. [회의별 원자료](../resolution-20261207/lseend-oracle.json) · [저자의 설정 설명](https://github.com/Audio-WestlakeU/FS-EEND/issues/25)

## 공식 조건과 자산

Nemotron AliMeeting Near 4건과 NOTSOFAR MHM 4건은 4개 지연 조건 모두 기존 DER 공차 안에 있다. 모델 카드는 헤드셋 혼합과 참조 출처를 제공한다. 채널 리스트, 정렬, 가중치, downmix·resampling 명령 또는 결과 PCM 해시가 확보되어야 기존 입력과 대조할 수 있다. NOTSOFAR의 현지 160개 ID는 80쌍이 각각 같은 파형을 공유한다. 같은 쌍에서 화자 수가 일치하는 현지 출력으로는 카드의 세 지연 조건에서 127·127·119회의 홀수 적중을 얻을 수 없다. [PCM 및 항목별 계수](../../evidence/inputs/nemo-nsf-headset-pair-counts.json) 원본 대형 배치의 추가 GPU는 별도이며 현재 장비는 16 GB다. 나머지 프로토콜 보류 2건은 `community-6520c0a48e30b9ed`와 `diarizen-3414ef8e6ea5db27`이다. 대체 참조로 측정한 별도 BLOCKED 행은 `diarizen-0a6d9b456d2f4c17`이다. [공식 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/main/README.md) · [조건 ID와 지연별 판정](../../PRACTICAL_REPRODUCTION_LEDGER.csv)

PhaseCoder 6M의 네 조건은 RSL dev, RSL test 80개, LOCATA tasks 1+2, LOCATA moving task 3이다. 기존 A/B 결과는 차례로 4.6086°/97.988%, 10.2626°/83.378%, 3.8166°/92.5877%, 5.6724°다. 이 숫자는 원장에 등록된 각 로컬 scorer의 결과다. 별도로 tasks 1+2의 고정 예측에서 출력한 프레임 기준 적중은 64/74, 전체 음성 기준은 64/522다. 전자는 86.49%, 후자는 12.26%, 출력률은 14.18%다. 공개된 선택 규칙만으로 둘 중 하나를 논문의 공식 분모로 승인할 수 없다. Task 3의 9.85°는 이동 단일 화자를 다룬 본문 수치이다. 요청한 recording IDs, mask, 시간 정렬, 무출력·겹침·평균 규칙이 모두 확인된 조건은 0/4다. [고정 예측의 분모](../final-20261206/locata-populations.json) · [공식 배포와 원본 메타데이터](../completion-20261203/phasecoder/release-protocol.json)

저장 예측의 채점 경로에서 손상된 posterior가 실제 방향으로 집계되는 오류를 수정했다. 38개 값이 모두 NaN인 한 음성 프레임에서 기존 채점기는 −180°를 출력해 같은 방향의 참조를 적중 처리했다. 수정 후 저장 posterior의 프레임 수·클래스 수·유한성을 확인한다. 6M과 Small의 두 설치에서 각각 저장 패키지 41개의 취득 SHA-256을 대조했다. raw와 gain을 포함한 1,962,392행의 두 argmax와 기존 분모·적중 수가 모두 보존됐다. 두 Python 설치에서 동일한 JSON을 독립 생성했다. [파일별 원본 해시를 묶은 검증 기록](phase-saved-posteriors.json) · [검산 코드](phase_saved_posteriors.py)

| 6M 조건 | 기존 로컬 음성 프레임 | raw 방향 출력 / 적중 | gain 방향 출력 / 적중 |
|---|---:|---:|---:|
| RSL dev | 160,746 | 154,679 / 151,906 | 150,973 / 148,235 |
| RSL test | 13,135 | 11,054 / 9,250 | 11,660 / 9,412 |
| LOCATA tasks 1+2 | 522 | 74 / 64 | 467 / 382 |
| LOCATA task 3 | 439 | 43 / 34 | 370 / 300 |

위 합계는 기존 로컬 2/3 음성 마스크와 RSL WebRTC mode 0에 해당한다. 논문용 분모는 네 조건 모두 미확정이다.

| 필요한 자산 | 영향 조건 | 확인한 경로 | 추가 제공이 가능할 때의 최소 조치 |
|---|---|---|---|
| SPATEX fixed-4 가중치 | BLOCKED 4 | 저자 저장소·배포표·Hub, 기존 메일 회신, 검증한 7개 평가셋 | `mctatt_logit_mean_fixed4_3090/97.pt`와 설정·SHA |
| PhaseCoder Small과 scorer | BLOCKED 3, 별도로 6M 4 | 공개 6M 전용 트리·release, 발표·논문, 11월 28일 요청 | Small checkpoint와 해당 recording manifest·frame scorer |
| Gemma SFT와 adapter/projector, 평가셋 | 별도 24셀 | 같은 저자 요청·공개 트리 | 공식 학습·평가 manifest와 adapter/projector revision |
| DIHARD II/III, CALLHOME, Ego4D, REPERE, Mixer 6 | BLOCKED 20 | 원 데이터 카탈로그, 현지 라이선스·재고와 등록 ID | 이미 허가받은 원음 볼륨 또는 소속 기관 배포 경로 |
| LS-EEND Sim1–8 원본 혼합 | BLOCKED 8 | 공개 FS-EEND 트리와 설정 | 8×500개 test mixture lists 및 대응 원음·RTTM |
| RAMC RTTM/UEM | BLOCKED 1, 프로토콜 2 | 43개 녹음, 두 reference, 저자·변환기 이력 | `G00000000` 처리 규칙과 43회의 참조 |
| NSF-QA 평가 설정 | BLOCKED 4 | 공개 QA·요약 주석과 등록 실험 | judge 프롬프트·revision, 채널 선택·ROUGE-L 집계 |
| Dixtral 및 LS-EEND 논문 당시 세션별 산출물 | 수치 초과 3 | native 입력·출력, 발표된 generation 설정, LS-EEND 저자 답변 | Dixtral generation roster, LS-EEND 회의별 posterior/RTTM·wav.scp |

사용자가 추가 제공할 자산은 현재 없다. SPATEX 응답으로 받은 테스트셋은 3,500장면·10,500 WAV이고 PhaseCoder의 요청은 기존 스레드에 있다. 이번 작업에서 외부 메일을 보내거나 유료 자원을 사용하지 않았다. 외부 BLOCKED는 38건 미측정과 2건 대체 자료·집계로 총 40건이다. 두 대체 행은 DiariZen RAMC 2화자와 Dixtral 요약이다. [이력과 최소 요청문](../../research_baseline/AUTHOR_REQUESTS.md) · [접근 경로](../../evidence/ACCESS.md) · [공개 자산 revision](../practical-20261208/public-assets.json)

## 재실행

저장소의 `own/baseline`에서 실행한다. 학습 서비스는 기존 `baseline-practical-gemma.service` 하나가 GPU lease를 관리한다. 저장 이력 검산에는 GPU가 필요하지 않다.

```bash
ionice -c3 nice -n 15 python3 -IB audit/sprint-20261208/move_nemo_captures.py
ionice -c3 nice -n 15 env CUDA_VISIBLE_DEVICES= .artifacts/env/dixtral-gpu/bin/python -IB audit/sprint-20261208/move_closed_nemo.py move
taskset -c 8,9 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB tools/test_phasecoder_1p5m_resume.py
taskset -c 8,9 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/phase_validation_labels.py
taskset -c 10,11 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/phase_validation_labels.py --rir-support
taskset -c 10,11 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX2,FMA3,AVX,F16C .artifacts/env/dicow-independent/bin/python -IB audit/sprint-20261208/phase_validation_labels.py --check-rir-support
taskset -c 8,9 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/phase_transfer.py
taskset -c 8,9 nice -n 15 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/phase_fixed_clips.py
taskset -c 8,9 nice -n 15 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/phase_fixed_validation.py
taskset -c 3 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-independent/bin/python -IB audit/sprint-20261208/phase_fixed_validation.py --verify
taskset -c 8,9 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/phase_interpolation.py
taskset -c 8,9 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/phase_small_evaluator.py
taskset -c 2 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/staging/shm-relocated/dixtral-torch210-1000/venv/bin/python -IB audit/sprint-20261208/dixtral_frontend.py
taskset -c 2,3 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 .artifacts/env/dixtral-gpu/bin/python -IB audit/sprint-20261208/gemma_progress.py 2955 --checkpoint audit/final-20261206/gemma/checkpoints/t1-first-04000.pt
taskset -c 8,9 nice -n 15 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .artifacts/env/spatex-train-gpu/bin/python -IB audit/sprint-20261208/spatex_native_curve.py
.artifacts/env/dixtral/bin/python -IB audit/sprint-20261208/dixtral_full_gain.py --verify
bash audit/completion-20261203/resources/bound.sh phase-room-readout 3 5 4 --start-ram 36 --floor 28 -- taskset -c 10,11 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/phase_room_readout.py
taskset -c 3 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-independent/bin/python -IB audit/sprint-20261208/verify_phase_room_readout.py
python3 -IB audit/sprint-20261208/spatex_native_curve.py --verify
python3 -IB audit/sprint-20261208/spatex_native_curve.py --verify-continuation
env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-independent/bin/python -IB audit/sprint-20261208/phase_saved_posteriors.py
taskset -c 8,9 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-independent/bin/python -IB audit/sprint-20261208/gemma_source_exchange.py --check-inputs
taskset -c 8,9 env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral-gpu/bin/python -IB audit/sprint-20261208/gemma_resume_update.py
taskset -c 8,9 env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PRA_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB audit/sprint-20261208/gemma_t2_range.py
taskset -c 2 env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 .artifacts/env/dicow-independent/bin/python -IB audit/sprint-20261208/gemma_t2_range.py --verify
taskset -c 3 env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral-gpu/bin/python -IB audit/sprint-20261208/verify_gemma_eval_store.py --output /tmp/gemma-eval-store-check.json
python3 -IB audit/sprint-20261208/gemma_development.py
python3 -IB audit/sprint-20261208/gemma_audio_timing.py
python3 -IB audit/sprint-20261208/gemma_audio_timing.py --reuse
taskset -c 2,3 env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/env/dixtral-gpu/bin/python -IB audit/sprint-20261208/gemma_audio_reuse_check.py
.artifacts/env/dicow-independent/bin/python -IB audit/sprint-20261208/verify_gemma_transcripts.py --t4-sources audit/sprint-20261208/gemma-5000/t4-source-verification.json
.artifacts/env/dicow-independent/bin/python -IB audit/sprint-20261208/verify_gemma_transcripts.py
```
