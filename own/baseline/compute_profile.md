# DiCoW 및 ArrayDPS 연산 비용

측정 장비는 NVIDIA GeForce RTX 5080 한 장이다. 초 단위 실측과 미완료 작업에 대한 외삽을 구분했다. 다른 작업이 GPU 잠금을 보유한 대기 시간은 추론 비용에서 제외했다.

20:20 KST까지 ArrayDPS 네 표에서 파형 해시·seed·400단계 실행을 확인한 시행은 208회, 순수 추론시간은 3.0236시간이었다. Table 2에서 A는 77회, B는 106회를 마쳤다. 다섯 번을 모두 끝낸 혼합음은 A 15개, B 21개이고 전체 3,000개다. 평균 추론시간은 시행당 45.77초와 43.59초였다. [환경별 시행·파형 해시](evidence/inputs/arraydps-both-environment-cost.json)

22:10 KST에 Table 2·4·5·7의 완료 시행은 두 환경을 합쳐 212회, 각 시행이 기록한 추론 시간의 합은 3.0655시간이었다. Table 2에서 A 79회는 평균 45.57초, B 108회는 평균 43.48초다. 다섯 시행이 모두 끝난 혼합음은 A 15개, B 21개다. [완료 파일 검산](evidence/inputs/progress-20261127-221028.json)

## Dixtral의 GPU 점유 시간과 대기 시간

20:35 KST에 원음 추론 및 그룹별 채점 영수증을 검산한 Dixtral Table 3의 LibriSpeechMix 단일 화자 결과는 A 1,504/2,620개, B 1,280/2,620개다. 32개 그룹별 실행 기록부터 채점 영수증까지 중앙값은 A 19.13초, B 19.54초였다. 최근 한 번의 GPU 점유 구간에 각각 512개를 322.60초와 316.42초에 처리했다. 이 구간 직전 대기는 각각 3,389.12초와 3,388.61초였다. AMI SDM에서는 A와 B 모두 3개 원음 그룹의 증거를 확인했다. [원음별 영수증을 확인한 그룹 프로파일](evidence/inputs/dixtral-asr-group-cost.json)

## DiCoW v3.3 Turbo

AMI IHM 추정 화자 조건의 독립 실행까지 완료했다. 환경 A와 B는 각각 원음 16개, 화자 요청 74개를 평가했다. Trainer 시간은 A 1,334.10초(0.3706시간), B 1,327.11초(0.3686시간)였고, 그룹별 명령부터 완료 기록까지의 시간 합은 각각 1,393.53초, 1,384.85초였다. [그룹별 로그 해시와 처리 시간](evidence/inputs/dicow-ami-native-runtime.json)

엄격한 PASS를 확보한 AMI SDM 추정 화자 조건에서 독립 설치 B도 16개 회의와 69개 화자 요청을 처리했다. 공식 Trainer 평가시간은 A 1,321.38초(0.3670시간), B 1,297.11초(0.3603시간)였다. B의 그룹별 명령 생성부터 완료 기록까지의 시간 합은 1,347.17초였다. [그룹별 로그와 원음 추론 시간](evidence/inputs/dicow-ami-native-runtime.json)

교정된 AMI IHM 추정 화자 환경 A는 9개 실행 그룹, 37개 신규 원음 배치, 74개 화자 요청을 처리했다. Trainer 실측 합계는 1,334.10초(0.3706시간), 명령 기록부터 점수 영수증까지 각 그룹 경과시간의 합은 1,393.53초다. [그룹별 원음 추론 근거](evidence/inputs/dicow-ami-native-runtime.json)

AMI SDM의 추정 화자 ID를 바로 넘기도록 교정한 환경 A는 16개 회의·69개 화자 요청을 35개 배치로 전부 새로 디코딩했다. 8개 실행 그룹의 공식 Trainer 평가시간 합은 1,321.38초(0.3670시간)이고, 그룹별 명령 기록부터 점수 영수증까지의 합은 1,379.13초였다. 교정된 전체 tcpWER는 18.58136%다. [그룹별 원시 시간과 provenance](evidence/inputs/dicow-ami-native-runtime.json)

공식 배치 순서의 LibriSpeechMix 단일 화자 연속 672개에서 32요청 단위 완료 파일, score 해시, 실행 시각을 읽었다. 이전 출력에서 복구한 그룹은 시간 표본에서 제외했다. 아래 처리량은 LibriSpeechMix 단일 화자에서 측정한 값이다.

| CTC 구현 | 시간 측정 그룹 | 32요청 중앙값 (s) | 초/요청 | 요청/시간 | 잔여 요청에 외삽한 시간 |
|---|---:|---:|---:|---:|---:|
| ts-asr-compact-ctc | 13 | 190.78 | 5.962 | 603.8 | 274.4 h |
| ts-asr-cuda-ctc | 7 | 24.82 | 0.776 | 4,641.2 | 35.7 h |

일곱 혼합음 분할은 원본 혼합음 19,860개, 첫 환경 화자 요청 83,885개다. 두 환경 완료 그룹에서 화자 요청 2,048개를 검증했다. 동일한 두 번째 환경 화자 수를 가정하면 165,722개가 남는다. 측정 그룹의 명령 시작부터 완료까지 합계는 0.883시간이다. 발화 길이·beam 활성도·다화자 batch·GPU 경합이 달라 전체 완료일은 확정할 수 없다. [조건별 기록](evidence/inputs/dicow-cost-1033-followup.json)

후속 집계에서는 첫 환경의 단일 화자 736개까지 확인했다. 일곱 분할과 두 환경에서 완성된 화자 요청은 총 2,368개이고 165,402개가 남았다. CUDA 단일 화자 A의 9개 그룹 중앙값은 32요청당 23.64초로, 이를 전 조건에 단순 외삽하면 33.94시간이다. 같은 원본 분할의 독립 환경 CUDA 288요청은 평균 0.673초/요청, Libri2Mix noisy 두 화자 A의 CUDA 448요청은 0.498초/요청이었다. 각 분할에서 실제로 끝낸 그룹의 로딩·추론·채점 시간 합은 1.354시간이다. 3화자 및 긴 회의의 처리량은 이 두 값으로 확정할 수 없다. [환경·데이터·mask별 실측](evidence/inputs/dicow-cost-postboot-736.json)

고정 원음 대조에서 AMI는 14.5581→6.5601초, LibriSpeechMix는 14.2516→4.9762초였다. 실데이터 CTC 상태와 최종 출력·점수의 동등성을 확인했다. CUDA 재귀 구현의 최대 할당 메모리는 두 대조에서 각각 5.22 GiB, 5.21 GiB였다. [출력 동등성](evidence/inputs/dicow-cuda-ctc-raw-pilots.json)

환경 A의 단일 화자 768요청까지 보존한 시점에 7개 분할 두 환경의 완료 요청은 2,528개, 남은 요청은 165,242개였다. 같은 환경의 CUDA CTC 10그룹에서 32요청당 중앙값은 22.28초였다. 이 단일 화자 속도만 적용한 외삽은 31.96시간이다. [분할·설치별 완료 기록](evidence/inputs/dicow-cost-postboot-768.json)

## ArrayDPS

19:17 KST에 Table 2·4·5·7의 양쪽 설치에서 원음 manifest, 400단계, seed, 실행 환경과 출력 파형을 대조했다. 완료 시행은 206회, 기록된 순수 추론시간 합은 3.0020시간이다. Table 2의 A는 76회로 15개 혼합음의 다섯 시행을 마쳤고 평균 45.86초/시행이었다. B는 105회로 21개 혼합음의 다섯 시행을 마쳤고 평균 43.64초/시행이었다. 아래의 198회 집계는 이전 측정 시점의 기록이다. [시행별 기록](evidence/inputs/arraydps-both-environment-cost.json)

RSL2019 두 디코더의 전체 원본 읽기가 끝난 다음, 별도 메타데이터 작업이 이미 지난 tar 위치를 공개 원본과 대조했다. 이 위치 앞에서 끝나는 전용 임시 다운로드 조각 290개의 SHA-256을 확인하고 2,432,696,320바이트를 회수했다. 회수 전후 파일시스템 여유는 786,997,248→3,219,656,704바이트였다. ArrayDPS 네 표의 잔여 출력 예측량 약 45.19 GB에는 여전히 미달한다. [배포 원본과 조각별 해시](evidence/inputs/phase-rsl-disk-prefix-plan.json) · [회수량 실측](evidence/inputs/phase-rsl-disk-prefix-released.json)

시행 하나는 원음의 400 diffusion step이다. 공식 Table 2/4/5/7에서 혼합음별 지표는 다섯 시행이 필요하다. 아래 시간은 실제 완료한 시행의 inference_seconds와 파형 해시를 확인한 값이다.

| 표 | 환경 | 완료 시행 | 다섯 시행 완료 혼합음 | 초/시행 평균 | 혼합음/시간 환산 | 관측 시간 (h) | 최대 할당 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 | primary | 72 | 14 | 46.26 | 15.56 | 0.925 | 2372.7 |
| 2 | independent | 101 | 20 | 43.83 | 16.43 | 1.230 | 2372.7 |
| 4 | primary | 11 | 2 | 91.26 | 7.89 | 0.279 | 2360.2 |
| 4 | independent | 1 | 0 | 39.07 | 18.43 | 0.011 | 2360.2 |
| 5 | primary | 7 | 1 | 119.00 | 6.05 | 0.231 | 2367.1 |
| 7 | primary | 6 | 1 | 143.98 | 5.00 | 0.240 | 2779.6 |

두 환경에서 198회, 추론 시간 합계 2.916시간을 확인했다. 네 표의 60,000회 첫 실행을 초기 녹음과 후속 녹음의 관측률로 각각 외삽하면 950–2,212시간이다. 전체 frame 수로 보정한 시나리오는 1,167시간이며 두 환경의 동일 처리량을 가정하면 약 2,335시간이다. 표본이 앞쪽 녹음에 집중되어 있고, 저장·로딩·채점·GPU 대기는 포함되지 않는다. [양쪽 시행별 SHA-256 및 시간](evidence/inputs/arraydps-both-environment-cost.json) · [길이에 따른 추정](evidence/inputs/arraydps-cost-1033-followup.json)

독립 환경의 seed는 사전에 정의한 별도 범위다. 같은 입력·같은 seed의 파형 대조와 stochastic 다섯 시행의 집계는 별도 증거로 관리한다. Table 4 환경 B의 첫 원음 35,269프레임에 seed 1200200000을 적용한 완전한 신규 시행에서 CUDA 이벤트 401개를 기록했다. 400개 간격의 합은 38.414초, host 합은 38.416초, 추론 전체는 39.070초다. 단계 0은 1,235.67 ms이고, 1–99, 100–199, 200–398의 중앙값은 각각 101.26, 105.82, 80.46 ms였다. 마지막 단일 보정 없는 단계는 44.17 ms였다. 39개 1초 관측에서 보드 사용률은 0–91%, 보드 메모리는 2,311–3,195 MiB였다. CUDA 이벤트 간격에는 stream idle 시간이 포함된다. 장치 전체 사용률과 실행별 메모리를 구별한다. [계측 코드](recipes/arraydps_step_timing.py) · [공식과 동일 seed 대조](evidence/inputs/arraydps-original-runtime-comparison.json)

완료된 198개 시행의 실제 NPZ 크기와 각 표의 전체 원음 프레임 수로 보존 공간을 계산했다. 네 표를 두 설치에서 모두 끝낼 때 예측 파형만 앞으로 약 45.19 GB가 필요하다. 측정 당시 같은 파일시스템의 일반 사용자 여유는 0.89 GB였다. 2·3화자 파형을 ZIP-LZMA로 무손실 왕복한 대조에서는 263,829→259,466바이트, 503,769→496,423바이트였다. 이 두 건의 절감으로는 공간 격차를 해소할 수 없다. [표별 실측 압축률과 남은 파형 저장량](evidence/inputs/arraydps-residual-storage-projection.json)

## 재부팅 이후 실측 GPU 사용률

| 실행 환경 | 1초 간격 관측 건수 | 보드 사용률 범위 | 프로세스 VRAM 범위 (MiB) | 동시 compute context |
|---|---:|---:|---:|---:|
| dicow-independent | 14 | 1–78% | 3140–7668 | 1–1 |
| dicow-paper | 96 | 1–96% | 20–7830 | 1–1 |
| arraydps-gpu | 39 | 1–92% | 2188–2800 | 1–1 |
| arraydps-independent | 38 | 7–92% | 2188–2798 | 1–1 |

PID의 Python 실행 파일과 GPU UUID를 대조했다. 한 실행의 시작·종료를 포함하는 표본이므로 표의 범위에서 장시간 평균을 추정하지 않았다. [UTC별 원시 표본](evidence/inputs/gpu-telemetry-after-reboot.json)

## 혼합음 STFT 중복 연산의 검증

ArrayDPS의 FCP는 같은 고정 관측 혼합음의 복소 STFT와 inverse power를 여러 gradient 호출에서 다시 계산한다. 공식 FCP 파일의 Git blob과 작업 복사본을 대조하고, 후보 패치는 격리한 복사본에만 적용했다. MERL의 첫 2화자 원음 35,269프레임과 첫 3화자 원음 44,920프레임에서 실제 평가의 512/64 FFT·hop, 과거 13탭, 정규화 0.002를 사용했다. 초기 필터 계산, 고정 필터 사용, 필터 재추정 세 단계에서 STFT 호출이 각각의 원음당 6→4회, inverse power가 2→1회가 됐다. CPU에서 두 필터 모드의 복소 필터·채널별 출력·전체 채널 gradient·참조 채널 gradient 16개가 비트 단위로 일치했다. CPU 대조 뒤 CUDA 중간값과 400단계 종단 출력을 아래와 같이 검증했다. [전체 파형별 결과](evidence/inputs/arraydps-mixture-stft-cache-cpu.json) · [후보 패치](patches/arraydps-fcp-prepared-mixture.patch)

기본 CUDA 설정에서 후보 패치가 공식 FCP의 비트 일치 검사를 통과하지 못했다. 2·3화자 CPU 대조에서는 입력 STFT·inverse power·초기 필터를 포함해 22개의 중간값과 출력이 원본 반복 및 후보 양쪽 모두 같았다. 정식 400단계 실행은 기존 FCP를 계속 사용한다. [CPU의 단계별 수치와 해시](evidence/inputs/arraydps-mixture-stft-cache-cpu-trace-default.json) · [CUDA 실패 원본 로그](.artifacts/logs/arraydps-fcp-static-observation-cuda.log)

CUDA에서 FCP의 STFT, inverse power, 추정 필터와 재구성한 신호를 단계별로 비교했다. 기본 설정의 첫 차이는 gradient에서 나타났다. 수정하지 않은 함수끼리의 반복에서도 gradient가 달랐다. 2·3화자의 모든 gradient 중 최대 절대 차이는 원본 반복에서 각각을 합쳐 2.38×10⁻⁷, 캐시 후보와의 비교에서 4.77×10⁻⁷였다. 같은 입력에서 결정적 CUDA 알고리즘과 cuBLAS workspace를 고정하면 두 비교 모두 총 22개 중간값·출력이 비트 단위로 일치했다. 이 대조의 범위는 FCP 계산이며 전체 400단계의 실행 시간과 동등성은 별도로 검사한다. [기본 설정](evidence/inputs/arraydps-mixture-stft-cache-cuda-trace-default.json) · [결정적 진단 설정](evidence/inputs/arraydps-mixture-stft-cache-cuda-trace-deterministic.json)

결정적 CUDA 설정을 고정한 Table 2의 다섯 번째 혼합음에서 공식 원본과 고정 관측 캐시 후보를 400단계 끝까지 대조했다. seed 200400020, 44,898프레임에서 두 화자의 89,796개 파형 값이 모두 일치했고 재구성 SNR도 양쪽 25.374262 dB였다. 같은 측정 범위에서 추론은 원본 45.237초, 후보 41.077초였다. 고정 혼합음 준비 횟수는 801번의 FCP 호출에서 패딩이 다른 두 입력에 한 번씩이었다. 이 기록은 결정적 설정의 한 원음에 해당한다. 공식 기본 CUDA와 전체 표의 처리량 추정에는 기존 원본 시행을 사용한다. [원본·후보 파형 해시 및 시간](evidence/inputs/arraydps-same-seed-cached-full-trial-deterministic.json)

## Dixtral NSF-QA 메모리 배치

Dixtral Table 3의 LibriSpeechMix 단일 화자 ASR에서 A 480개(15묶음), B 256개(8묶음)의 원래 추론·채점 영수증을 다시 검증했다. 원음 32개 묶음의 runtime 기록부터 채점 결과까지 중앙값은 각각 24.49초, 24.26초다. 같은 처리율이면 나머지 2,140개와 2,364개에 각각 약 0.44시간, 0.49시간이 걸린다. 이 외삽은 다른 작업의 GPU 점유·대기와 다음 프로세스가 runtime 기록을 남기기 전의 준비시간을 제외한다. 이전에는 매 32개마다 GPU 대기열에 재진입했다. 단일 화자 분할에서 동일한 공식 명령을 연속 수행하고 16묶음이나 360초에 도달한 묶음 끝에서 장치를 반납하도록 바꿨다. 두 감독 프로세스가 GPU를 기다리고 자식 추론이 없는 상태에서 전환했고 완료한 23개 묶음의 해시가 보존됐다. [설치별 실측](evidence/inputs/dixtral-asr-group-cost.json) · [인수 시점과 이전 영수증](evidence/inputs/dixtral-asr-lease-handoff.json)

같은 64문항을 공식 4문항 배치 16개로 처리했다. 전체 디코더까지 순차 이동한 A에서 1,101.95초, 디코더를 GPU에 두고 음향 인코더 블록만 이동한 B에서 149.01초가 걸렸다. 1시간 환산 처리량은 각각 209.1문항과 1,546.2문항이다. 토큰·label 및 답변이 모두 같았으며 19,512문항 전체에는 길이와 질문 유형이 다른 배치가 포함된다. [실측·출력 대조](evidence/inputs/dixtral-resident-capacity-1216.json)

ArrayDPS Table 4의 35,269프레임 원음에서 GPU 시간표를 그대로 두고 400번의 분기 조건만 미리 읽는 패치를 격리 시험했다. CPU·GPU에서 400개 분기와 noise 호출 위치가 같았다. 실제 같은 seed의 전체 실행은 39.070→38.039초, 400개 CUDA 구간의 합은 38.414→36.894초였지만 출력 70,538개가 모두 달랐고 최대 절대 차이는 0.081086이었다. 첫 채널 재구성 SNR은 27.7992→27.5751 dB였다. 사전 파형 동등성 기준을 충족하지 못해 전체 평가에는 적용하지 않았다. 이 단일 쌍으로 실행 시간 변화의 일반성이나 수치 차이의 원인을 확정할 수 없다. [패치](patches/arraydps-host-schedule.patch) · [분기 검산](evidence/inputs/arraydps-host-schedule-cpu.json) · [400단계 파형·SNR·시간](evidence/inputs/arraydps-host-schedule-cuda.json)

DiCoW AMI SDM 16회에서 환경 A의 native Trainer가 기록한 평가시간 합계는 정답 구간 63개 화자 요청에서 1,652.1229초(0.459시간), DiariZen 구간 68개 요청에서 2,262.1852초(0.628시간)였다. 환경 B의 정답 구간 32배치는 모두 새로 추론해 1,261.4317초(0.350시간), DiariZen 구간은 1,368.0311초(0.380시간)가 걸렸다. 두 조건 모두 같은 조건의 환경 A와 전사 16개가 일치했다. 정답 구간의 마지막 그룹은 원음 14회에 대해 28개 배치 모두 새로 추론해 1,097.3761초가 걸렸다. 그룹을 복구한 시각과 최초 명령 파일 시각의 차이는 실행시간을 과대평가할 수 있다. 이 수치는 각 native 평가 호출에서 기록한 시간이며 GPU 대기열을 제외한다. [진입점·로그·배치별 소요 시간](evidence/inputs/dicow-ami-native-runtime.json)

기존 평가 Git 이력의 실행 목록과 증거 묶음 네 경로에서 중복 저장된 blob 208개를 15개 pack에 보관했다. 각 blob의 원래 내용과 새 pack만 있는 저장소의 내용을 SHA-256으로 비교하고, 표준 저장소에서 같은 내용이 읽히는 것도 다시 확인했다. 물리 저장량은 1,940,193,606바이트에서 1,584,262,450바이트로 줄어 355,931,156바이트를 확보했다. 기준 커밋 두 개와 현재 HEAD의 Git 연결성 검사도 통과했다. [208개 내용 해시 및 pack 기록](evidence/inputs/baseline-git-storage.json)

PhaseCoder의 두 RSL2019 실행이 약 13.2GB 지점까지 읽은 시점에 임시 메모리 파일시스템에서 이미 소비한 8MiB 블록 320개의 해시를 재검산해 2.5GiB를 회수했다. 이후 새 입력 23개 블록(184MiB)이 같은 캐시에 기록됐다. 원본 배포처의 바이트 범위와 로컬 블록의 접두부 65,536바이트도 일치했다. 이 수치는 임시 메모리 캐시의 사용량 변화이며 디스크 여유 공간이나 추론 처리량 증가분은 별도다. [배포처 대조, 두 읽기 위치, 회수 목록](evidence/inputs/phase-rsl-range-cache-recycling.json)

## Dixtral 소형 원음 비교의 CPU 메모리와 소요 시간

공식 CPU 로더는 먼저 FP32로 가중치를 읽고 BF16 평가를 준비한다. 2화자 원음 비교에서 18 GiB·스왑 0으로 격리한 초기 시도는 서비스 cgroup에서 메모리 부족으로 종료됐다. 공식 가중치 두 파일의 1,026개 텐서가 모두 BF16임을 확인한 뒤, 같은 평가 정밀도로 직접 읽는 진단 경로를 추가했다. CPU 연산 정밀도 패치는 기준 실행과 같고 공식 GPU 평가에는 적용되지 않는다. 2화자 예시에서 현재 마스크의 native 평가 시간은 67.1283초, 과거 마스크는 71.9824초였다. 3화자 예시는 각각 99.2169초와 103.2653초였다. 현재 마스크를 사용한 새 실행은 기존 CPU 결과와 두 예시 모두 전사 파일과 오류 성분이 일치했다. [2화자 실행 시간과 로그 해시](evidence/inputs/dixtral-lsmix-2-mask-decoding.json) · [3화자](evidence/inputs/dixtral-lsmix-3-mask-decoding.json) · [초기 자원 제한 결과](.artifacts/outputs/dixtral-mask-history-control/lsmix-2-cpu/service-result.txt)

Dixtral 단일 화자 2,620개 전체에서 PyTorch 2.8.0 A와 B가 각각 완료한 82개 그룹의 공식 Trainer `test_reference_runtime` 합계는 795.32초와 785.49초였다. 원음 하나당 각각 0.304초와 0.300초이며 모델을 다시 여는 시간과 다른 모델의 GPU 대기는 제외한다. 두 환경의 실제 cpWER는 모두 2.159425%였다. [전체 분할의 두 원음 실행](evidence/inputs/dixtral-lsmix1-references-2620.json)

RSL2019 원본의 양쪽 읽기와 메타데이터 검사가 끝난 뒤 전용 다운로드 캐시에 남은 중복 조각의 해시와 원격 배포처 바이트 범위를 대조했다. 영구 디스크에서 17개 조각 142,606,336바이트, 임시 메모리 파일시스템에서 86개 조각 716,615,685바이트를 회수했다. 직후 영구 디스크 여유는 2,949,558,272바이트였다. [조각별 검사](evidence/inputs/phase-rsl-completed-cache-plan.json) · [실측 회수량](evidence/inputs/phase-rsl-completed-cache-released.json)

MOSS Podcast 11번 2,827.48초 원음의 SGLang 대조는 서버 준비 18.03초, 요청 146.61초가 걸렸다. 한 요청에서 16,384토큰이 생성됐고 마지막 토큰은 EOS였다. [원 요청 시간과 종료 원인](evidence/inputs/moss-podcast11-native-serving-coverage.json)

11월 28일 Dixtral의 저자 지정 PyTorch 2.10 설치에서 LibriSpeechMix 단일 화자 원음 512개(32개씩 16그룹)를 처리하는 데 A 308.80초, B 304.89초가 걸렸다. GPU를 배정받기 전 대기는 각각 2,454.69초, 2,149.82초였다. 같은 구간의 A/B 전사가 모두 일치했다. ArrayDPS Table 5의 원음 35,269프레임에서 400단계 중 첫 단계의 CPU 연산 기록을 켰을 때와 껐을 때 predictor·corrector의 텐서와 RNG 상태 해시가 같았다. 00:34 기준 네 표의 완료 시행은 218회, 순수 추론 합계 3.1288시간이다. [Dixtral A 실행 시간](.artifacts/outputs/dixtral-asr-torch210-lsmix-1-primary/gpu-lease.jsonl) · [B 실행 시간](.artifacts/outputs/dixtral-asr-torch210-lsmix-1-independent/gpu-lease.jsonl) · [ArrayDPS 첫 단계 검산](evidence/inputs/arraydps-profiler-cpu-control.json) · [완료 시행](evidence/inputs/progress-20261128-003430.json)

## ArrayDPS Table 5의 400단계 실행 계측

환경 B에서 원음 0000(35,269프레임, 8 kHz, 3마이크, 2화자)에 공식 400단계 분리를 한 번 실행했다. 첫 시행의 seed는 1200300000이다. 추론에 48.0454초가 걸렸고 PyTorch 최대 할당은 2,367.05 MiB였다. 보드 전체 사용률을 1초 간격으로 48회 관측한 중앙값은 85%였다. 0·100·200·399단계에서 호스트 연산자를 기록했다. 각각 CUDA 커널 실행 요청은 7,813·7,921·5,469·2,740회, 스트림 동기화 호출은 5·7·7·6회였다. 나머지 396단계에서 GPU 스트림 경계 간 경과시간의 중앙값은 97.96 ms였다. 이 시간에는 스트림 대기도 포함된다. 파형과 seed가 일치하는 CPU 첫 단계에서는 계측 전후 predictor/corrector 출력과 난수 상태가 같았다. 단일 시행이므로 3,000개 분할의 점수와 최적화에 따른 속도 향상은 미측정이다. [분리 실행·계측 파일 해시](evidence/inputs/arraydps-both-environment-cost.json) · [계측 대조](evidence/inputs/arraydps-profiler-cpu-control.json)

같은 시점에 Dixtral의 저자 지정 PyTorch 2.10 CUDA 환경 A/B에서 각각 완료한 LibriSpeechMix 1화자 1,024건을 배포 정답과 대조했다. 1,024쌍의 전사 파일이 모두 같았고, 두 환경 모두 21,545단어에서 355개 오류를 기록했다. 전체 분할은 2,620건이다. [원음·전사·채점 검증](evidence/inputs/dixtral-torch210-lsmix1-references-1024.json)
