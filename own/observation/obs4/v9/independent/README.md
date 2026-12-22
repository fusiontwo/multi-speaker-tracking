# OBS4 V9 독립 평가 검산

2026-12-18 KST. OBS4의 원래 평가기와 데이터 생성 함수를 불러오지 않고 로컬 파일 및 저장된 Nemotron 예측으로 재계산했다. 새 평가군은 공식 NOTSOFAR train 9개와 dev 4개다. [Nemotron 모델 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization#training-datasets)에 두 공식 분할의 강제 정렬 데이터가 학습 자료로 명시됐다. 과거 own/proposal의 E12 DiariZen 예측도 13개 전부에 존재한다. 백본에 대해 독립적인 벤치마크라고 주장할 수 없다.

## 분할과 파일

- 공식 데이터의 로컬 보충 경로에서 13회의 91개 WAV와 JSON 39개의 바이트를 기존 acquisition inventory의 LFS SHA-256 및 Git blob SHA-1과 직접 대조했다. 입력을 전부 PCM16으로 복호했고 모두 16 kHz 모노다. 같은 회의 내 7개 파일은 길이와 metadata 길이가 일치한다. 정수 양끝 클리핑은 검출되지 않았다. 개별 close-talk 경로가 주석에 있지만 59개 회의별 참조 파일은 해당 폴더에 없다. 약한 수신 화자 전력 GT를 만들 수 없다.
- OBS4 초기 분할, stress와 AliMeeting manifest의 18,684개 파일과 경로·파일 해시·회의 ID·화자 문자열·방·정답 및 NOTSOFAR 전사 시간과 텍스트 전체가 겹치지 않았다. 동일 표본 길이의 원본도 없었다. N01과 N11은 별도 재생 진단이므로 이 파일 수에 포함하지 않았다. 일부 내용의 복제, 리샘플링, 전역 화자 동일성까지 확인한 검사는 아니다.
- v9/configs의 SHA-256 및 train 75개, dev 4개, test 13개 회의가 회의·방·별칭·파일 해시·전사 내용에서 서로 분리됨을 확인했다. 확장 훈련은 실제 사용 구간을 따로 집계해야 한다. 평가에 있는 ParticipantAliases 문자열은 13개, 회의별 참여 쌍은 59개다. 자연인 실명과 매핑이 없다. 이 평가군 안에서 공식 train과 dev가 별칭 6개를 공유하므로 둘을 독립 반복 실험으로 간주할 수 없다. 7개 방별 민감도도 보고하고 회의별 paired CI를 탐색적으로 해석한다.

## 신호와 채점

[Microsoft 마이크 모델](https://github.com/microsoft/NOTSOFAR1-Challenge/blob/6f58e08b008f7530ba4141f0aeb02447c70b6fd7/utils/mic_array_model.py)의 좌표는 잠정값이다. 채널 0은 중심이며 1–6은 반경 42.5 mm의 평면 육각형이다. devices.json의 파일 순서와 일치한다. 절대 방향·화자 위치 정답은 없다.

회의마다 같은 간격으로 2초 창 12개를 선택해 주파수별 GCC-PHAT를 적용하고 ±64 sample의 최대 절댓값 지연을 구했다. 외곽 채널 × 중심 채널 켤레 방향에서 지연은 −5…−1 sample이었다. 정반대 두 외곽 채널의 지연 평균은 train·dev·test 모두 중앙값 −3 sample이었다. 정확히 −3인 비율은 각각 84.22%, 79.86%, 89.32%였다. 기하상 중심과 외곽의 직접파 전파 차이는 음속 343 m/s에서 최대 약 1.98 sample이다. 공통 지연이나 기기 처리의 영향이 의심되며 원인을 확정할 수 없다. 동기 길이만으로 무편차를 가정하지 않는다. 후속 보정 대조는 train으로만 고정하고 외곽을 3 sample 늦춰 과거만 이용할 수 있다. 관측 결과가 나온 뒤 바꾼 모델은 새 독립군이 필요하다.

전체 4,787.521625초, 전사 2,385구간에서 10 ms 중앙을 정수 μs로 평가했다. 참조 시간 5,014.43 화자초, 중첩 612.22초, 중첩 사건 971개, 삼중 이상 73.66초다. 음성 범위 밖 주석 및 부동소수점 경계 판정 차이는 없었다. 원본 전체에서 뽑은 **중앙 24초씩**은 총 312초이며 참조 시간 318.86 화자초, 중첩 31.61초 54사건, 삼중 이상 3.73초다. 활성 42개 화자·회의 쌍 중 28개가 구간 내 10초 미만이다. 이 수치로 회의 전체 저활동 여부를 분류할 수 없다.

13개 crop 캐시의 원본 posterior를 0.5 이상으로 이진화한 후 각 회의 구간에서 최대 일치시간 Hungarian, collar 0, 중첩 포함으로 직접 계산한 DER은 5,561/31,886 = 17.4403%다. 같은 출력을 주석의 word_timing 합집합으로 재채점하면 중첩 26.92초, DER 4,886/30,263 = 16.1451%다. 1,623 화자·프레임이 전사 구간에만 존재했다. 이 자료는 사후 민감도 분석이며 NVIDIA의 강제 정렬 정답과 동일하다고 볼 수 없다. word_sensitivity.csv의 full 행은 참조 통계만 제공하며 crop_err 열은 사용하지 않는다.

## 재현

obs4에서 실행한다. CPU 하나를 사용하며 재실행 시 v9/independent의 검산표만 갱신한다.

```bash
export THREADS=1
source env.sh
taskset -c 0 python v9/independent/audit.py
taskset -c 0 python v9/independent/crosscheck.py
taskset -c 0 python v9/independent/words.py
```

audio.csv와 meetings.csv는 파일 및 전체 주석, window.csv는 구간 통계, delay.csv는 창별 지연, word_sensitivity.csv는 참조 민감도다. frozen.json은 평가자 검산용 기록이다. 추론 입력으로 제공하지 않는다.
