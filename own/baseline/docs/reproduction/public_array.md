# 공개 다채널 음성의 채널 선택 평가기

같은 녹음에서 사용하는 마이크만 바꾸었을 때 어느 화자의 어떤 단어를 되찾거나 잃는지 측정한다. 입력은 동기화된 16 kHz 다채널 영어 발화, 화자 ID, 발화 경계 및 참조 전사다. 채널 순서와 화자 ID의 의미는 같은 데이터셋 안에서 일관되어야 한다. 이 실험에는 LibriCSS의 원 발화 경계와 화자가 주어졌다. 회의 전체에서 화자·경계를 자동 추정하는 성능은 측정 범위 밖이다. [실행 코드](../../evaluation/public_array.py) · [LibriCSS 공개 자료](https://github.com/chenzhuo1011/libri_css)

## 비교 조건

- **Full-channel**은 7개 마이크 전부를 사용한다.
- **Best Fixed Subset**은 개발 발화 전체의 총 단어 오류가 최소인 2개 마이크를 고른다. 21개 조합을 평가해 확정한 0부터 세는 채널 번호는 (1, 5)였다. 시험 중에는 이 쌍으로만 추론한다. 동점이면 작은 채널 튜플을 선택한다.
- **Dynamic Oracle**은 발화별로 같은 21개 쌍의 파형과 전사를 모두 산출하고 참조 전사에 대한 오류가 가장 적은 쌍을 고른다. 정답 접근은 이 선택과 사후 채점에 한정된다. 배치 가능한 선택기와 비교할 때는 동일한 2채널 후보군에 대한 상한으로 해석한다.

각 후보는 첫 선택 마이크를 기준으로 GCC-PHAT 시간차를 추정하고 정수 샘플 단위로 정렬해 평균한다. 이 배열의 탐색 범위는 ±12샘플이다. 파형 끝은 0으로 연장하고 동일한 PCM16 변환과 Vosk 영어 0.15 모델을 적용한다. 개발·시험 간 세션, 그룹, 원본 발화 ID 및 WAV 해시의 중복을 검사한다. 원본 발화가 같아도 연주 조건이 다르면 WAV 해시가 달라질 수 있다. [백엔드와 전체 모델 파일 해시](../../configs/public_array_backend.json) · [공식 가중치 배포](https://alphacephei.com/vosk/models) · [알려진 시간차와 채점 회귀 테스트](../../tests/test_public_array.py)

## 실측

등록 패널은 6개 중첩 조건별 session0과 session1에서 최초 2발화씩 선택했다. 개발 12발화·169단어로 채널을 고르고 시험 12발화·10화자·299단어·96.210초로 평가했다. 별도 파이썬 환경에서 발화와 후보 실행 순서를 뒤집었을 때 516개 후보의 지연·PCM 해시·전사가 모두 일치했다. 세 정책을 독립 프로세스에서 실행한 시험 276개 디코딩도 원 출력과 일치했다. 동일한 워크스테이션에서 측정했다. [등록된 입력](../../results/public_array_eval/libricss_panel.json) · [환경별 설치 경로](../../results/public_array_eval/environments.json) · [Kaldi 독립 검산·화자별 실측 비용](../../results/public_array_eval/verified.json)

| 정책 | 단어 오류 / WER | Recovery / Damage | 삽입·삭제·대치 | 실측 후보 수 | 실제 wall / CPU 초 | RTF |
|---|---:|---:|---:|---:|---:|---:|
| Full-channel | 116 / 38.796% | 0 / 0 | 15·31·70 | 12 | 18.03 / 17.98 | 0.187 |
| Best Fixed Subset | 113 / 37.793% | 5 / 2 | 15·29·69 | 12 | 21.26 / 21.21 | 0.221 |
| Dynamic Oracle | 101 / 33.779% | 12 / 3 | 9·33·59 | 252 | 362.39 / 353.53 | 3.767 |

Recovery는 Full에서 빠지거나 틀린 참조 위치 중 새로 맞힌 수다. Damage는 Full에서 맞힌 참조 위치 중 새로 틀린 수다. 각 비율의 분모는 패널에서 101, 198이며 화자별 기회가 0인 비율은 null이다. 삽입은 별도로 WER에 포함한다. 동점 단어 정렬에 민감한 값은 채점기 이름과 함께 사용한다. 고정한 RapidFuzz 3.14.6에서 Oracle Recovery는 12, 독립 Kaldi align-text에서 11이었다. 양쪽에서 Oracle Damage는 3, 오류는 101이었다. [10화자 × 3정책의 WER·Recovery·Damage·실제 비용 CSV](../../results/public_array_eval/by_speaker.csv) · [독립 정렬](../../results/public_array_eval/native_verification.log)

비용은 개별 CPU 정책 프로세스에서 WAV 해시 확인·입력·공간 처리·ASR·Oracle 선택을 포함해 벽시계와 프로세스 CPU로 실측했다. RTF는 모델 로드 이후의 벽시계 시간을 원 발화 길이로 나눈 값이다. 모델 로드, 프로세스 최대 RSS 및 개발 탐색 281.14초는 별도로 기록했다. 2채널이 이 패널에서 반드시 빨라지지는 않았다. [Full](../../results/public_array_eval/isolated_full/timing.json) · [Fixed](../../results/public_array_eval/isolated_fixed/timing.json) · [Oracle](../../results/public_array_eval/isolated_oracle/timing.json) · [개발 후보별 오류](../../results/public_array_eval/forward/development_selection.json)

전체 release 명단도 만들었다. session0과 시험에서 재생한 원 LibriSpeech 발화 430종이 겹쳐, 해당 개발 행 465개를 제외했다. 개발 79발화·6회의와 시험 **4,479발화·54회의**를 원음·주석 해시로 고정했다. 전체 명단의 세 정책 점수는 미측정이다. 이 작은 패널의 순위나 숫자를 전체 LibriCSS 결과로 인용할 수 없다. [전체 명단 집계](../../results/public_array_eval/full_roster.json) · [압축 명단](../../results/public_array_eval/libricss_complete_test.json.gz)

## 실행

저장소의 baseline 디렉터리에서 실행한다. 별도 호스트에서 녹음 경로가 바뀌면 원 release의 sessions.jsonl에서 명단을 재생성한다. 아래 OUT은 새 디렉터리여야 한다. 두 환경에 같은 버전을 설치하고 공식 아카이브 SHA-256을 백엔드 설정과 대조한다.

```bash
python3.11 -m venv /tmp/array-forward
python3.11 -m venv /tmp/array-reverse
for envdir in /tmp/array-forward /tmp/array-reverse; do
    "$envdir/bin/python" -m pip install vosk==0.3.45 rapidfuzz==3.14.6 numpy==2.4.6 scipy==1.17.1 soundfile==0.14.0
done
PLAN=results/public_array_eval/libricss_panel.json
MODEL=.runtime/public_array_assets/vosk-model-small-en-us-0.15
OUT=$(mktemp -d)
A=/tmp/array-forward/bin/python
B=/tmp/array-reverse/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$A" -m evaluation.public_array "$PLAN" "$MODEL" "$OUT/forward"
"$B" -m evaluation.public_array "$PLAN" "$MODEL" "$OUT/reverse" --reverse
"$A" -m evaluation.public_array "$PLAN" "$MODEL" "$OUT/isolated_full" --policy-only full
"$A" -m evaluation.public_array "$PLAN" "$MODEL" "$OUT/isolated_fixed" --policy-only fixed --calibration "$OUT/forward"
"$A" -m evaluation.public_array "$PLAN" "$MODEL" "$OUT/isolated_oracle" --policy-only oracle
"$A" -m scripts.verify_public_array "$OUT" "$PLAN" .runtime/audit16_kaldi_gpu/bin/align-text "$OUT/verified.json" --speaker-csv "$OUT/by_speaker.csv"
```

전체 명단 재생성은 다음과 같다. 다른 공개 영어 배열도 같은 스키마에서 채널 수, 고정 부분집합 크기(1개부터), 지연 한계, 발화 경계와 주석을 먼저 등록해 사용할 수 있다. 현재 실제 파형 검증을 끝낸 데이터셋은 LibriCSS다.

```bash
python -m scripts.prepare_public_array_panel results/manifests/sessions.jsonl /tmp/libricss-complete.json --entire-release
```
