# Nemotron과 PhaseCoder 재현 기록 · 2026-12-12

## 평가 음원과 저자 명단

Ivan이 보내 준 두 JSONL 파일을 원본 바이트 그대로 보관했다. 경로를 로컬 파일에 연결하면서 원본 순서, 녹음 ID, offset, duration과 화자 수를 유지했다. [원본 manifest](manifests/) · [녹음별 준비 상태](licensed/)

| 평가셋 | 명단 일치 | 명단 길이 합 | 원음 확인 | 참조 RTTM 확인 |
|---|---:|---:|---:|---:|
| DIHARD III Eval, LDC2022S14 | 259/259 | 33.008시간 | 1/259 | 1/259 |
| CALLHOME Part 2, LDC2001S97 Disc 8 | 250/250 | 8.546시간 | 0/250 | 250/250 |

두 manifest의 offset은 모두 0이며 UEM 경로는 없다. CALLHOME 화자 수도 공개 정답과 250개 모두 일치한다. iaab의 공개 RTTM 끝은 46.760초, manifest는 46.410초다. iatf는 각각 63.490초와 33.792초다. 두 파일은 평가 원음을 확보해 시간 기준을 확인할 대상이다. [CALLHOME 대조표](licensed/callhome2/coverage.json)

루트 파일시스템, 별도 NTFS 데이터 볼륨과 프로젝트의 25 GB 백업 아카이브에서 원음을 검색했다. DIHARD 공개 예시 DH_EVAL_0002는 체크섬과 길이 49.3191875초를 확인했다. LDC2001S97 카탈로그의 로컬 예시 SPHERE 파일은 헤더에 switchboard-2로 기록되어 있다. OpenSLR의 SRE2000 정답 압축 파일은 다시 다운로드해 기존 SHA-256과 일치함을 확인했다. 구성물은 RTTM, 화자 수, 구간표와 README다. 두 LDC 배포 페이지와 DIHARD 예시 다운로드 주소는 이 작업 시점에 점검 페이지를 반환했다. DIHARD 주최 측의 대회 라이선스 배포도 종료됐다. [LDC DIHARD](https://catalog.ldc.upenn.edu/LDC2022S14) · [LDC SRE2000](https://catalog.ldc.upenn.edu/LDC2001S97) · [DIHARD 주최 측 FAQ](https://dihardchallenge.github.io/dihard3/faq.html) · [OpenSLR 정답](https://www.openslr.org/10/)

## Nemotron 실행 조건

공식 체크포인트 SHA-256은 `867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d`다. RTX 5080에서 BF16, batch size 32, `max_batch_dur=3000`, encoder compile 비활성, 공식 지연별 파라미터와 기본 후처리를 사용했다. 3000초 하위 배치 상한은 로컬 16 GB GPU 설정이다. 공개 회의셋은 겹침을 포함하고 collar 0초를 사용했다. CALLHOME 목표 조건은 NeMo collar 0.25초다. 0.64초는 모델 카드 추가 조건이며, 나머지 세 지연은 논문 표 1에 있다. [NVIDIA 논문](https://arxiv.org/html/2611.12246v1) · [모델 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization)

저자 지정 NeMo는 `ca3f93a`, 이번 확인 시점의 main은 `7a9b3ff`다. 매 실행에서 실제 불러온 Sortformer 클래스가 선택한 소스 디렉터리에 있는지 확인했다. 두 버전에서 PyTorch 2.12.0+cu132와 하드웨어는 같다. 소스별 의존성에 맞춰 Lightning은 2.4.0과 2.6.6, Lhotse는 2.0.0a6과 2.0.1을 사용했다. [런타임과 소스 검증](runtime.json) · [저자 커밋](https://github.com/NVIDIA-NeMo/Speech/commit/ca3f93a516ff172e32951928aea6f96a977a7600) · [비교 커밋](https://github.com/NVIDIA-NeMo/Speech/commit/7a9b3ffd953fd47e2ed011c036776a2ea9556407)

AliMeeting Near는 헤드셋 60트랙으로 20개 회의를 혼합했다. NOTSOFAR-1 MHM은 379트랙으로 80개 회의를 혼합해 160개 평가 ID에 연결했다. SoX 14.4.2에서 `sox -R -m track1.wav ... mix.wav`로 PCM16을 생성했다. `-R`은 디더의 난수 시드를 반복 가능하게 고정한다. 시간 정렬과 사후 정규화는 적용하지 않았다. 이전 PCM24 산술평균과의 차이는 PCM16의 1 LSB 단위로 전체 RMS가 두 셋 모두 0.500, 최대가 각각 1.332와 1.430이었다. 채널 선택과 출력 파형의 저자 원본 일치 여부는 미확인이다. AMI MHM은 배포판의 Mix-Headset 파형을 사용했다. [트랙·혼합음별 SHA-256 및 파형 차이](headset-inputs.json)

## Nemotron 공개 평가셋의 DER

| 평가 조건 | 녹음 수 | 30.4초 | 1.04초 | 0.32초 | 0.64초(카드) |
|---|---:|---:|---:|---:|---:|
| AliMeeting Test Near | 20 | 6.4 → 6.411 | 6.59 → 6.581 | 7.19 → 7.199 | 6.74 → 6.730 |
| AliMeeting Test Far | 20 | 10.47 → 10.473 | 10.8 → 10.821 | 11.6 → 11.639 | 11.03 → 11.020 |
| AMI Test MHM | 16 | 9.25 → 9.200 | 9.48 → 9.510 | 10.05 → 10.015 | 9.62 → 9.690 |
| AMI Test SDM | 16 | 11.14 → 11.110 | 12.8 → 12.816 | 12.95 → 13.392 | 13.06 → 13.176 |
| NOTSOFAR1 MHM | 160 | 6.77 → 7.030 | 7.7 → 7.730 | 8.65 → 8.640 | 7.99 → 8.017 |
| NOTSOFAR1 SC | 160 | 11.0 → 10.994 | 12.77 → 12.895 | 14.53 → 14.406 | 13.35 → 13.320 |
| DIHARD III | 259 | 12.73 → 미측정 | 13.18 → 미측정 | 13.55 → 미측정 | 13.28 → 미측정 |
| CALLHOME-Part2 | 250 | 9.1 → 미측정 | 10.29 → 미측정 | 11.32 → 미측정 | 10.66 → 미측정 |

각 셀은 원문 DER(%) → 저자 커밋 실측 DER(%)다. 0.64초의 원문값은 모델 카드에서 왔다.
논문에서 측정한 18개 중 18개가 ±0.5%p 이내였다. 절대차 중앙값 0.030%p, 최대 0.442%p.
모델 카드에서 측정한 6개 중 6개가 ±0.5%p 이내였다. 절대차 중앙값 0.028%p, 최대 0.116%p.

각 셀은 원음과 공식 강제 정렬 참조를 사용한 녹음별 RTTM에서 독립 채점했으며, NeMo가 출력한 DER와 소수점 표시 정밀도에서 일치했다. 18개는 수치상 확인한 논문 조건의 수다. 두 헤드셋 혼합음에 대해 저자 측 채널 목록은 미확인이다. [32개 전체 조건](nemotron-conditions.csv)

DIHARD 공개 예시 DH_EVAL_0002 한 개에서 30.4 / 1.04 / 0.32 / 0.64초 DER는 각각 16.042 / 15.769 / 14.436 / 15.156%였다. 이 한 녹음의 결과는 표의 259개 전체 점수에서 제외했다.

### 저자 커밋과 main 비교

| main − 저자 커밋 DER (%p) | 30.4초 | 1.04초 | 0.32초 | 0.64초 |
|---|---:|---:|---:|---:|
| AliMeeting Test Near | 0 | 0 | 0 | 0 |
| AMI Test SDM | 0 | -0.000042 | 0 | -0.000084 |
| NOTSOFAR1 MHM | +0.000088 | +0.000088 | +0.000088 | -0.000118 |

같은 manifest와 체크포인트로 측정한 12쌍의 최대 절대차는 0.000118%p였다. 녹음 ID와 지연의 784개 조합 중 RTTM 772개는 바이트까지 일치했다. NOTSOFAR-1의 MTG_32090은 네 지연 모두 main에서 마지막 발화가 30 ms 길어졌다. 이 회의를 가리키는 두 ID가 전체 오류 시간을 60 ms 늘렸다. 0.64초에서는 MTG_32072에 해당하는 두 ID의 오류가 각각 70 ms 줄어 전체 차이의 부호가 바뀌었다. AMI SDM은 EN2002b의 1.04초·0.64초에서 오류 시간이 각각 10 ms·20 ms 줄었다. [달라진 RTTM 줄과 녹음별 오류 시간](paired-session-differences.json)

NOTSOFAR-1 MHM 30.4초 조건을 두 커밋에서 한 번씩 더 실행했다. 각 커밋의 최초 실행과 반복 실행에서 RTTM이 모두 일치했고 커밋 간 DER 차이 +0.000088%p도 반복됐다. [반복 실행 DER 및 RTTM 검산 해시](nsf-repeat.json)

### 헤드셋 혼합과 배치 상한 대조

NOTSOFAR-1의 MHM·SC 두 조건과 네 지연에서 배치 길이 상한을 3,000초에서 NeMo 기본값 36,000초로 바꿨다. 여덟 쌍 모두 RTTM과 DER가 동일했다. 같은 저자 커밋과 같은 순서·길이·참조에서 30.4초 지연의 헤드셋 입력만 이전 PCM24 혼합음으로 바꾸면 다음과 같다. [혼합음 대조 결과](headset-mix-comparison.csv) · [배치별 결과](nemotron-conditions.csv)

| 평가 조건 | 논문 DER | 이전 PCM24 산술평균 | SoX PCM16 | SoX − 이전 (%p) |
|---|---:|---:|---:|---:|
| AliMeeting Near | 6.40 | 6.4101 | 6.4109 | +0.0009 |
| NOTSOFAR-1 MHM | 6.77 | 6.7573 | 7.0297 | +0.2724 |

NOTSOFAR-1 MHM은 두 배치 상한에서 같은 차이가 나왔다. 이 셋의 30.4초 지연에서는 이전 혼합음이 논문과 0.013%p 차이였다. 저자가 사용한 채널 선택과 인코딩은 확인되지 않아 측정값만으로 저자 혼합 방식을 특정할 수 없다. 대조는 위 추론 명령에 `--previous-mix`를 더해 반복할 수 있다.

## PhaseCoder 표 1

MAE는 방위의 원형 절대오차(도), Acc@10은 절대오차가 10° 이하인 비율이다. 두 수치는 녹음별로 구한 뒤 평균했다. LOCATA는 개발·평가 split을 동일 가중했다. 프로젝트의 수치 일치 기준은 MAE ±1°, Acc@10 ±2%p를 동시에 충족하는 것이다.

| 공개 6M | 논문 MAE / Acc@10 | 모델이 방향을 출력한 창 | 채점한 창 | 실측 − 논문 |
|---|---:|---:|---:|---:|
| RSL Test | 11.63° / 82.31% | **11.15° / 82.13%** | 11,841 | −0.48° / −0.18%p |
| RSL Dev | 4.33° / 95.54% | 4.65° / 97.76% | 183,210 | +0.32° / +2.22%p |
| LOCATA, 가장 가까운 활성 화자 | 7.44° / 86.96% | 3.82° / 92.59% | 74 | −3.62° / +5.63%p |
| LOCATA, 수신 에너지가 가장 큰 활성 화자 추정 | 7.44° / 86.96% | 7.46° / 81.93% | 같은 74 | +0.02° / −5.03%p |

공개 6M의 세 셋 모두 이번에 원음에서 다시 추론했다. RSL Dev 고정 창 208,721개 중 앞선 두 실행과 방향 클래스가 달라진 창은 1개였다. 해당 창에서 이전 상위 두 클래스의 확률 차이는 0.00000017이었다. 녹음별 평균을 소수 둘째 자리까지 표시하면 세 번의 결과가 같다. RSL Test에서 외부 WebRTC 검출과 모델 출력을 함께 요구하면 11,054창에서 10.26° / 83.38%다. Test의 두 지표는 모델의 방향 출력만 요구할 때 수치 기준에 든다. 논문은 발화가 검출된 창이라고 기술하며 검출기와 프레임 명단은 공개 자료에서 확인하지 못했다. [RSL Test 재실행](phase-rsl-test.json) · [RSL Dev 재실행 및 두 선행 실행과 비교](phase-rsl-dev.json) · [PhaseCoder 논문 표 1](https://arxiv.org/html/2601.21124v2#S4)

LOCATA의 활성 522창 중 모델이 방향을 출력한 창은 74개(14.18%)다. §5의 지배적 음원 설명을 검토하기 위해 개별 재생 신호에서 8개 마이크까지의 주파수 응답을 추정하고, 번갈아 분리한 1초 블록에 적용했다. 추정에는 예측 방위를 사용하지 않았다. 이 기준으로 출력 창 74개 중 54개가 10° 이내였고, 522개 전체에서 방향 클래스 하나를 고르면 10.08° / 76.35%였다. 기존에 고정한 인과적 이득 보정은 같은 참조에서 출력 창을 467개로 늘렸으며, 8.64° / 79.30%를 기록했다. 무보정 출력을 각 split 내에서 프레임 단위로 합산한 뒤 두 split을 평균하면 8.43° / 77.70%다. 미사용 블록의 혼합음 설명력 R² 중앙값은 0.50으로, 추정한 지배적 화자에는 불확실성이 있다. 공개 Task 2는 15개, 논문은 14개이며 저자의 파일 명단과 다중 화자 대응 규칙은 미확인이다. [원음 추론](phase-locata.json) · [창별 참조와 오차](phase-locata-dominant.json)

고정 창의 시작점이 차이의 원인인지 확인하기 위해 연속 발화 시작점부터 250 ms 창을 다시 만들고 두 모델을 평가했다. RSL Dev는 해시로 확인한 원본 25,919개를 읽었다. 논문에 기재된 개수는 26,199개다. 아래 6M의 외부 화자 수 열은 모델이 무음으로 판정한 창에도 방향을 하나 이상 요구한다. 1.53M은 공개 구조로 2,048 update 독립 학습한 기존 체크포인트다. 저자 공개 가중치는 6M이며 Small의 세 데이터셋 모두 논문 수치와 큰 차이가 남는다. [공식 배포본](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa) · [Small 학습 이력](../phase-learning-20261211/clean-2048/receipt.json)

| 발화 시작점 기준 | 채점 창 수 (외부 / 6M 출력) | 6M 외부 화자 수 | 6M 방향 출력 | 독립 Small 외부 화자 수 | Small 논문 |
|---|---:|---:|---:|---:|---:|
| [RSL Dev](speech-onset-dev.json) | 132,784 / 129,580 | 4.62° / 98.05% | 4.54° / 98.34% | 90.30° / 6.82% | 22.12° / 28.03% |
| [RSL Test](speech-onset-test.json) | 12,286 / 10,878 | 14.70° / 77.18% | 10.25° / 83.42% | 89.63° / 8.02% | 27.77° / 45.73% |
| [LOCATA](speech-onset-locata.json) | 512 / 69 | 11.29° / 67.38% | 4.46° / 93.08% | 87.84° / 3.94% | 12.87° / 40.00% |

## 재실행

아래 명령은 `own/baseline`에서 실행한다. `src`는 지정 커밋을 checkout한 NeMo Git 디렉터리 또는 해당 커밋의 공식 소스 아카이브다.

```bash
py=.artifacts/env/nemotron-official-cu13/bin/python
nm=local/by_model/nemotron
out=audit/ivan-20261212
rev=ca3f93a516ff172e32951928aea6f96a977a7600
src=.artifacts/src/Speech-$rev
"$py" "$nm/nemo_revision_deps.py" "$src" "$rev"
LD_LIBRARY_PATH="$PWD/.artifacts/tools/sox/usr/lib/x86_64-linux-gnu" \
  "$py" "$nm/nemo_sox_headsets.py" .artifacts/data/ivan-sox-20261212 \
  --sox "$PWD/.artifacts/tools/sox/usr/bin/sox"
"$py" "$nm/nemo_revision_eval.py" "$src" "$rev" ali-near 30.4 --root audit/ivan-repeat
"$py" "$nm/nemo_revision_report.py" "$out"
```

동일 조건을 반복하려면 위 추론 명령에서 채널을 `ali-near`, `ali-far`, `ihm`, `sdm`, `nsf-mhm`, `nsf-sc`로, 지연을 `30.4`, `1.04`, `0.64`, `0.32`로 바꾼다. main 비교는 `rev`와 `src`를 함께 바꾸고 해당 리비전의 의존성을 설치한다. NOTSOFAR-1 두 조건에서 모델 카드 예제의 배치 구성을 확인하는 대조 실험은 같은 명령에 `--max-batch-dur 36000`을 더하고 별도 출력 경로를 준다. 검산기는 각 RTTM에서 DER를 다시 계산하고 같은 실행의 NeMo 로그를 대조한다. CSV의 previous_DER는 앞선 실험의 참고값으로, 헤드셋 혼합이나 배치가 다를 수 있다. 동일 입력에서의 버전 차이는 main_minus_pinned_pp에 기록한다.

라이선스 원음을 설치한 경우 다음과 같이 원본 명단을 바인딩한다. CALLHOME은 Disc 8의 해당 ID를 보존한 모노 파일을 지정하고 DIHARD는 LDC 배포 루트 또는 audio와 rttm 폴더를 담은 상위 경로를 지정한다. audio.jsonl은 모든 녹음과 참조가 있을 때 생성된다. 일부만 있으면 sample-only.jsonl로 저장한다.

```bash
"$py" "$nm/nemo_author_manifest.py" callhome2 "$out/manifests/callhome_part2_eval.json" /path/to/disc8 /tmp/ivan-callhome
"$py" "$nm/nemo_author_manifest.py" dihard3 "$out/manifests/dihard3_eval.json" /path/to/LDC2022S14 /tmp/ivan-dihard3
"$py" "$nm/nemo_licensed.py" callhome2 /tmp/ivan-callhome/audio.jsonl --checkout /path/to/git-checkout-ca3f93a --latency 30.4 --output /tmp/ivan-run-callhome
```

이 장비에서 RSL Dev 원본 아카이브는 볼륨 UUID `1897C4D00B061E53`에 있다. 이번에는 읽기 전용으로 마운트해 추론한 뒤 원래의 마운트 해제 상태로 돌려놓았다. Dev 재실행 시 `udisksctl mount -b /dev/disk/by-uuid/1897C4D00B061E53 -o ro`로 연결할 수 있다. PhaseCoder 실행기는 배포된 v1 체크포인트 및 원음 해시를 확인한다. 발화 시작점 비교는 RSL에서 WebRTC mode 0의 연속 발화, LOCATA에서 원 배열 VAD 합집합의 연속 발화 시작점부터 250 ms씩 자르고 남은 꼬리를 제외한다. 논문의 발화 검출기와 창 시작 규칙은 미확인이다. 전체 활성 화자 수를 주는 채점과 실제 방향을 출력한 창의 채점을 모두 저장한다. 외부 화자 수를 주는 LOCATA 점수는 원형 각거리로 일대일 대응한 프레임 평균을 사용한다. [PhaseCoder 논문 §4.1](https://arxiv.org/html/2601.21124v2#S4.SS1) · [공식 배포본](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa)

```bash
pc=local/by_model/phasecoder
phase=.artifacts/env/phasecoder/bin/python
env JAX_PLATFORMS=cpu "$phase" -IB "$pc/phase_rsl_public.py" --release models/phasecoder/source --audio-dir .artifacts/data/rsl2019-origin --webrtc-path .artifacts/tools/rsl-vad --output /tmp/phase-test.json
env JAX_PLATFORMS=cpu "$phase" -IB "$pc/phase_locata_public.py" --release models/phasecoder/source --data-dir .artifacts/data/locata --output /tmp/phase-locata.json
env JAX_PLATFORMS=cpu "$phase" -IB "$pc/phase_speech_windows.py" /tmp/phase-onset fixed-dev locata test dev --small audit/phase-pipeline-20261211/training/clean/weights-2048.npz
"$phase" -IB "$pc/phase_dominant_reference.py" /tmp/phase-dominant.json
```
