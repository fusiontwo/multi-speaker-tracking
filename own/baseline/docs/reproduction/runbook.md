# 독립 실행

Python 모듈 명령은 저장소의 `own/baseline`에서 실행한다. 숫자를 확인할 때는 [사전 고정 규약](protocol.json), [정확한 모델명·논문](papers.json), [전체 명령 목록](../../configs/reproduction_recipes.json)을 함께 사용한다.

## 소스와 가중치

1. 배포된 Git 커밋을 checkout한다. `python -m scripts.reproduce_suite list`로 실행 가능한 조건을 확인한다.
2. `python -m scripts.reproduction_assets sources vendor`는 [고정된 공식 Git 커밋](source_pins.json)을 checkout한다. 일부 저자 코드는 git submodule이나 대용량 Git LFS 가중치를 별도로 요구한다. 각 [모델 디렉터리](../../baselines)의 README와 라이선스를 확인한다. DiariZen은 같은 checkout의 `pyannote-audio/` 포크 및 패키지를 설치한다.
3. HF 모델은 `python -m scripts.fetch_reproduction_snapshot REPO COMMIT DIRECTORY receipt.json`으로 받는다. Git blob/LFS digest와 파일 크기를 검증한다. Community-1은 HF에서 해당 릴리스의 조건을 수락한 계정으로 `HF_TOKEN`을 제공한다. LS-EEND의 Drive 파일, ArrayDPS의 Box 파일, 무가중치 DOVER-Lap은 [배포 주소와 해시](../rebuild/weights.json), [기존 여섯 가중치](../../configs/preserved_six_weights.csv), [터보](../rebuild/dicow_turbo_weights.json), [ASR 전용 Dixtral](dixtral_asr_weights.json)을 따른다.
4. `python -m scripts.reproduction_assets verify check.json --paths remap.json`은 개별 파일·디렉터리를 해시한다. `remap.json`은 [등록 경로](checkpoint_files.json)에서 사용자 머신의 절대 경로로 매핑한다. 로컬 학습 가중치와 공개 저자 가중치는 출처가 다르다. 평가 데이터, 계정 토큰, 유료 음성은 코드 배포물에 포함하지 않는다.

## 환경

[환경별 고정 파일](environments)을 사용한다. Community-1은 Linux x86-64, Python 3.10 및 CUDA 13 지원 드라이버에서 별도 가상환경을 새로 만들고 다음과 같이 검증했다.

```sh
python3.10 -m venv /tmp/community1-env
/tmp/community1-env/bin/pip install --no-deps -r docs/reproduction/environments/community1-linux-py310.txt
/tmp/community1-env/bin/pip check
HF_HUB_OFFLINE=1 PYANNOTE_METRICS_ENABLED=0 /tmp/community1-env/bin/python -m baselines.pyannote_community1.run --write-rttm WEIGHTS OUT AMI/*.wav
```

다른 환경의 txt는 실행 호스트에서 관찰한 버전·의존성이다. CUDA 별도 빌드에는 해당 버전과 일치하는 PyTorch wheel 인덱스가 필요하다. DiariZen, NeMo, PhaseCoder 등 소스 전용 패키지를 각 저자 절차대로 설치한다. NeMo의 현재 공식 패키지 Python 요구와 이 호스트의 소스 실행 버전 차이를 [버전 기록](../rebuild/weights.json)에 남겼다. 모든 패키지 조합을 다른 GPU나 운영체제에서 독립 설치한 실험은 열려 있다.

## 데이터와 채점

- AMI는 `python -m scripts.acquire_reproduction_ami AMI ami-audit.json`으로 16개 Array1-01 원래 WAV를 받는다. Headset-Mix는 `scripts/acquire_ami_headset_mix.py`를 사용한다. [공식 명단](../../configs/ami_test_roster.json) · [SDM](../rebuild/ami_sdm.json) · [IHM](../rebuild/ami_ihm.json)
- Community-1은 고정된 pyannote AMI 셋업의 only_words RTTM과 test UEM을 쓴다. DiariZen v2는 자체 RTTM/UEM, v1은 DiCoW cutset scorer, NeMo는 forced alignment를 사용한다. `evaluation.rebuild.benchmark`는 등록 명단에서 하나라도 없는 경우 전체 평가를 거부한다. `--allow-subset` 결과는 누락 목록과 complete=false를 담는다. [주석 소스와 경로](../rebuild/replay.md)
- AISHELL-4는 공식 test 20개 TextGrid/FLAC의 해시를 확인한다. LibriCSS는 원 배포의 60개 ID를 사용한다. NOTSOFAR native는 80회의 지정된 160개 단채널 장치와 MFA/공식 UEM을 사용한다. [20회 명단](../../configs/aishell4_test_roster.json) · [60개 명단](../../configs/libricss_test_roster.json) · [NOTSOFAR 입력](../rebuild/notsofar_sc_inputs.json)
- DER은 miss+FA+confusion을 참조 화자시간으로 나눈 값이다. overlap은 두 화자가 동시에 말하면 두 화자시간이다. JER은 별도 IoU 최적 할당이다. cpWER/cpCER은 회의 전체 화자별 전사에 대한 최소 편집거리 순열, tcpWER은 시간 허용 범위까지 적용한 단어 오류율이다. SI-SDR은 기준에 대한 척도 불변 투영 후 잔차와의 dB 비율이며 SI-SDRi는 동일 장면의 혼합 대비 차이다. [공통 점수](../../evaluation/metrics.py) · [MeetEval 대조](../../evaluation/rebuild/dicow_timed_score.py) · [문자 점수](../../evaluation/rebuild/mandarin.py)

## 실행과 재검사

`bindings.json`에는 사용하는 recipe의 변수만 적는다. 예를 들어 Community-1은 `{"python":"/tmp/community1-env/bin/python","weights":"/data/community1","audio":"/data/ami-original","output":"/tmp/new-community-output"}`이다. 구문 확인은 `--dry-run`으로, 실측은 새 경로로 실행한다.

```sh
python -m scripts.reproduce_suite community1.ami --bindings bindings.json --dry-run
bash scripts/run_rebuild_guarded.sh --gpu python -m scripts.reproduce_suite community1.ami --bindings bindings.json --receipt /tmp/community-verification.json
python -m evaluation.rebuild.benchmark /tmp/new-community-output /tmp/community-score.json --reference REF/*.rttm --uem UEM/*.uem
python -m pytest -q tests
python -m scripts.verify_reproduction_history /tmp/history.json
```

이 장비의 guarded launcher는 사용자 systemd slice와 GPU 단독 락을 사용한다. 독립 워크스테이션에서는 `python -m scripts.reproduce_suite …` 자체가 진입점이다. 프로세스 종료값, 실행 인자, 로딩 포함 시간과 장치 전체 GPU 사용률 샘플을 남긴다. 계산 RTF·모델 할당량은 모델 자체 로그를 본다. 장치 전체 메모리는 프로세스 전용 peak와 다르다. 이미 완료된 결과를 보존하려면 새 출력 디렉터리를 지정한다.

Track B 본시험에는 자연 대화 원본, 녹음시계 화자별 RTTM/전사·동의 범위가 필요하다. 이번에 확보한 Earnings-21 물리 재생 예비실험은 별도다. `evaluation.rebuild.uma16 prepare CAPTURE GROUND_TRUTH NEW_DIR`로 원 PCM과 주석을 검증하고, `channels`로 사전 지정 채널만 무손실 추출한다. `score`는 전역 ID 기준 화자별 회수율과 완전히 놓친 발화 활동구간, `words`는 화자별 단어 오류를 계산한다. 개인 녹음과 정답 원문을 배포하지 않는다.

자연 대화가 준비되면 독립 원본과 녹음시계 주석으로 아래 명령을 실행한다. JSONL은 발화마다 `speaker`, `start`, `end`(초), `text`를 갖는다. RTTM 세션명은 WAV 파일명에서 확장자를 뺀 값이다. 전 구간을 UEM으로 삼는다. 16 kHz 모델에 다른 샘플레이트를 넣을 때는 별도 변환과 그 해시를 기록한다. 발화 ID를 추정 모델의 조건으로 사용하지 않는다.

```sh
python -m evaluation.rebuild.uma16 register meeting.wav meeting.rttm turns.jsonl new-meeting --participants S1 S2 S3 S4 S5 S6 S7 S8
python -m evaluation.rebuild.uma16 score new-meeting/meeting.json estimated.rttm activity.json
python -m evaluation.rebuild.uma16 words new-meeting/meeting.json asr.json words.json
```

7채널 GSS 개발 진단은 4채널 추정 RTTM을 사용한다. `evaluation.rebuild.libricss_gss MANIFEST PREDICTIONS SESSION GSS_DIR` 다음에 `evaluation.rebuild.libricss_gss_asr ZENODO_ZIP GSS_DIR MANIFEST CACHE_DIR RESULT.json`을 실행한다. LibriWASN의 ESPnetASR에서 beam 20, CTC 0.3, LM 0.5와 발화 분할을 그대로 쓴다. 원 ZIP의 이름 참조 오류는 ZIP 안의 동일 SentencePiece 자산을 명시해 해결했다. archive MD5는 `487b0d688daf27ab8d0be5b715c108de`, SHA-256은 `a98f8ff5f60540445bea28336e5a77afb6b3bec47e0e07816e089e2203a3717d`이다. 단일 프로세스에서는 `SLURM_STEP_NUM_TASKS=1`이 필요할 수 있다. [배포 ZIP](https://zenodo.org/records/3966501) · [모델 파일](espnet_weights.json)

로컬 4개 가중치 파일을 별도로 받았다면 `sha256sum local-four-weights.tar.zst`가 `55fbd0c51212c2770afcd99e650c211fb3fc37f3333ac3627c034daec73e79e1`과 일치하는지 확인하고, 새 checkout의 `own/baseline`에서 `tar --zstd -xf local-four-weights.tar.zst`로 배치한다. 이 묶음은 감사 워크스테이션에서 만든 로컬 학습 결과이며 보관·공유 권리는 각 원천의 조건에 따른다. [모델별 SHA-256](checkpoint_files.json)

## 대표 AMI 결과의 독립 재실행

새 출력 디렉터리를 사용한다. 변수 `DIA_PY`는 DiariZen 저자 환경의 Python, `ASR_PY`는 DiCoW/TS-ASR-Whisper와 저자가 사용한 MeetEval 0.4.2가 설치된 Python이다. `GOLD`는 저자 Lhotse `ami-sdm_supervisions_test.jsonl.gz` (SHA-256 `0abcee89490e5d9bf2d5a118d42b7e893c0d285453c34b2e259c2b01ad9f02ff`), `EMMA`는 단어 점수용 `EMMA_single_channel_real_diar_ami-sdm.json` (SHA-256 `c13e022f47c7abac99614d469a4b1fb8cc71bff8773ef46a3d2bd03e1156096c`)이다. v1/v2 체크포인트 경로, embedding 경로 및 터보 경로는 [배포 명세](../rebuild/dicow_diarizen_v1_weights.json), [터보 명세](../rebuild/dicow_turbo_weights.json)를 따른다. `AMI`는 원 PCM WAV 16개가 있는 디렉터리다.

```sh
"$DIA_PY" -m baselines.diarizen.run --write-rttm --embedding "$EMB" "$V1" new/v1 "$AMI"/*.wav
"$DIA_PY" -m baselines.diarizen.run --write-rttm --embedding "$EMB" "$V2" new/v2 "$AMI"/*.wav
"$ASR_PY" -m evaluation.rebuild.dicow_diar_score docs/rebuild/ami_sdm.json "$GOLD" new/v1 new/v1-score.json --waveforms "$AMI"
REF=vendor/DiariZen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AMI
python -m evaluation.rebuild.benchmark new/v2 new/v2-score.json --reference "$REF/rttm" --uem "$REF/all.uem"
"$ASR_PY" -m evaluation.rebuild.ami_target_asr "$TURBO" docs/rebuild/ami_sdm.json new/v1 new/turbo --paper-joint --waveforms "$AMI"
"$ASR_PY" -m evaluation.rebuild.dicow_timed_score "$EMMA" new/turbo new/turbo-score.json --complete
```

AMI ASR 전용 Dixtral은 별도 환경에서 `for wav in "$AMI"/*.wav; do sid=$(basename "$wav" .wav); "$DIXTRAL_PY" -m baselines.dixtral.asr "$ASR_WEIGHTS" "$wav" "new/v1/$sid.json" "new/dixtral/$sid.json"; done`으로 반복한다. `new/dixtral`을 먼저 만들고 `python -m evaluation.rebuild.dixtral_asr_score "$GOLD" new/dixtral new/dixtral-score.json`으로 채점한다. 논문 ASR에서 사용한 segment cut과 동일성은 별도 확인이 필요하다. QA target-reference-text, oracle/estimated/wrong 활동, 질문 단독 통제는 [QA 조건별 기록](../../results/reproduction/track_a/dixtral_qa_conditions.json)을 따른다.

## DOVER-Lap의 두 버전

```sh
python -m scripts.reproduction_assets sources vendor --only dover_lap_2020 dover_lap dscore
python3.10 -m venv /tmp/dover2020
/tmp/dover2020/bin/pip install -r docs/reproduction/environments/dover-2020-python310.txt
OLD=vendor/dover_lap_2020
PYTHONHASHSEED=1 /tmp/dover2020/bin/python "$OLD/run.py" -i "$OLD"/egs/ami/rttm_test_* -o new/fused.rttm
PYTHONHASHSEED=42 /tmp/dover2020/bin/python "$OLD/run.py" -i "$OLD"/egs/ami/rttm_test_* -o new/fused2.rttm
sha256sum new/fused*.rttm "$OLD/egs/ami/rttm_dl_test"
python -m evaluation.rebuild.dover_inputs "$OLD/egs/ami" new/dover-inputs.json
perl "$OLD/libs/md-eval.pl" -r "$OLD/egs/ami/ref_rttm_test" -s new/fused.rttm
```

`new`은 기존 디렉터리여야 한다. 당시 저자 NIST 채점에 쓰는 Perl 모듈은 CPAN Array::Utils 0.5다. 배포 archive와 member SHA-256을 [Perl 명세](environments/dover-2020-perl.json)에서 검증하고 `Utils.pm`을 `$PERL5LIB/Array/Utils.pm`에 배치한다. [DOVER 당시 공식 파일](https://github.com/desh2608/dover-lap/tree/81fd7b24abd17dcef07edc055c0ed3fc5d8a42c9) · [독립 채점](../../results/reproduction/track_a/dover_paper.json)

원음 입력계의 x-vector 재실행은 `scripts/reproduce_dover_xvectors.sh`에 순서대로 저자 Kaldi 소스, AMI reference RTTM, IHM FLAC 디렉터리, M12 모델 디렉터리, 컴파일된 Kaldi bin, soundfile 설치 Python, 새 출력 경로를 준다. 각 FLAC 해시를 확인한 뒤 PCM16으로 디코딩한다. Kaldi M12 모델은 archive 안의 `0012_diarization_v1/exp/xvector_nnet_1a`다. 비교 대상의 임베딩 수, 각 회의의 창 수, archive/가중치/특징 설정 해시를 보존했다. [원음 추출 기록](../../results/reproduction/track_a/dover_xvector.json) · [Kaldi M12](https://kaldi-asr.org/models/m12)

## LibriCSS 7채널과 SMS-WSJ

LibriCSS의 원 60개 7채널 WAV와 각 회의의 `transcription/meeting_info.txt`를 준비한다. [원 데이터 설치](../rebuild/replay.md) 후 원 오디오의 실제 경로가 들어간 manifest를 새로 만든다. 오디오와 추정 RTTM 해시를 저장한 4채널 diarization 결과가 있어야 한다. `ACTIVITY`는 60개 ID가 들어 있는 그 결과 디렉터리다. GSS와 ESPnet 환경이 다를 때는 해당 단계의 Python을 사용한다. 배포된 출력을 재채점할 때는 아래 score 명령의 gss-wavs에 results/reproduction/track_a/gss_separation_receipts, recognized에 results/reproduction/track_a/gss_gpu_corpus를 지정한다. 채점에는 원 WAV와 참조의 해시가 필요하다.

```sh
"$GSS_PY" -m scripts.reproduce_libricss_gss gss "$MANIFEST" "$ACTIVITY" gss-wavs recognized --workers 1
SLURM_STEP_NUM_TASKS=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$ESP_PY" -m scripts.reproduce_libricss_gss asr "$MANIFEST" "$ACTIVITY" gss-wavs recognized --recognition-device cuda --archive "$ZENODO_ZIP" --cache espnet-cache
python -m scripts.reproduce_libricss_gss score "$MANIFEST" "$ACTIVITY" gss-wavs recognized --recognition-device cuda --output new/gss-corpus-score.json
```

SMS-WSJ에는 WSJ0 및 WSJ1의 사용권과 원 음성이 필요하다. 공식 Makefile에 `make all WSJ0_DIR="$WSJ0" WSJ1_DIR="$WSJ1" SMS_WSJ_DIR="$SMS" WRITE_ALL=True`을 주어 observation, early/tail RIR images와 database를 작성한다. 등록은 독립 database의 1,332개 room ID·source 수·각 WAV 프레임/6채널/8 kHz와 observation roster를 대조한다. 아래에서 `ARRAY_PY`는 저자 400단계 sampler가 실행되는 환경이다. 지표 환경에는 fast-bss-eval 0.1.3, pesq 0.0.4와 pystoi가 필요하다.

```sh
python -m evaluation.rebuild.sms_wsj prepare "$SMS/sms_wsj.json" "$SMS" sms-inputs
python -m evaluation.rebuild.sms_wsj infer sms-inputs sms-predictions "$ARRAY_PY" "$EMA_FILE"
python -m evaluation.rebuild.sms_wsj score sms-inputs sms-predictions new/sms-scores.json
```

고정 5회 샘플링(6,660 trials)을 모두 보존한다. 개별 장면의 최선 trial을 고르는 정답 기반 stopping을 사용하지 않는다. 점수와 표준편차 규약의 한계는 결과 JSON에 명시한다. 원 WAV가 없는 환경에서 배포된 5개 demo의 저자 출력은 metric 구현 검증에만 썼다. [원 데이터·RIR](https://github.com/fgnt/sms_wsj) · [scorer 검증값](../../results/reproduction/track_a/sms_scorer.json)

## UMA-16 모델별 실행

`python -m scripts.uma16_benchmark RAW.wav REGISTERED.json bindings.json NEW_OUTPUT`은 16개 태스크 각각에 대해 입력과 실행 상태를 작성한다. 원본 SHA와 물리 채널 인덱스, 동일 녹음에서 생성된 상류 화자 추정, per-speaker 오류, 완전 누락 발화 및 비용을 `results.json`에 저장한다. 참조 없는 분리 SI-SDR, 물리 타깃이 없는 방향 오류는 계산할 수 없다. 단채널은 ch0, 다채널은 bindings에 사전 지정한 물리 채널을 사용한다. 모델 rate가 다르면 동일 녹음에서 변환한 파형의 SHA가 별도로 기록된다. 바로 사용하기 위한 bindings 예시는 다음과 같다. 실제 경로로 바꾸고 측정할 모델만 넣는다.

```json
{
  "pyannote_community1": {"python": "/opt/pyannote/bin/python", "weights": "/models/community1"},
  "diarizen": {"python": "/opt/diarizen/bin/python", "weights": "/models/diarizen-v1", "embedding": "/models/speaker_embedding.bin"},
  "dicow": {"python": "/opt/dicow/bin/python", "weights": "/models/dicow-v3.3-turbo"},
  "moss_transcribe_diarize": {"python": "/opt/moss/bin/python", "weights": "/models/moss", "token_cap": 32768},
  "spatialnet": {"python": "/opt/spatialnet/bin/python", "weights": "/models/spatialnet-10000.pt", "channels": [0, 1, 2, 3, 4, 5, 6]}
}
```

배열 좌표 및 목표 DOA는 실제 선택한 마이크 순서에 맞게 별도로 공급한다. Dixtral의 기본 연구 항목은 ASR 전용 체크포인트다. 독립적인 QA 문항, 대상 ID와 정답이 갖춰져야 QA 정확도를 정의할 수 있다. 물리 재생 자료로 실행을 확인할 때만 `--auxiliary-replay`를 지정한다. 이 경로의 출력은 `loudspeaker_replay`로 표시된다. [16종 태스크와 출력](../../configs/uma16_tasks.json) · [실행 레시피](../../configs/reproduction_recipes.json)

## NSF-QA 원 평가 입력

`python -m scripts.prepare_dixtral_qa CACHE NSF_ROOT NATIVE_MANIFESTS cutset.json`은 고정한 Microsoft eval-small 릴리스의 GT·WAV 240개와 popcornell의 QA 및 summary 주석 81개를 검증한다. 기존 eval-full 디렉터리를 제공하면 공식 small 객체 해시와 일치한 파일만 재사용한다. Lhotse 2.0.0a6의 notsofar1 recipe, 저자의 MT-ASR 데이터 생성기와 Dixtral populate_cutset.py를 순서대로 실행한다. eval-flat 7,861 질문은 80회의·379개 회의/화자 쌍에 해당한다. 공식 SDM 장치가 회의당 두 개여서 cutset에는 15,722개의 QA 입력과 3,790개의 reference summary 항목이 들어간다. [실제 컷셋 생성 결과](../../results/reproduction/track_a/dixtral_qa_cutset.json) · [공식 QA 데이터](https://huggingface.co/datasets/popcornell/NSF-QA/tree/3118bfb7f5e731a4a0131dc4a5db0b5814d19399)

같은 화자·장치의 동일 summary prompt에 대한 다섯 참조는 생성 후 채점에 사용한다. `python -m evaluation.rebuild.dixtral_summaries generate CUTSET PREDICTIONS --weights QA_WEIGHTS`, 이어 `python -m evaluation.rebuild.dixtral_summaries score CUTSET PREDICTIONS --output scores.json`으로 평가한다. 발표 표의 ROUGE-L과 비교할 때는 참조 5개 중 최대 F1을 사용한다. stemming에 대한 공개 정보가 부족해 사전에 고정한 plain·Porter 양쪽을 기록한다. 지표 환경에서 `rouge-score==0.1.2`를 사용한다.

## 코드 배포본 복구

기준 커밋은 `3e334d8de078c3888489ddb047be5c4dc273de46`이다. 해당 커밋의 원 저장소를 보유한 환경에서는 아래와 같이 별도 worktree를 만든다. 기준 커밋을 보유하지 않은 환경은 함께 제공되는 소스 압축파일을 풀고 실행한다. snapshot의 최상위 디렉터리가 실행 기준이다. Git 이력 차이를 검증하는 명령에는 원 저장소와 기준 커밋이 필요하다. [자료별 배포 조건](data_rights.md)

```sh
git bundle verify /path/to/reproduction-16.bundle
git fetch /path/to/reproduction-16.bundle refs/heads/reproduction/verified-16
git worktree add --detach /tmp/reproduction-16-checkout FETCH_HEAD
cd /tmp/reproduction-16-checkout/own/baseline
python -m scripts.reproduce_suite list
```

DiariZen의 다채널 초기화는 `BUT-FIT/diarizen-wavlm-base-s80-md` revision `e73cd10d8ef421c896de4a21804850d298cfbef6`를 받는다. `python -m evaluation.rebuild.diarizen_mc_initializer vendor/DiariZen BASE/pytorch_model.bin MANIFEST mc-training.json`은 공식 훈련 split의 MTG_30830에 저자 ChAtt 학습 코드와 두 optimizer를 실행한다. 학습 회의가 포함된 manifest는 모집단 준비 절차로 재생성한다. [데이터 등록](../datasets.md) · [BASE 가중치 검증](../../results/reproduction/track_a/diarizen_mc_initializer.json)

Community-1의 원 interval 경계로 pyannote DER·JER를 교차 채점하는 명령은 `python -m evaluation.rebuild.pyannote_ami_metrics PREDICTIONS native.json --reference RTTMS/*.rttm --uem REGIONS/*.uem`이다. 원 SDM only_words 정답과 격리 환경의 동일한 출력을 사용했다. [16회의 원 scorer](../../results/reproduction/track_a/community1_native_metrics.json)

## 격리 환경에서 확인한 DiariZen과 DiCoW

Linux x86-64, Python 3.10.22에서 새 venv를 만들고 아래 순서로 설치했다. 독립 v2 추론 16회의 구간, ES2004a의 새 v1 마스크를 받은 turbo의 시간표시 토큰을 이전 실행과 대조했다. 다른 머신에서는 GPU 드라이버·PyTorch 빌드를 함께 기록한다. [실행 증거](../../results/reproduction/track_a/clean_diarizen_dicow.json)

```sh
python -m scripts.reproduction_assets sources vendor --only DiariZen dicow_inference ts_asr_whisper
python3.10 -m venv /tmp/diarizen-dicow
/tmp/diarizen-dicow/bin/pip install --no-deps -r docs/reproduction/environments/diarizen-dicow-linux-py310.txt
/tmp/diarizen-dicow/bin/pip install --no-deps ./vendor/DiariZen/pyannote-audio ./vendor/DiariZen
/tmp/diarizen-dicow/bin/pip check
```

`scripts.reproduction_assets verify verified.json --include-auxiliary`는 DiariZen MC 초기화, DOVER 입력계 x-vector, LibriCSS 두 종류의 ASR까지 포함해 121개 항목을 검사한다. 모듈 실행 시 앞에 `python -m`을 붙인다. [보조 자산의 배포처와 해시](auxiliary_checkpoint_files.json)


## MCA 기기별 적응 출력을 분리에 연결하기

`DEVICE`에는 공식 녹음 장치 ID를 넣는다. 지정한 회의와 장치의 5-epoch KD 결과가 있어야 한다. 조건별 실행에는 새 출력 디렉터리를 쓴다. 동일 시간 구간·화자에 대해 원음과 네 개의 분리 스트림을 Large-v3로 각각 전사한다. [적응 전후 기기별 측정](../../results/reproduction/track_a/mca_adapted.json) · [비적응 평가](../specs/mca_dcf_ds.md)

```sh
python -m baselines.mca_dcf_ds.infer_four_stream --model-dir "$MODEL" --session MTG_32000 --recording "$DEVICE" --output "$OUT" --acceptance "$ACCEPTANCE" --adapted-device "$ADAPT_ROOT/MTG_32000/$DEVICE/adapted"
python -m experiments.mca_rttm_words --inference-root "$OUT" --acceptance "$ACCEPTANCE" --checkpoint "$MODEL/selected.pt"
```

## 배포된 결과의 검산

코드와 결과가 함께 들어 있는 소스 압축파일을 풀고, 최상위 디렉터리에서 아래 명령을 실행한다. 첫 명령은 공개된 정밀도와 전체 세션 반복을 검사한다. 두 번째 명령은 네트워크 접근 없이 기존 예측과 독립 반복 예측의 화자 구간·시간표시 전사를 모두 비교한다. 출력 경로는 예시이며 새 경로를 사용한다.

```sh
python -m scripts.verify_reproduction_release /tmp/grades.json
python -m scripts.verify_reproduction_repeats /tmp/comparisons.json --require-complete
cmp /tmp/grades.json results/reproduction/grades.json
cmp /tmp/comparisons.json results/reproduction/track_a/comparisons.json
```

GSS의 네이티브 ASR에서는 너무 조용한 장구간에서 원 pause splitter가 유효한 에너지 프레임을 만들 수 없었다. 이 경우에 한해 전체 구간을 같은 ESPnet에 넘기고 각 세션 결과에 입력 파일과 해당 샘플 수를 남긴다. 60개 모두에서 같은 코드 경로를 적용한다. [파형에서 확인한 두 구간](../../results/reproduction/track_a/gss_splitter_input_audit.json)

PyTorch와 음성 패키지에 앞서 공통 해시 검사는 Python 표준 라이브러리만 사용한다. Python 3.10.22에서 공개 TIGER-speech 원본을 빈 디렉터리에 다운로드해 네 파일의 Git blob 및 LFS 해시를 확인했다. [다운로드 결과](../../results/reproduction/tiger_clean_download.json) · [실행 로그](../../results/reproduction/verification/py310-snapshot.log)

공식 세션 검사의 실제 누락 통제에서 AMI 16회 중 TS3003d를 빼면 기본 명령이 비정상 종료하고, 명시적으로 부분 채점할 때만 15회 결과와 missing 목록을 작성한다. [누락 회의 통제 실험](../../results/reproduction/completeness_negative_control.json)
