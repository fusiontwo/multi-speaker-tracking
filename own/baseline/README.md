# 음성 베이스라인

**모델을 찾을 때는 [models/](models/), 우리가 작성한 코드를 수정할 때는 [local/](local/), 실험 점수를 확인할 때는 [평가 원장](evidence/ledgers/)에서 시작한다.** 모델 이름은 공식 프로토콜에 등록한 10개를 사용한다.

## 모델별 위치

모델마다 `source/`에는 고정 커밋의 공식 Git 체크아웃, `checkpoints/`에는 배포 가중치와 설정, `local/`에는 우리 실행 진입점이 있다. 공식 소스의 라이선스와 제작자 README도 해당 체크아웃에 포함된다.

| 모델 | 용도 | 원본 | 가중치 | 우리 코드 |
|---|---|---|---|---|
| Community-1 | 단일채널 화자분할 → RTTM | [pyannote.audio](models/community/source/) | [Community-1](models/community/checkpoints/release/) | [실행·채점](local/by_model/community/) |
| DiariZen | 단일채널 화자분할 → RTTM | [DiariZen](models/diarizen/source/) | [초기 릴리스·v2·공유 임베딩](models/diarizen/checkpoints/) | [실행·채점](local/by_model/diarizen/) |
| DiCoW v3.3 | 화자 활동을 조건으로 전사 → JSON | [TS-ASR-Whisper](models/dicow/source/) · [공식 파이프라인](models/dicow/source_pipeline/) | [v3.3 및 활동 모델](models/dicow/checkpoints/) | [실행·채점](local/by_model/dicow/) |
| Dixtral_QA | 화자 조건부 전사·QA | [Dixtral](models/dixtral/source/) | [릴리스 설정과 샤드 위치](models/dixtral/checkpoints/release/) | [실행·채점](local/by_model/dixtral/) |
| Nemotron-3 | 스트리밍 화자분할 → RTTM | [NVIDIA NeMo Speech](models/nemotron/source/) | [NeMo 체크포인트](models/nemotron/checkpoints/release/) | [실행](local/by_model/nemotron/) |
| LS-EEND | 8 kHz 화자분할 → RTTM | [FS-EEND](models/lseend/source/) | [AMI·CH·DIHARD·모의 데이터 체크포인트](models/lseend/checkpoints/release/) | [실행·채점](local/by_model/lseend/) |
| SPATEX | 지정한 방향의 화자 음성 추출 → WAV | [SPATEX](models/spatex/source/) | [공개 variable-array 가중치](models/spatex/checkpoints/release/) | [실행·자체 fixed-4 학습](local/by_model/spatex/) |
| PhaseCoder | 다채널 음성의 방위 추정 → CSV | [PhaseCoder](models/phasecoder/source/) | [공개 v1 / 6M 체크포인트](models/phasecoder/checkpoints/release/) | [실행·자체 1.5M 학습](local/by_model/phasecoder/) |
| MOSS-Transcribe-Diarize | 화자별 전사 | [MOSS](models/moss/source/) | [고정 Hub 릴리스](models/moss/checkpoints/release/) | [전용 평가](local/by_model/moss/) |
| ArrayDPS | 다채널 음원 분리 | [ArrayDPS](models/arraydps/source/) | [확산 모델 체크포인트](models/arraydps/checkpoints/release/) | [전용 평가](local/by_model/arraydps/) |

가중치·환경·녹음의 공유 저장소는 `.artifacts`가 가리킨다. 모델별 가중치 경로는 같은 실파일에 연결된다. SPATEX와 PhaseCoder의 공개 체크포인트는 공식 Git 트리에 들어 있다. 자체 학습 결과는 두 모델의 `local/training_runs/`에서 찾는다. 재현을 위해 수정한 upstream 실행본은 `.artifacts/src/`에 있고, 공식 코드에 대한 변경은 [patches/](local/patches/)에서 확인한다. [공식 소스·조건·체크포인트 원장](evidence/ledgers/official_protocol_manifest.json)

**가중치 검증 결과.** 10종의 공식 소스와 서브모듈을 확인했고, 배포 원장에 등록된 파일 106개 중 104개의 SHA-256이 일치했다. 현재 확인할 수 없는 파일은 Dixtral_QA 가중치 샤드 2개다. 두 샤드는 외장 볼륨 `/media/yereum/1897C4D00B061E53`의 고정 revision `83d1ee5649097e4b6c0bd711080aa0cabadd96db`를 가리킨다. 정리 당시 이 볼륨은 마운트되지 않았다. 체크포인트 전체를 사용하려면 해당 볼륨을 연결하거나, 충분한 저장공간에 `python local/tools/fetch_hub.py dixtral --root /path/to/models`로 9.35 GB의 공개 샤드와 설정을 복구한 뒤 릴리스 경로를 연결한다. 두 샤드의 개별 해시는 [배포 파일 원장](evidence/releases.json)에 있다.

## 실행 및 검증

아래 명령은 `own/baseline/` 기준이다. 설치된 공통 CLI는 모델에 맞는 환경을 선택한다. 새 출력 파일명을 사용한다.

```bash
python3 -B -m research_baseline.inference --help
python3 -B -m research_baseline.inference lseend --help
python3 -B -m research_baseline.inference lseend recording.wav speakers.rttm
python3 -B -m research_baseline.inference spatex array.wav target.wav --geometry geometry.json --azimuth 60
```

SPATEX와 PhaseCoder는 입력 채널 순서와 일치하는 미터 단위 `mic_xyz`가 필요하다. DiCoW와 Dixtral의 단일 녹음 경로는 `--activity-rttm` 및 `--conditioning oracle|estimated`를 받는다. MOSS와 ArrayDPS는 위 표의 전용 평가 코드를 사용한다. [공통 입력 계약과 실행 코드](local/research_baseline/inference/run.py) · [데이터셋 단위 ASR 명령](local/research_baseline/inference/cutset.py)

```bash
python3 -B local/prepare_models.py                      # 고정된 공식 소스와 서브모듈 복원
python3 -B local/prepare_models.py --check               # 커밋, 원본 변경 여부, 배포 파일 SHA-256
python3 -B local/prepare_models.py --check spatex lseend
python3 -B -m unittest research_baseline.inference.test_cutset
```

새 checkout에서는 `.artifacts`를 공유 저장소에 연결하거나 빈 저장소로 구성한 뒤 준비한다. 공식 체크아웃은 로컬 Git 원본을 우선 사용하고 필요한 경우 고정 커밋을 원격에서 받는다. 대형 모델 내려받기는 별도다. Hub 릴리스는 [fetch_hub.py](local/tools/fetch_hub.py), LS-EEND·ArrayDPS 직접 배포 파일은 [fetch_direct.py](local/tools/fetch_direct.py), 패치를 적용한 실행본은 [bootstrap.py](local/tools/bootstrap.py), 환경 설치는 [environment.sh](local/recipes/environment.sh)를 사용한다. [고정 버전·환경 목록](locks/)

## 결과와 판정 기준

| 찾고 싶은 것 | 파일 |
|---|---|
| 10종의 논문 표·공식 설정에 대응하는 전체 지표 394행 | [지표별 원장](evidence/ledgers/master_evaluation.csv) |
| 데이터 판본·독립 설치·허용오차까지 검사한 Strict 126조건 | [Strict 원장](evidence/ledgers/FINAL_REPRODUCTION_LEDGER.csv) |
| 연구에서 사용할 수 있는 Practical 126조건 | [Practical 원장](evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv) |
| 별도 관리하는 PhaseCoder/Gemma 24셀 | [Gemma 지표](evidence/ledgers/FINAL_GEMMA_METRICS.csv) |
| 실행별 관측값·산출물 | [실행 증빙](evidence/master-evaluation.csv) · [감사 및 재채점 자료](audit/) |

2026-12-08 동결한 **8종·126조건**에서 Strict 통과는 **35개**, 이를 포함한 Practical 통과는 **69개**다. 모델별 Strict/Practical 통과 수는 Community-1 6/7, DiariZen 10/12, DiCoW 16/20, Dixtral 3/4, Nemotron 0/16, LS-EEND 0/2, SPATEX 0/8, PhaseCoder 0/0이다. MOSS와 ArrayDPS는 10종 지표 원장에서 관리한다. SPATEX의 공개 variable-array 모델과 PhaseCoder의 공개 6M 모델을 실행할 수 있다는 사실은 별도 학습 모델이나 논문 전체 조건의 재현 판정과 구분한다. [동결 집계 및 검증 기록](audit/practical-20261208/validation.json)

## 코드 유지보수와 과거 기록

- [local/by_model/](local/by_model/)은 모델별 진입점이다. 실제 공통 CLI·채점기는 [local/research_baseline/](local/research_baseline/), 실험 실행기는 [local/recipes/](local/recipes/), 자료 준비·검증 도구는 [local/tools/](local/tools/), 회귀 테스트는 [local/tests/](local/tests/)에 있다. 자체 UMA-16 연구는 [local/observations/](local/observations/)에 있다.
- 이전 명령, 관측 실험, 동결된 원장이 사용하는 루트 경로에는 호환 심볼릭 링크가 있다. 실제 코드 편집은 `local/`에서, 데이터 원장 편집은 `evidence/ledgers/`에서 한다.
- 과거 진행 보고서, 실행 명령, 판정 정책, 사전등록 원문 342개를 원래 상대경로와 바이트 그대로 [문서 아카이브](evidence/historical-documents.zip)에 모았다. 과거 실험의 판정 입력을 확인할 때는 `unzip -p evidence/historical-documents.zip PROTOCOL.md`처럼 읽는다. 과거의 원래 경로 전체를 전제로 하는 감사 작업은 정리 전 Git 리비전 `35b7769869`을 별도 작업 트리에 열고 원문과 공유 자산을 연결해 재현할 수 있다.
- 예전 실행의 RAM 파일을 가리키던 끊어진 링크는 [원래 경로 목록](evidence/retired-ram-links.csv.gz)에 기록했다. 등록한 측정값, 판정 원장, 참조 녹음과 체크포인트는 각각의 원장에서 추적한다.
