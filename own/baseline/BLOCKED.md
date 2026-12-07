# 외부 자산 및 사용자 조치가 필요한 조건

기존 접근 조사에서 다룬 조건별 자산 대응은 [접근 원장](evidence/ACCESS.md)에 있다. 이전 실행에서 해소된 문제와 자원 대기 이력은 [12월 5일 실행 기록](audit/followup-20261205/BLOCKED-at-close.md)에 보존했다.

| 대상 | 필요한 자료 또는 사용자 조치 |
|---|---|
| Nemotron 원본 CUDA 배치 | AMI·AliMeeting의 4채널 조건 × 4 latency의 최대 묶음을 원본 CUDA 출력과 직접 대조할 때 24 GB급 GPU, 실행 직전 가용 22 GiB 이상 필요. NOTSOFAR-1의 두 채널 조건 × 4 latency는 기존 16 GB 장비에서 원본 실행 완료. |
| SPATEX | 저자 실험 `tac_deftan2_mimo_tse/mctatt_logit_mean_fixed4_3090/97.pt`와 배포 출처. Variable 평가에는 논문 당시 inference 명령과 batch·precision 설정. |
| PhaseCoder | 원래 1.5M 가중치, 학습 완료 Gemma adapter·projector 및 원저자 SFT 데이터. 6M의 LOCATA 판정에는 당시 녹음 명단·speech mask·채점 분모. |
| DiCoW | 논문 실행의 sampler, rank, 마지막 batch 구성 자료. |
| DiariZen·Community-1 | RAMC 논문 당시 RTTM·UEM. MSDWild에는 22.8%를 산출한 pipeline revision 또는 저자 실행 명세. |
| LS-EEND | 논문 당시 checkpoint·commit과 AMI 입력 변환·scorer 또는 회의별 출력을 연결하는 근거. |
| Dixtral QA·요약 | 저자 judge prompt, scoring script, 사전에 적용한 마이크 선택 규칙. |


## 12월 7일 확인한 자산과 재개 위치

Dixtral의 원본 볼륨을 읽기 전용으로 마운트했고 두 shard가 고정한 Hugging Face LFS SHA-256과 일치했다. Plaza/Beth 원본 batch 실행에는 현재 사용자가 제공할 추가 자산이 없다. [원본 파일 검증](audit/completion-20261203/dixtral/public-copy.json)

SPATEX·PhaseCoder·LS-EEND·DiCoW·Dixtral·DiariZen의 현재 공식 GitHub 트리와 release 목록, SPATEX·PhaseCoder·Dixtral의 Hugging Face 모델·데이터 검색 결과를 보존했다. SPATEX에는 7개 공개 시험셋과 variable 체크포인트가 있다. PhaseCoder의 공식 공개 가중치는 v1 6M이다. 미공개 자료의 정확한 요청 내용과 저자 연락 초안은 [저자 요청서](research_baseline/AUTHOR_REQUESTS.md)에 있다. [공식 API 응답](audit/resolution-20261207/public-assets.json)

| 필요한 자산 | 영향 | 최소 조치와 재개 위치 |
|---|---|---|
| CALLHOME Part 2, DIHARD II/III, REPERE, Ego4D, Mixer 6 및 LS-EEND 모의 혼합의 원본 음성 | corpus별 Community-1, DiariZen, Nemotron, LS-EEND, Dixtral 조건 | 승인된 라이선스 파일과 원래 split 제공. [접근 원장](evidence/ACCESS.md)의 조건 ID를 [조건별 명령](FINAL_REPRODUCTION_LEDGER.csv)의 original_commands에 대응 |
| 원본 고메모리 CUDA batch용 GPU | AMI SDM·MHM 및 AliMeeting Far·Near의 16개 조건에서 최대 묶음의 직접 대조. 등록된 전체 24조건 새 장비 시험도 같은 장비를 사용 | 현재 16 GB 경로로 연구 추론과 평가는 계속할 수 있다. 승인 장비 확보 시 `python3 -IB audit/nemo-phase-followup/card-gpu/launch.py run --gpu 0 --output /path/to/new-results`. [16 GB 원본 실행 8조건](audit/resolution-20261207/nemo-vram.json) · [장비 조건·원본 명령](audit/nemo-phase-followup/card-gpu/README.md) |
| 저자 fixed-4 97.pt와 출처 | SPATEX fixed-4 가중치를 사용하는 Table 3 및 Figure 2 | 저자 배포 경로·hash 수령 후 모델 및 config 검산. [가중치·시험셋 명세](audit/completion-20261203/spatex/author-release.json) |
| 저자 1.5M checkpoint, RSL/LOCATA frame manifest 및 scoring | PhaseCoder Table 1의 7조건 중 해당 크기·셋 | 배포 commit과 체크포인트, 유효 프레임·no-output 집계 규칙 제공. [동일 예측 분모 분해](audit/final-20261206/locata-populations.json) |
| 원저자 Gemma SFT·projector·LoRA·평가 script와 manifest | 126조건 외부 Table 3의 24셀 | 저자 asset 제공 후 [공식 셀 정의](research_baseline/paper_faithful/GEMMA_TABLE3_20261203.csv)로 대조 |
| RAMC RTTM·UEM·시험 목록, MSDWild 파이프라인 revision | 두 시스템 RAMC, Community-1 MSDWild | 저자 채점 구간·release 제공. [RAMC 판본 조사](audit/completion-20261203/diarizen/ramc-external-provenance.json) |
| 논문 실행과 연결된 AMI 평가 입력 또는 회의별 저자 산출물, DiCoW의 batch 명세, Dixtral 마이크·judge 설정 | 각각 LS-EEND 4조건, DiCoW NOTSOFAR, Dixtral 요약·QA | 기보유 동일 입력 비교·채점과 별개로 당시 공식 프로토콜 증빙 요청. 원장에 각 조건의 재현 명령과 개별 의존성 수록 |

등록 당시 BLOCKED 50행 중 공개 평가셋·공개 가중치로 끝까지 실행한 12행의 현재 상태는 PROTOCOL_UNVERIFIED다. 현재 BLOCKED_ASSET 18행과 BLOCKED_ACCESS 20행이 남는다. 동일 자료를 공유하는 행을 개별 장비 요청으로 합산하지 않는다. 실패한 개발 Gate, 현재 훈련 진척, 재실행 중인 부분 결과는 외부 자산 의존성에 포함하지 않는다.

## 공통 요청 수와 조건 수

외부 의존성은 제공자와 필요한 자료를 기준으로 19개 요청 묶음으로 집계한다. 접근 원장의 10개 묶음은 DIHARD III, CALLHOME Part 2, DIHARD II, Ego4D, REPERE, Mixer 6 CH4, LS-EEND Sim1–Sim8 혼합, PhaseCoder 1.5M 가중치, SPATEX fixed-4 가중치, Dixtral QA judge다. 추가 9개는 Nemotron 고메모리 장비, SPATEX variable 평가 실행 명세, PhaseCoder 6M 평가 manifest·scorer, Gemma SFT·adapter·projector·평가 묶음, DiCoW 논문 batch 명세, RAMC 평가 reference, MSDWild pipeline revision, LS-EEND AMI 원본 입력·평가 명세, Dixtral 요약 마이크·prompt·scorer다. 같은 자산을 기다리는 여러 조건을 한 번만 센다. 미공개 가중치는 저자 체크포인트 재현의 의존성이고, 로컬 재학습은 별도로 진행할 수 있다.

내부 미해결 작업은 10개 단위로 추적한다. SPATEX fixed-4와 variable dITD, PhaseCoder 1.5M·6M·Gemma, Nemotron 전 구간 streaming, LS-EEND AMI 차이, DiCoW batch 차이, Dixtral 반복 생성, DiariZen AISHELL-4다. Community-1 두 공개판의 화자 분할 차이는 490개 전수 대조로 확인했다. 이 수는 후속 조사를 배분하기 위한 작업 단위 수다.

### 저자 가중치 입수 직후의 무결성 검사

아래 두 명령은 새로 받은 자산을 저자가 지정한 경로에서 읽는다. SPATEX의 기존 reduced-retrain 평가 스크립트는 자체 validation으로 선택한 checkpoint를 읽으므로 저자 `97.pt`의 무결성 검사에는 다음 명령을 사용한다. `SPATEX_97`은 저자가 준 파일의 절대 경로다.

```bash
sha256sum "${SPATEX_97:?set the absolute path to the author checkpoint}"
.artifacts/env/spatex-gpu/bin/python -IB - "$SPATEX_97" <<'PY'
from pathlib import Path
import sys
tree = Path(".artifacts/src/spatex").resolve()
sys.path.insert(0, str(tree))
from pact.inference import load_model
model = load_model(str(tree/"configs/spatex_fixed4.json"), sys.argv[1], "cpu").eval()
print(type(model).__name__, sum(p.numel() for p in model.parameters()))
PY
```

PhaseCoder 1.5M이 공개 6M과 같은 Orbax StandardCheckpointer 포맷으로 제공되는 경우의 초기 검사다. `PHASE_SMALL`은 파일을 풀어 둔 checkpoint 디렉터리다. 입력 파일 목록과 SHA-256을 먼저 저장한다. 저자 형식이나 architecture가 다르면 먼저 저자 명세와 대응시킨다.

```bash
find "${PHASE_SMALL:?set the absolute path to the author checkpoint directory}" -type f -print0 | sort -z | xargs -0 -r sha256sum
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .artifacts/env/phasecoder-gpu/bin/python -IB - "$PHASE_SMALL" <<'PY'
from dataclasses import replace
from pathlib import Path
import sys
sys.path.insert(0, str(Path("recipes").resolve()))
import phasecoder_1p5m_retrain_20261202 as small
loader, hp, _, _ = small.import_official()
model = loader.load_model(checkpoint_path=Path(sys.argv[1]).resolve(), hparams=replace(hp.HParams(), **small.SMALL))
print(type(model).__name__)
PY
```

각 라이선스 corpus의 공식 파일명·입수 위치·조건 ID는 [접근 원장](evidence/ACCESS.md)에 있다. 일부 조건에는 실행 가능한 원래 명령이 없어 CSV의 original_commands가 비어 있다. 저자 manifest나 채점 script 자체가 필요한 조건은 그 자산의 형태와 인자를 확인해야 정확한 전체 실행 명령을 확정할 수 있다. 저자에게 보낼 자료 요청서는 저장소에만 보관했다.
