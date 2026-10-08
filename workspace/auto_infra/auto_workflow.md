# 연구 실험 기록·보관 워크플로우

## End-to-end: 내 실험 한 번 돌리고 복원하기

**설정 작성 → 코드·설정 커밋 → 실행 → GitHub 확인 → 해석 기록 → 체크포인트 복원.**

현재 PC는 설치·저장소·5분 주기 동기화 설정이 끝나 있습니다. 아래는 직접 작성한 `train.py`, `inference.py`, `evaluate.py`를 연결하는 예시입니다. 파일명과 인자는 본인 코드에 맞게 바꾸세요.

**① `workspace/`에서 연구용 conda/venv를 활성화하고 템플릿을 복사합니다.**

```bash
cd /home/yereum/proj/multi-speaker/workspace
cp auto_infra/workflows/baseline.example.toml auto_infra/workflows/baseline.toml
```

**② `baseline.toml`에서 아래 항목만 먼저 채웁니다.**

| 항목 | 넣을 내용 |
| --- | --- |
| `name`, `purpose` | 실험 이름과 이번에 확인할 가설 |
| `data_version`, `metric_version` | 데이터·분할 버전과 평가 방식 버전 |
| 각 단계의 `command` | 본인의 학습 → 추론 → 평가 명령 |
| `inputs`, `required_outputs` | 보관할 설정·lockfile과 반드시 생성돼야 할 산출물 |

**출력 규칙 두 가지:** 체크포인트·추론 결과는 `{artifacts}` 아래에, 최종 점수는 `{metrics}`에 `{"wer": 0.123, "der": 0.087}` 같은 JSON으로 저장합니다. 템플릿에서는 `checkpoints/best.pt`가 필수입니다.

**③ 실행할 코드·설정을 커밋하고 실행합니다.**

```bash
# 실제 사용하는 코드·설정 파일을 모두 포함하세요.
git add -- train.py inference.py evaluate.py
git add -A -- auto_infra
git commit -m "Add baseline A experiment"

bash auto_infra/scripts/exp validate auto_infra/workflows/baseline.toml
bash auto_infra/scripts/exp run auto_infra/workflows/baseline.toml
```

실행 화면의 **`RUN_ID=...` 값을 복사**하세요. 실행 후 로그·점수·산출물 저장, DVC 전송, GitHub 기록·비교표 갱신까지 자동으로 이어집니다.

**④ 보관 완료를 확인하고 해석을 남긴 뒤, 파일을 복원합니다.**

```bash
bash auto_infra/scripts/exp status
# 해당 실행이 succeeded / uploaded / records-synced 이면 완료

experiment_run_id="위에서_출력된_RUN_ID로_교체"
bash auto_infra/scripts/exp note "$experiment_run_id" --text "기준 성능 확보. 다음 실험은 augmentation 추가."
bash auto_infra/scripts/exp restore "$experiment_run_id"
```

- **결과 표:** [GitHub experiment-records](https://github.com/fusiontwo/multi-speaker-tracking/tree/experiment-records)
- **복원된 파일:** `auto_infra/.workflow/restored/<RUN_ID>/artifacts/`
- **전송만 실패했다면:** `bash auto_infra/scripts/exp sync`로 재시도합니다. 학습을 다시 돌릴 필요는 없습니다.
- **새 metric으로 다시 평가하려면:** 아래 6절의 평가 템플릿을 수정·커밋한 뒤 `run ... --parent <RUN_ID>`로 새 평가 기록을 만듭니다.

---

모델, 학습, 추론, metric 코드는 직접 작성합니다. 이 도구는 TOML에 적은 명령을 순서대로 실행하고, 설정·로그·결과·체크포인트를 기록해 DVC 저장소와 GitHub에 보관합니다.

- 코드 저장소: https://github.com/fusiontwo/multi-speaker-tracking
- 실험 기록: https://github.com/fusiontwo/multi-speaker-tracking/tree/experiment-records
- 서비스 요금이 필요한 계정은 사용하지 않습니다. 실행·동기화·리포트 생성은 연구실 PC에서 수행합니다.
- GitHub Actions, W&B, GPU 스케줄러는 이 구성에 필요하지 않습니다.

자동화 관련 파일은 모두 `workspace/auto_infra/`에 모아둡니다. 사용자 명령의 실행 기준 경로는 `workspace/`입니다.

## 현재 저장 구조

| 위치 | 내용 |
| --- | --- |
| Git 기본 개발 브랜치의 `workspace/auto_infra/` | 자동화 도구·템플릿·설명서 (연구 코드는 workspace의 원하는 위치) |
| GitHub `experiment-records` 브랜치 | 모든 실행의 manifest, notes, DVC 포인터, 비교표, CSV |
| GitHub `experiment-source/<commit>` 태그 | 각 실험이 사용한 원본 코드 커밋 |
| `workspace/auto_infra/.workflow/runs/<run_id>/artifacts/` | 실행 중/완료된 체크포인트·추론 결과·로그·설정 사본 |
| `workspace/auto_infra/.workflow/.dvc/cache/` | DVC 콘텐츠 캐시 |
| `~/.local/share/experiment-store/multi-speaker-workspace/` | 현재 DVC 저장 위치 |

**현재 DVC 저장소는 같은 PC의 로컬 디스크입니다. 별도 서비스 요금은 없지만 디스크 고장에 대비한 외부 백업은 아닙니다. GitHub에는 대용량 파일 대신 정확한 버전을 가리키는 포인터가 올라갑니다.** 로컬 원본·DVC 캐시·저장소 때문에 추가 디스크 공간이 필요할 수 있습니다. 파일은 자동 삭제하지 않습니다.

## 1. 처음 설정 / 다른 PC에서 설치

현재 PC에는 전용 `auto_infra/.workflow-venv`와 로컬 저장소가 설정되어 있습니다. 새 설치에는 Python 3.11+, Git, GitHub push 권한이 필요합니다.

```bash
cd /path/to/multi-speaker-tracking/workspace
bash auto_infra/scripts/setup-workflow.sh

# NAS나 외장 디스크가 있으면 실제 마운트 경로를 지정합니다.
bash auto_infra/scripts/setup-workflow.sh /mnt/nas/multi-speaker-store
```

도구용 가상환경은 연구용 Python 환경과 분리됩니다. **단계의 `python` 명령은 실행할 때 활성화한 conda/venv 환경을 그대로 사용합니다.** 도구용 가상환경을 직접 활성화할 필요는 없습니다.

저장 위치 등 PC별 설정은 Git에 올라가지 않는 `auto_infra/.workflow/settings.json`과 `auto_infra/.workflow/.dvc/config.local`에 저장됩니다. 같은 프로젝트를 다른 PC에 설치할 때는 **기존 데이터가 실제로 있는 저장소**를 지정해야 과거 파일을 복원할 수 있습니다.

## 2. 내 코드 연결

```bash
cp auto_infra/workflows/baseline.example.toml auto_infra/workflows/baseline.toml
```

`auto_infra/workflows/baseline.toml`의 목적·데이터 버전·평가 버전·명령을 본인 코드에 맞게 수정합니다. `[[steps]]`는 원하는 만큼 넣고 이름과 명령 배열만 지정하면 됩니다.

```toml
name = "baseline-a-seed42"
purpose = "고정된 데이터 분할에서 baseline A의 기준 성능 측정"
data_version = "dataset-v1/split-v1"
metric_version = "evaluation-v1"
seed = 42
tags = ["baseline"]
code_paths = ["."]
inputs = ["configs/baseline.yaml", "requirements.txt"]
required_outputs = ["checkpoints/best.pt", "checkpoints/last.pt"]
expect_metrics = true

[[steps]]
name = "train"
command = ["python", "train.py", "--config", "configs/baseline.yaml", "--output-dir", "{artifacts}/checkpoints"]

[[steps]]
name = "evaluate"
command = ["python", "evaluate.py", "--checkpoint", "{artifacts}/checkpoints/best.pt", "--output", "{metrics}"]
```

위 `train.py`, `evaluate.py`, `configs/baseline.yaml`, `requirements.txt`는 사용자가 만드는 파일입니다. 템플릿은 해당 CLI 규격을 강제하지 않습니다. 사용자의 기존 명령에 맞게 배열을 바꾸면 됩니다. 기존 shell 파이프라인을 쓰려면 `command = ["bash", "my_pipeline.sh", "{artifacts}"]`처럼 연결하세요.

| 치환 문자열 | 의미 |
| --- | --- |
| `{artifacts}` | 이번 실행의 산출물 디렉터리 절대 경로 |
| `{metrics}` | `{artifacts}/metrics.json` |
| `{run_id}` | 충돌을 피하도록 자동 생성한 실행 ID |
| `{run_dir}` | 해당 실행의 로컬 기록 디렉터리 |
| `{workspace}` | 프로젝트의 `workspace/` 절대 경로 |
| `{parent_artifacts}` | `--parent`로 지정하고 복원한 과거 실행의 산출물 |

동일한 값은 `EXP_ARTIFACT_DIR`, `EXP_METRICS_PATH`, `EXP_RUN_ID`, `EXP_RUN_DIR` 환경변수로도 전달됩니다. 모든 단계는 `workspace/`를 작업 디렉터리로 사용하며, 셸 확장을 자동 적용하지 않습니다. 단계 명령은 foreground로 실행하고 완료될 때까지 기다려야 합니다.

**보관하려는 모든 파일은 `{artifacts}` 아래에 저장하세요.** 바깥 경로의 파일은 자동 수집하지 않습니다. 체크포인트 저장 빈도, best/last 선정, optimizer 상태 저장은 사용자 코드가 담당합니다. 심볼릭 링크 대신 실제 파일을 저장하세요.

최종 metric 파일은 다음처럼 유한한 숫자를 값으로 갖는 평탄한 JSON입니다. metric 이름과 개수는 자유롭습니다.

```json
{"wer": 0.123, "der": 0.087, "inference_seconds": 42.1}
```

metric이 없는 전처리 작업은 `expect_metrics = false`로 설정하세요. 결과가 필요한 작업에서 metric 파일이 없거나, `required_outputs`가 빠졌거나, NaN/Infinity가 있으면 검증 실패로 남깁니다.

`seed`는 기록용입니다. 실제 난수 시드 설정은 사용자 코드와 명령에 반영해야 합니다. `data_version`도 데이터 내용을 자동 해싱하는 기능이 아니므로 데이터/분할의 고정된 버전 ID 또는 해시를 기입하세요. `inputs`에는 사용한 작은 설정·의존성 lockfile을 넣습니다(파일당 1 MiB 이하). 실제 적용한 전체 설정을 코드에서 `{artifacts}/resolved-config.yaml` 등에 내보내면 함께 보관됩니다.

## 3. 기록을 남기며 실행

재현할 코드와 설정을 **실행 전에 커밋**합니다. 도구는 선언된 소스 경로에 커밋되지 않은 파일이 있으면 시작하지 않습니다.

```bash
# 실제 작성한 코드·설정 경로만 지정합니다.
git add train.py evaluate.py configs/baseline.yaml requirements.txt auto_infra/workflows/baseline.toml
git commit -m "Add baseline A experiment"

# 연구에 사용할 conda/venv를 활성화한 상태에서:
bash auto_infra/scripts/exp validate auto_infra/workflows/baseline.toml
bash auto_infra/scripts/exp run auto_infra/workflows/baseline.toml
```

다른 경로의 코드도 사용하면 `code_paths = [".", "../practice/my_baseline"]`처럼 포함하고 해당 코드도 커밋하세요. 무시된 외부 패키지·설치 환경까지 자동 스냅샷하지 않으므로 lockfile이나 환경 명세를 `inputs`로 남겨야 합니다. 실행 도중 코드나 HEAD를 바꾸면 재현성 검증 실패로 처리합니다. 실행과 동시에 다른 코드 작업을 하려면 별도 Git worktree를 사용하세요.

실행 시 `RUN_ID=...`가 출력됩니다. 이후 단계별 stdout/stderr를 화면과 로그에 함께 기록합니다. 실패한 단계에서 멈추고, 실패 시점까지 생성된 파일도 보관합니다. Ctrl+C/SIGTERM은 실행 프로세스 그룹에 종료를 전달하며, 강제 종료 흔적은 다음 `sync`에서 회수합니다. 이미 백그라운드로 분리한 별도 프로세스는 관리 대상이 아닙니다.

완료 후 자동으로:

1. 결과·필수 산출물·코드 상태를 검증합니다.
2. DVC로 산출물 버전을 고정합니다.
3. DVC 저장소로 전송하고 상태를 확인합니다.
4. GitHub 기록 브랜치와 원본 코드 태그를 원자적으로 push합니다.
5. Markdown 비교표와 CSV를 갱신합니다.

현재 체크아웃 브랜치, 작업 파일, 스테이징 영역은 동기화가 변경하지 않습니다. 개발 브랜치의 코드를 `main`에 병합하거나 push하는 과정은 사용자가 관리합니다. 실험에 쓰인 코드 커밋은 별도 태그로 자동 보존됩니다.

## 4. 결과 조회·해석·전송 재시도

```bash
bash auto_infra/scripts/exp status
bash auto_infra/scripts/exp report
bash auto_infra/scripts/exp note RUN_ID --text "augmentation 추가 후 WER 감소. 다음에는 seed를 바꿔 확인."
bash auto_infra/scripts/exp sync
```

GitHub의 `experiment-records` 브랜치 README에서 전체 실행을 보고, 각 실행의 `notes`와 `manifest.json`으로 들어가면 됩니다. 원래 개발 브랜치 README에는 실험 표를 덮어쓰지 않습니다. 로컬 보고서는 `auto_infra/.workflow/reports/README.md`, CSV는 `auto_infra/.workflow/reports/results.csv`입니다.

`status`는 **실행 상태 / 산출물 상태 / Git 기록 상태**를 별도로 표시합니다. `succeeded + uploaded + records-synced`가 모두 나와야 정상 실행과 보관이 끝난 것입니다. `failed + uploaded + records-synced`는 실패 실험 자체는 빠짐없이 보관했다는 뜻입니다. DVC 전송 실패 시에도 GitHub 연결이 가능하면 실패 사유를 포함한 메타데이터를 먼저 기록합니다.

네트워크 오류는 로컬 결과를 삭제하지 않습니다. `sync`를 반복해도 같은 실험을 새로 만들지 않습니다. 명령 종료 코드는 정상 `0`, 학습 명령 실패는 해당 코드, 결과 검증 실패 `65`, 중단 `130`, 실행 성공 후 동기화 대기 `3`, 설정/도구 오류 `2`입니다. 전송 대기만 있는 경우에는 학습을 다시 돌리지 말고 `sync`하세요.

이미 고정된 산출물을 수정하면 업로드 시 거부합니다. 새 평가·새 학습은 새 run으로 남기고, 연구 해석은 `note`로 추가하세요.

## 5. 5분마다 자동 재시도

```bash
bash auto_infra/scripts/exp timer install
bash auto_infra/scripts/exp timer status
# 중지/제거:
bash auto_infra/scripts/exp timer remove
```

Linux 사용자 systemd timer가 5분마다 `sync`를 실행합니다. 진행 중 기록 갱신, 중단 실행 회수, 전송 재시도, 결과 표 갱신만 수행하며 학습을 자동 재실행하지 않습니다. 로그 확인 명령은 `timer status` 출력에 나옵니다. 사용자 systemd 세션이 살아 있어야 동작합니다. 로그아웃 후 실행 여부는 시스템의 user lingering 설정에 따릅니다.

SSH 연결을 끊어도 학습을 유지하려면 tmux 안에서 `run` 명령을 실행하세요. timer는 실행 중인 학습 프로세스를 대신 유지하지 않습니다.

## 6. 체크포인트 복원·새 metric 추가

```bash
bash auto_infra/scripts/exp restore RUN_ID
```

GitHub의 포인터를 가져와 **빈 DVC 캐시에서 실제 저장소를 읽고**, 복원한 파일의 해시를 검증합니다. 복원 위치는 `auto_infra/.workflow/restored/RUN_ID/artifacts/`입니다. 기존 경로는 덮어쓰지 않습니다. 다른 위치가 필요하면 `--dest /path/to/new-directory`를 지정하세요.

```bash
cp auto_infra/workflows/evaluate.example.toml auto_infra/workflows/evaluate-v2.toml
# 명령, 데이터 버전, 새 metric 버전을 수정한 후 커밋
git add evaluate.py auto_infra/workflows/evaluate-v2.toml
git commit -m "Add evaluation protocol v2"
bash auto_infra/scripts/exp run auto_infra/workflows/evaluate-v2.toml --parent RUN_ID
```

새 결과는 원래 결과를 덮어쓰지 않으며 `parent_run_id`로 연결됩니다. 저장된 prediction만으로 계산할 수 있으면 평가만 실행하고, 추가 정보가 필요하면 checkpoint로 추론하는 단계를 추가하세요. 학습 재개도 사용자 코드의 resume 옵션에 `{parent_artifacts}/checkpoints/last.pt`를 전달하는 새 workflow로 기록합니다.

## 7. NAS·SSH 저장소로 옮길 때

먼저 과거 실행의 로컬 산출물과 DVC 캐시를 유지한 상태에서 새 저장 위치를 설정합니다.

```bash
# 기존 NAS/외장 디스크: 마운트한 다음 설정
bash auto_infra/scripts/exp init --storage /mnt/nas/multi-speaker-store
bash auto_infra/scripts/exp sync

# 이미 보유한 다른 서버: SSH 키 인증을 먼저 설정한 다음
auto_infra/.workflow-venv/bin/python -m pip install 'dvc[ssh]==3.67.1'
bash auto_infra/scripts/exp init --storage ssh://user@server/absolute/path/multi-speaker-store
bash auto_infra/scripts/exp sync
```

저장 위치가 바뀌면 이전 동기화 영수증을 그대로 믿지 않고 모든 로컬 실행을 새 저장소로 다시 전송합니다. 다른 PC에서만 보관한 과거 실행, 이미 로컬에서 삭제한 실행은 새 위치로 자동 이관되지 않습니다. 그런 경우에는 이전 저장소에서 먼저 복원해야 합니다. 대표 실행을 `restore --dest 새경로`로 검증하기 전에는 이전 저장소를 삭제하지 마세요. 로컬 저장소의 표식 파일이 사라지면 마운트 누락으로 간주해 진행을 멈춥니다.

## 워크플로우 자체 점검

ML 모델 없이 아주 작은 합성 파일로 기록·전송·복원을 확인합니다.

```bash
bash auto_infra/scripts/exp run auto_infra/workflows/storage-check.toml
bash auto_infra/scripts/exp restore 위에서_출력된_RUN_ID

# 임시 Git 원격 저장소와 실제 DVC를 사용하는 통합 테스트
auto_infra/.workflow-venv/bin/python -m unittest discover -s auto_infra/tests -v
```

비밀키·토큰은 Git이나 workflow 명령 인자에 넣지 말고 Git/SSH의 기존 인증 설정을 사용하세요. 환경변수 전체를 수집하지 않지만 사용자의 스크립트가 출력한 로그는 그대로 보관됩니다.
