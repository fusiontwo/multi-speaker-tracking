# 일일 보고서 2026-11-29 (공식 baseline 재현, GPU 최적화)

작성 원칙: 모든 수치는 로그·기록 파일에서 직접 확인한 값입니다. 관측하지 않은 종료 시각이나 결과는 적지 않습니다. 추정값은 "추정"으로 표시합니다.
GPU·호스트 KPI 원자료: `.artifacts/logs/resource-sampler-20261129.csv` (12:25부터 15초 간격, `tools/resource_sampler.sh`), 커널 오류 기록: `.artifacts/logs/resource-sampler-20261129.kernel.log`.
GPU 실행 체인: `recipes/priority_chain_20261129.sh` (로그 `.artifacts/logs/priority-chain-20261129.log`).

## 0-6. 20:35 갱신 (사용자 지시 "DiCoW Completion & Verdict-Code Conflict Resolution")
- **결과표 충돌 수정안 준비 완료, 미적용**(`evidence/verdict-code-fix-20261129/`). 실제 `tools/`의 verdict 코드는 바꾸지 않았습니다. 별도 sandbox에서 CPU로만 수정하고 시험했습니다.
  - 수정 1: DiCoW AMI 조건의 PASS 근거를 공식 트리의 A/B whole-condition 기록 2개와 그 tree 기록(diar 조건은 driver 기록 2개도)으로만 인정합니다. 수정 트리의 짝 기록은 이력으로만 남고, PASS 근거로 쓸 수 없습니다. 기존 assertion을 지우거나 완화하지 않고 더 엄격한 공식 기록 검사로 바꿨습니다.
  - 수정 2: 결과표를 모두 쓰거나 하나도 쓰지 않습니다. 도중에 실패하면 6개 출력 파일을 실행 전 바이트로 되돌립니다.
  - 시험 결과:
    - 수정 전 실패를 재현했습니다.
    - 수정 후 exit 0이고, DiCoW 행만 바뀝니다(Strict 23).
    - negative test 23/23: 잘못된 run ID, 수정 트리 이력 B, A 누락, B 누락, 다른 checkpoint 또는 모델 폴더, 미완료 평가, 15/16 녹음, 오래된 tool이나 commit, 사후 변경된 기록, 점수 불일치, 같은 설치, diar driver 오류를 모두 거부합니다.
    - 실패를 주입했을 때 출력 7개가 바이트 단위로 같습니다.
    - READY 3개 모델의 scope 행과 entry는 재감사 binding과 같고, 바뀌는 것은 verdict 코드 해시 2개뿐입니다.
    - acceptance dry run의 승인 범위 실패 6건은 모두 코드 변경에서 예상되는 것입니다(frozen 스크립트 3, reuse 로그 1, READY binding 2).
  - 적용 시점: DiCoW 8개 조건이 끝난 뒤입니다. 적용, 결과표 재생성, 독립 감사(READY binding 재확인 1회), reuse, freeze, acceptance 순서로 진행하고, GPU 재추론은 하지 않습니다.
- **결과표에 아직 반영되지 않은 PASS는 따로 관리합니다**: `evidence/dicow-official-condition-status.md`(기록 파일에서 생성, SHA-256 포함). 지금 개별 검증 완료는 4/8입니다(LSMix-1 oracle, LSMix-1 DiariZen, LSMix-2 oracle, AMI SDM oracle).
- 임시 폴더에만 있던 증거는 저장소로 옮겼습니다: `evidence/maintenance-20261129/`(unit symlink 전후 목록, 디스크 사본 검증, mincore 측정 스크립트, gate dry run, 일부만 쓰인 결과표).

## 0-5. 20:18 갱신
- **DiCoW AMI SDM oracle: Strict PASS 확정. Strict PASS는 23 / 149(DiCoW 4/8)입니다.** A = B = 14.43004 (1-process, 측정값), 8-process 14.43449(a, b 모두), 논문 14.5, 둘 다 허용 오차 안입니다.
  - launcher 검증에서 처음으로 마지막 배치가 달랐습니다(TS3003d 화자 MTD012ME, 759 → 763 errors). 이때 도구의 re-score 경로에 결함 2개가 드러나 고쳤습니다(PROTOCOL.md 19:57). b는 a와 8-process hypothesis가 바이트 단위로 같았고, 이미 끝난 mini decode를 재사용해 CPU에서 re-score했습니다.
- **결정이 필요한 결함: 결과표 빌드가 멈춤.** 이 PASS 직후 큐의 tables 단계(`tools/results.py`)가 `tools/publish_protocol_audit.py:323`의 assert에서 멈췄습니다.
  - 공식 트리에서 AMI 조건이 PASS하면, 같은 짝 기록 파일에 대해 `results.py`는 수정 트리 run 이름을 요구하고, `publish_protocol_audit.py`는 공식 트리 기록 이름을 요구합니다. 데이터로는 둘을 동시에 만족시킬 수 없습니다.
  - 두 파일 모두 READY 3개 모델의 재감사 binding(verdict 코드 해시)에 묶여 있어 고치지 않았습니다. 고치면 세 모델의 binding을 감사자가 다시 확인해야 합니다(재추론은 필요 없음).
  - 실패한 실행이 일부만 다시 쓴 결과표 3개는 마지막 일관된 commit 버전으로 되돌렸습니다(차이는 DiCoW AMI SDM 행과 timestamp뿐). GPU 큐는 영향 없이 계속 진행합니다(LSMix-2 DiariZen driver a, 20:15:39~).
  - 권고: DiCoW 8개 조건이 끝난 뒤 DiCoW 승인 라운드에서 `publish_protocol_audit.py`의 DiCoW AMI 분기만 최소한으로 고치고(공식 트리 기록으로 확인), 같은 감사에서 READY 3개 모델 binding을 한 번만 다시 확인합니다. 그때까지는 조건별 값을 기록 파일에서 직접 보고합니다.

## 0-4. 19:37 갱신
- **DiCoW AMI SDM oracle: A = B = 14.43004 (12969/89875), 논문 14.5, 오차 −0.070**(b 19:36:05). 이 조건은 화자 item이 63개(홀수)라 launcher 검증(00:08 등록)이 끝나야 Strict PASS로 셉니다. launcher a가 19:36에 시작했습니다(설치당 약 0.37 h, 추정). 확정 Strict PASS는 22 / 149 그대로입니다.
- **tmpfs 잔여물 정리 완료**(19:36:02~19:36:05, 두 GPU lease를 잡은 상태, 정확한 경로 5개, 사용 중인 프로세스 0): 5개 모두 삭제했습니다(`evidence/inputs/tmpfs-leftover-cleanup-20261129.json`).
  - swap 사용 7.978 → 3.243 GiB(SwapFree 약 4.76 GiB), `/dev/shm` 11.93 → 6.81 GB, MemAvailable 49.15 → 49.20 GiB, Shmem 5.51 → 5.47 GiB.
  - 19:37 기준 Committed_AS 37.52 < CommitLimit 38.24 GiB, PSI memory some avg10 0.06.
- swappiness가 60이어서 Nemotron은 실행하지 않았고, DiCoW를 곧바로 재개했습니다. 경계 스크립트 v4(pid 283676, singleton lock)가 사용자의 변경을 기다립니다. 변경되면 다음 DiCoW 단계 경계에서 memory gate(19:32 등록)를 확인한 뒤에만 smoke test를 1회 실행합니다.

## 0-3. 19:25 메모리 위험 재평가 (MemAvailable만으로 판단하지 않음)
측정값: MemAvailable 45.6 GiB, MemFree 6.6 GiB, page cache 42.1 GiB(Inactive(file) 35.1, Active(file) 1.8, Dirty 0), AnonPages 5.7 GiB, Shmem 6.3 GiB(RAM)에 더해 swap에 약 8 GiB, SwapFree 0.01 / 8 GiB, Committed_AS 42.5 GiB > CommitLimit 38.2 GiB(overcommit 0, heuristic), PSI memory 0.00, oom_kill 0.
- 위험 요인:
  1. swap이 가득 차서 anon/tmpfs 페이지를 더 내보낼 곳이 없습니다. tmpfs 페이지는 버릴 수도 없어 RAM에 고정됩니다. 회수할 수 있는 것은 clean page cache뿐입니다.
  2. `vm.panic_on_oom=1`이라, OOM이 한 번만 나도 kernel panic과 재부팅으로 이어집니다. 진행 중인 decode도 잃습니다(재시작 안전 설계로 통과한 단계는 반복하지 않음).
  3. Committed_AS가 CommitLimit보다 큽니다. 할당을 거부하지는 않지만(heuristic), 프로세스가 약속받은 메모리를 실제로 쓰면 남은 여유가 빠르게 줄어듭니다.
  4. 큰 연속 호스트 할당이 실패할 수 있습니다. 16:54의 NVRM fallback이 그 예이고, Nemotron UVM eviction이 바로 이런 할당을 합니다.
  5. 순간적인 큰 할당은 15초 간격 sampler로는 보이지 않습니다.
- 완화: 다음 경계에서 tmpfs 정리로 swap 약 4.7 GiB를 확보합니다. 메모리를 많이 쓰는 작업은 동시에 시작하지 않습니다(acceptance 같은 CPU 작업도 GPU 작업과 겹치지 않게). Nemotron은 SwapFree ≥ 3 GiB일 때만 실행하고, guard(MemAvailable ≥ 6 GiB, swap 증가 ≤ 1 GiB)는 그대로 둡니다.
- 판단: 지금 측정값에서 OOM 징후는 없지만, swap이 가득 찬 상태와 panic_on_oom=1이 겹쳐 안전 여유가 평소보다 작습니다. 위험이 없다고 보지 않습니다.

## 0-2. 18:20 갱신
- **LSMix-1 DiariZen segment launcher 검증 통과**(a 18:16:08, b 18:16:16): 8-process 마지막 배치 [908-31957-0025 화자 1, 121-127105-0007 화자 0]의 hypothesis가 1-process 결과와 a, b 모두 같습니다. 따라서 **Strict PASS는 확정 22 / 149**입니다(DiCoW 3/8).
- DiCoW AMI SDM oracle a: 16/16 회의, tcpWER 14.43004 (논문 14.5)입니다. b는 18:16:28부터 실행 중입니다(추정 종료 약 20:15). A/B가 모두 끝나야 판정합니다.
- 첫 경계(18:16)의 tmpfs 정리는 RAM/tmpfs 기록 단계의 df 출력 해석 오류로 **삭제 전에 멈췄습니다**. 5개 경로는 그대로입니다. `recipes/tmpfs_cleanup_20261129.py`로 고쳐(statvfs 사용, 확인 항목은 같음) 다음 경계에서 실행합니다.
- swap이 거의 다 찼습니다(18:17 기준 7.996 / 8 GiB, MemAvailable 46.6 GiB). 원인은 tmpfs 페이지이고, swap이 가득 차 있으면 Nemotron의 swap 증가 guard가 의미를 잃습니다. 그래서 smoke test는 tmpfs 정리 뒤에만 실행합니다.
- swappiness가 60이어서 Nemotron은 실행하지 않았습니다. 경계 스크립트 v2가 다음 DiCoW 단계 경계에서 정리를 하고, 그때 swappiness가 1이면 smoke test를 실행합니다.

## 0-1. 18:15 갱신 (사용자 지시 "Execution Continuation & System Maintenance Approval")
- **Strict PASS 집계 정정: 확정 21 / 149 + 확인 대기 1.** `tools/status_levels.py`는 22를 계산하지만, DiCoW LSMix-1 DiariZen segment(1.7735)는 등록된 규칙(00:08, 하드웨어 때문에 생긴 차이는 전체 조건에서 동등해야 함)에 따라 8-process launcher 검증이 끝날 때까지 PROVISIONAL로 봅니다. status_levels.py를 고치면 READY 3개 모델의 재감사 binding(verdict 코드 해시)이 깨지므로, 코드는 그대로 두고 보고서와 card에서 정정합니다. 검증은 AMI SDM oracle a가 끝나는 경계(약 18:20)에 실행됩니다.
- DiCoW diar 조건의 sampler, padding, 배치 구성, 마지막 배치, 출력 집계 동등성: 공식 코드를 읽어 확인했습니다(PROTOCOL.md 18:12 note). diar 설정은 oracle 설정을 그대로 상속하고, 다른 점은 `use_diar`와 cut set뿐입니다. 남은 차이는 마지막 배치 하나이며, launcher 검증이 바로 그 배치를 decode합니다.
- 부팅 자동 시작 unit 25개 disable 완료(17:56, `--now` 없음):
  - 먼저 1개를 시험했고, 그 unit의 `.wants` 링크와 instance 링크 2개만 지워진 것을 확인한 뒤 나머지 24개를 진행했습니다.
  - 제거된 symlink는 25쌍(50개)이고, template 링크와 나머지 24개 unit은 그대로입니다. 의존성(RequiredBy)과 Also=는 없었습니다.
  - 지금 상태는 25개 disabled, 24개 enabled입니다. DiCoW 큐, launcher 검증, sampler는 영향을 받지 않았습니다.
  - 변경 전 symlink 목록은 scratchpad의 `units-backup/`에 백업했습니다.
- tmpfs 잔여물 5개는 삭제 조건을 모두 확인했고, 경계에서 지웁니다(`recipes/gpu_boundary_20261129.sh`).
  - 디스크 사본: `RELOCATED.json` inventory 해시와 비교했습니다. 3개는 정확히 일치합니다. Dixtral 환경 2개는 13:26 runtime 확인이 `runtime.json`의 python 경로를 다시 쓴 것(정확히 49 B) 외에는 모두 일치합니다.
  - 참조: 실행 중인 프로세스(fd, cwd, maps), symlink, 다른 연구 프로젝트를 포함한 ~/proj, ~/.config, 환경 설정, manifest(.gz 포함), frozen evidence, 부팅 후 작성된 artifact 파일 11,874개 모두에서 참조가 없습니다. root 프로세스는 권한상 확인하지 못했지만, 폴더가 yereum 소유 700 권한입니다.
- 16:54 NVRM 메시지(원문 2줄, KERN_WARNING = priority 4):
  - `NVRM: nvCheckOkFailedNoLog: Check failed: Out of memory [NV_ERR_NO_MEMORY] (0x00000051) returned from _memdescAllocInternal(pMemDesc) @ mem_desc.c:1359`
  - `NVRM: _kgmmuClientShadowFaultBufferPagesAllocate: Allocation failed with big page size, retrying with default page size`
  - CUDA context를 만들 때 fault buffer용 호스트 big page 할당이 실패했고, driver가 기본 page 크기로 재시도해 정상 처리했습니다. Xid나 오류가 아니라 경고입니다. 부팅 후 1회뿐이고 decode에는 영향이 없습니다. 호스트 메모리 단편화(§9.3)와 맞는 현상입니다.
- DiariZen card 문구 정정(18:05~18:08), freeze(18:08:34, `frozen_at`과 `git_head`만 바뀜), CPU acceptance(sandbox, 18:09~18:12) 결과 199/211, 승인 범위 실패 0, exit 0, 범위 밖 실패 12개는 run3와 같습니다.
  - 정정: 17:25 보고에서 "card는 freeze 해시에 포함된다"고 했는데 틀렸습니다. `BASELINES_FROZEN.json`은 card를 경로로만 참조합니다.
- Nemotron: 18:02에 기존 설정을 기록했습니다(swappiness 60, MemAvailable 45.15 GiB, swap 6.97 GiB 사용, PSI memory some avg60 0.54). 사용자가 `sudo sysctl -w vm.swappiness=1`을 실행하면 경계에서 smoke test를 1회 실행합니다(18:03 등록).

## 0. 12:16 시점 확인 사항 (실제 프로세스 기준)

- GPU: RTX 5080에서 PID 17856 하나만 실행 중이었습니다(`env/diarizen-independent` python `recipes/ami.py diarizen-v2 voxconverse`, 13.5 GiB, 사용률 97%). 두 GPU lease(`large-gpu.lock`, `dicow-second-gpu.lock`)는 flock 17853/17855가 잡고 있습니다. unit은 `strict-remediation-rest.service`, 부모는 17800 → 17802(SIGSTOP 상태, 11:55부터) → 17807(`remediation_diarizen_batch32.sh`)입니다.
- 대기 중: `strict-remediation-followup3/4`(DiCoW segment-driver 조건과 launcher 확인). 두 unit 모두 `remaining queue done` 줄이 나올 때까지 sleep 상태이며 GPU를 쓰지 않습니다.
- 호스트: RAM 60 GiB, MemAvailable 45~48 GiB, swap 8 GiB 중 5.6 GiB 사용(12:00의 1.9 GiB에서 증가, swap-in 0), `vm.swappiness` 60, `vm.panic_on_oom` 1. 디스크 여유는 172 GiB입니다.
- 부팅 후 커널 로그에 Xid, OOM, panic 기록이 없습니다.
- 재부팅: 11:40:50에 journal이 끊겼고(정상 종료 기록 없음), 11:45:21에 현재 부팅이 시작됐습니다. 원인은 기록되어 있지 않습니다.

## 1. 모델별 READY와 승인 범위 (17:25 갱신, `tools/status_levels.py` 16:54 계산 기준)
| 모델 | READY | 승인 범위 | 현재 상태 |
|---|---|---|---|
| pyannote Community-1 | **READY** (01:20) | AMI SDM/IHM, AISHELL-4 ch0, AliMeeting ch1, VoxConverse, AVA-AVD (6) | 6 PASS. 신규 추론 재검증 13:01, 바이트 동일 |
| Dixtral | **READY** (02:40) | LibriSpeechMix 1/2/3, Table 3 "QA+Summ ft" (3) | 3 PASS. 신규 추론 재검증 13:10, 바이트 동일 |
| DiariZen s80-md + v2 | **READY** (13:13 계산, 13:31 acceptance 통과, 사용자 승인 17:15 이전 수신) | AMI SDM, AliMeeting, NOTSOFAR-1 SC, MSDWild few.val, VoxConverse v0.3 × 2개 checkpoint (10) | 10 PASS(오늘 새로 1개), 재감사 VERIFIED |
| DiCoW v3.3 | 아님 | AMI SDM, AMI IHM-mix, LSMix 1, LSMix 2 × oracle/DiariZen segment (8) | 3 PASS(공식 트리, A = B), 5개 남음(약 20 GPU-h, 추정). AMI SDM oracle a 실행 중 |
| Nemotron 3 | 아님 | AMI SDM, AliMeeting Far × 4 latency (8) | 4 MISMATCH, 4 PROVISIONAL. unified-memory 경로 BLOCKED (resource) |
| LS-EEND | 아님 | 없음 | 4 MISMATCH. 저자 문의 필요 |
| SPATEX | 아님 | 없음 | 공식 평가 자산 미공개. Independent Reproduction |
| PhaseCoder | 아님 | 없음 | 공식 평가 자산 미공개 |

## 2. 집계 (149 조건 / 무료 공식 81 조건)
- **Strict PASS는 22 / 149이고, 무료 공식 범위 81개 중 22개입니다**(16:54 계산). 12:06에는 19, 13:13에는 20이었습니다. **BASELINE READY는 3 / 8 모델**입니다(MOSS와 ArrayDPS 제외).
- 조건별 상태(149개):
  - community: PASS 6, MISMATCH 1, PROTOCOL_UNVERIFIED 1, BLOCKED_ACCESS 4
  - diarizen: PASS 10, MISMATCH 2, BLOCKED_ACCESS 2, PROTOCOL_UNVERIFIED 2
  - dixtral: PASS 3, MISMATCH 2, BLOCKED_ASSET 3, BLOCKED_ACCESS 1, PROTOCOL_UNVERIFIED 1
  - dicow: PASS 3, PROVISIONAL 12, PARTIAL 3, NOT_STARTED 2
  - nemotron: MISMATCH 9, PROVISIONAL 11, BLOCKED_ACCESS 8, PROTOCOL_UNVERIFIED 4
  - lseend: MISMATCH 4, BLOCKED_ACCESS 5, BLOCKED_ASSET 8
  - spatex: BLOCKED_ASSET 12
  - phasecoder: BLOCKED_ASSET 7
  - 제외된 모델: moss PARTIAL 2, PROTOCOL_UNVERIFIED 3 / arraydps PARTIAL 12, BLOCKED_ASSET 6

## 3. 모델별 Paper / A / B / Error / Verdict
전체 표는 `OVERNIGHT_REPORT.md`의 generated 부분에 있습니다(`python3 tools/morning_report.py`로 다시 생성).

| 모델 | 조건 | Paper | A | B | 차이(A/B) | Verdict |
|---|---|---:|---:|---:|---|---|
| DiariZen s80-md | AMI SDM | 14.0 | 13.987 | 13.987 | −0.013 | PASS |
| DiariZen s80-md | AliMeeting | 12.5 | 12.485 | 12.485 | −0.015 | PASS |
| DiariZen s80-md | NOTSOFAR-1 SC | 17.9 | 17.888 | 17.888 | −0.012 | PASS (판단 필요: reference) |
| DiariZen s80-md | MSDWild few.val | 15.6 | 15.580 | 15.580 | −0.020 | PASS |
| DiariZen s80-md | VoxConverse | 9.2 | 9.187 | 9.187 | −0.013 | PASS |
| DiariZen v2 | AMI SDM | 13.9 | 13.921 | 13.921 | +0.021 | PASS |
| DiariZen v2 | AliMeeting | 10.8 | 10.745 | 10.745 | −0.055 | PASS |
| DiariZen v2 | NOTSOFAR-1 SC | 16.7 | 16.728 | 16.728 | +0.028 | PASS (판단 필요: reference) |
| DiariZen v2 | MSDWild few.val | 15.8 | 15.749 | 15.749 | −0.051 | PASS (판단 필요: CF7 UEM) |
| DiariZen v2 | VoxConverse | 9.1 | 9.162 | 9.162 | +0.062 | **PASS (오늘 신규)** |
| DiCoW | LSMix-1 oracle | 1.7 | 1.6963 | 1.6963 | −0.004 | PASS |
| DiCoW | LSMix-1 DiariZen segment | 1.8 | 1.7735 | 1.7735 | −0.027 | **PASS (오늘 신규, 14:28)** · 8-process 마지막 배치 확인 대기 |
| DiCoW | LSMix-2 oracle | 2.1 | 2.1444 | 2.1444 | +0.044 | **PASS (오늘 신규, 16:54)** · launcher: 짝수(5240), 동일 |
| Nemotron | AMI SDM 0.32 s | 12.95 | 13.392 | – | +0.442 | MISMATCH |
| LS-EEND | AMI (공식 `metrics.py`) | 20.76 / 20.97 / 16.66 | 21.213 / 21.568 / 17.597 | – | +0.45 / +0.60 / +0.94 | MISMATCH |

Community-1과 Dixtral 값은 변동이 없습니다(§1과 `BASELINE_CARDS.md`).

## 4. 오늘 새로 얻은 Strict PASS
- 14:28, DiCoW LSMix-1 DiariZen segment (공식 트리, 공식 segment driver): A = B = 1.77348 (942/53116), 논문 1.8, 오차 −0.027. driver는 a/b 각각 2620/2620.
  - 이 조건은 DiariZen 추정 화자 item이 2,629개(홀수)라 8-process launcher의 마지막 배치가 1-process와 다릅니다. 확인(17:18 등록)은 GPU lease를 기다리는 중이며, 결과는 DiCoW 승인 때 함께 보고합니다.
- 16:54, DiCoW LSMix-2 oracle (공식 트리): A = B = 2.14436 (2278/106232), 논문 2.1, 오차 +0.044. item 5,240개(짝수)라 launcher 배치가 1-process와 같습니다.
- 12:59, DiariZen v2 VoxConverse v0.3 test (batch 32): A = B = 9.161971, 논문 9.1, 오차 +0.062 (허용 0.10). RTTM 232개는 A와 바이트 단위로 같습니다.
  - 정정: 13:00 채팅 보고의 "A 9.16202"는 이전 batch 4 실행의 값이었습니다. batch 32에서 A와 B는 정확히 같습니다.
  - B는 재부팅으로 손상된 이전 시도를 대신해 빈 폴더에서 다시 실행했습니다(11:51:58~12:59:57).
  - 손상된 폴더는 `.interrupted-reboot-20261129-1140`으로 보존했고, 어떤 기록에서도 참조하지 않습니다(감사 확인).

## 5. 독립 감사와 acceptance
- **DiariZen 독립 재감사 Phase 2 (fresh-context 감사 에이전트, 13:13): VERIFIED 10/10, Critical 0, Major 0** (`audit/reaudit-diarizen/VERDICT.json`, `FINDINGS.md`).
  - 확인 내용: b32 폴더 20개가 완전하고 해시가 일치하며, 모든 `command.json`에 batch override가 없습니다.
  - 로그에 batch_size 32가 찍혀 있습니다. CPU에서 dscore로 다시 채점한 결과가 20개 폴더 모두 저장된 값과 정확히 같습니다.
  - A/B RTTM은 10쌍 모두 바이트 단위로 같고, 공유 inode가 없으며, 실행 시간도 겹치지 않습니다.
  - 신규 추론은 실제로 빈 폴더에서 batch 32 경로로 실행됐고, 결과가 바이트 단위로 같았습니다.
- **사용자 확인이 필요한 판단 항목** (승인에 포함됐고, card에 공개했습니다):
  1. NOTSOFAR-1 reference
     - CHiME-8 `chime-utils`로 정규화한 공식 challenge reference입니다. raw annotation 점수를 본 뒤에 채택한 것입니다.
     - 감사는 점수와 독립된 공식 근거가 있다고 판단했습니다. 정규화 코드가 공개되어 있고, DiariZen 학습 RTTM과 526/526 세션이 같습니다.
  2. CF7, NOTSOFAR-1/MSDWild/VoxConverse 채점 방식
     - release에 채점 명령이 없어 UEM 없이 dscore로 채점했습니다. 첫 실행부터 같은 방식이었습니다.
     - **whole-recording UEM을 쓰면 MSDWild v2가 15.694가 되어 허용 오차 밖으로 나갑니다(0.106).** s80은 15.523으로 허용 오차 안입니다. NOTSOFAR-1과 VoxConverse는 0.005 미만으로만 변합니다.
  3. CF2, 환경 차이
     - release의 torch 2.1.1 대신 torch 2.8을 씁니다. GPU 때문에 불가피한 변경이며, 동등성은 CPU 샘플로만 확인했습니다.
- **Acceptance 1차 (13:22, 감사 에이전트, sandbox): 211개 중 198개 통과.** 승인 범위 실패 1건, 범위 밖 실패 12건(RAMC/MSDWild reference provenance 등)입니다.
  - 승인 범위 실패는 `BASELINE_CARDS.md`의 DiariZen 항목이 아직 PROVISIONAL로 적혀 있던 것입니다. 승인 절차의 card 갱신을 빠뜨린 제 실수입니다.
  - 13:25에 card를 고쳤습니다. `reproduce.py`의 batch 32 명령에 recipe 환경변수(Minor 지적)도 추가했습니다.
  - 그다음 reuse(1324)와 freeze(13:27:29)를 다시 실행했습니다.
- **Acceptance 2차 (13:31, 감사 에이전트, sandbox): 211개 중 199개 통과, 승인 범위 실패 0건, exit 0** (`audit/reaudit-diarizen/acceptance_test_run2.log`). 범위 밖 실패 12건은 1차와 같습니다.
  - 승인 범위 통과 건수: community 55/55, dixtral 34/34, diarizen 70/70.
  - **DiariZen이 BASELINE READY로 확정됐습니다.**
  - 감사가 card의 문장 2개(Minor P2-CARD-WORDING)를 지적해 13:32에 고쳤습니다. 판정에는 영향이 없습니다.
- 모델별 승인 범위 통과 건수(1차): community 55/55, dixtral 34/34, diarizen 70/70. 실패 1건은 모델 공통 consistency 항목입니다.
- Reuse 검증: `reproduce-baselines-reuse-20261129-1314.log`와 `-1324.log` 모두 EXIT 0입니다. DiariZen b32 폴더 20개, Community-1, Dixtral이 포함됩니다.

## 6. 실제 사용한 GPU 시간과 KPI
(원자료: `resource-sampler-20261129.csv`, 12:25부터 15초 간격)

### 12:25~13:18 구간
- GPU 사용률 평균은 76.5%입니다. 15초 표본 210개 중 사용률 10% 미만은 37개(약 9분)였습니다.
- GPU compute 프로세스가 없었던 표본은 6개(약 1.5분)입니다. 결과표 갱신과 단계 사이 전환 구간입니다.
- 사용률이 낮았던 구간은 13:03~13:08입니다. Community-1 신규 추론 검증이 CPU 전처리를 하던 때입니다(load 약 11).
- VRAM 최대는 14,849 MiB, 온도 최대는 65 °C, 전력 최대는 281 W입니다. clock-event reason은 0으로, throttling이 없었습니다.
- 커널 로그에 Xid/OOM/panic/thermal 기록은 0건입니다.
- 호스트 MemAvailable 최솟값은 45.5 GiB였습니다.
- **swap이 13:15:47~13:16:17에 가득 찼습니다(SwapFree 0).**
  - 당시 MemAvailable은 49 GiB였고, swap-in은 13:16:32에 약 60k pages(약 0.23 GiB) 늘었습니다.
  - (19:25 정정) 당시 "page cache 여유가 있어 OOM 위험이 낮다"고 썼지만, MemAvailable만으로 OOM 위험을 판단할 수는 없습니다. §0-3의 위험 요인을 보세요. 13:30에 권고했던 swapoff/swapon은 17:25에 철회했습니다.

### 13:18~17:22 구간 (DiCoW 공식 트리 큐 단독 사용)
- GPU 사용률 평균은 72.0%(프로세스가 있는 표본만 72.6%)입니다. 15초 표본 968개 중 10% 미만은 11개입니다.
- GPU 프로세스가 없던 표본은 8개(약 2분)입니다. 14:28:33~14:29:19와 16:54:05~16:54:51, 두 번 모두 조건 사이의 결과표 갱신(각 47 s) 구간입니다.
- DiCoW는 1-process beam search라 사용률이 70%대에 머뭅니다. VRAM 최대 15,002 MiB(16,303 MiB 중)라 같은 GPU에 두 번째 작업을 동시에 올릴 수 없습니다. 동시 실행은 하지 않았습니다.
- 온도 최대는 63 °C, 전력 최대는 249 W입니다. clock-event reason은 968개 중 967개가 0이었고, 1개가 SW power cap(0x4) 순간 표본입니다.
- 호스트 MemAvailable 최솟값은 45.4 GiB입니다. SwapFree는 792~1,049 MiB 사이였습니다. 이 구간의 swap-out은 21,910 pages(약 86 MB), swap-in은 64,525 pages(약 252 MB)입니다.
- 커널 로그: 16:54:54에 `NVRM: nvCheckOkFailedNoLog: Check failed: Out of memory [NV_ERR_NO_MEMORY] ... _memdescAllocInternal` 1줄이 있습니다.
  - AMI SDM oracle a의 main.py가 시작한 직후입니다. decode 로그에 CUDA OOM이나 Traceback은 없고, 이후 정상 진행 중입니다(17:15 기준 7/32 배치). Xid, panic, host OOM-kill은 0건입니다.
- CUDA OOM 0, host OOM 0, Xid 0, panic 0, 재부팅 0, 중복 실행 0입니다.

### 이벤트별 소요 시간 (로그 기준)
- DiariZen v2 VoxConverse B: 11:51:58~12:59:57, 68 min.
- Nemotron smoke test: 13:00:51~13:01:11, 20 s, guard에 걸려 중단(FAILED).
- 신규 추론 검증: 13:01:11~13:12:20, 11 min.
  - Community-1 6개 경로, Dixtral, DiariZen b32 두 체크포인트 모두 바이트 단위로 같았습니다.
- DiCoW LSMix-1 DiariZen driver a: 13:12:20~13:15:11, 3 min. 2620/2620으로 통과했습니다.
- DiCoW LSMix-1 DiariZen decode a: 13:15:11~13:50:37 (35.4 min), driver b: 13:50:37~13:53:25 (2.8 min), decode b: 13:53:25~14:28:33 (35.1 min). 합계 1.27 h(추정 1.70 h).
- DiCoW LSMix-2 oracle a: 14:29:20~15:41:51 (72.5 min), b: 15:41:51~16:54:04 (72.2 min). 합계 2.41 h(추정 2.40 h). launcher a/b: 짝수, GPU 0.
- DiCoW AMI SDM oracle a: 16:54:51 시작, 실행 중. 17:15 기준 32 배치 중 7개, 배치당 약 205 s입니다(추정 종료 약 18:40, 관측 아님).

## 7. 제거한 중복 연산과 절약한 시간
- DiCoW follow-up queue 3과 4는 같은 줄을 기다렸다가 동시에 시작해 GPU lease를 두고 경쟁하는 구조였습니다. 이를 직렬 큐 하나로 합쳤습니다.
- driver와 launcher 단계는 통과 기록이 있으면 다시 실행하지 않습니다.
  - 재부팅 후 driver가 다시 돌면 GPU가 비결정적이라 cut set 해시가 바뀝니다. 그러면 이미 통과한 segment decode까지 다시 해야 하며, 최대 약 14 h(분석 에이전트 추정)를 잃을 수 있었습니다.
- LSMix-1 oracle A/B는 통과 기록을 재사용합니다. 다시 decode하지 않으므로 1.2 h를 아꼈습니다.

## 8. 모델별 남은 GPU 시간

### DiCoW 17:25 갱신 (실제 완료와 남은 시간)
실제 완료(공식 트리, A/B 각각 전체 조건 decode, 기록 확인): 3 / 8 승인 조건이 Strict PASS입니다.

| Condition | 상태 | A | B | 논문 | 실측 GPU-h | 남은 GPU-h (추정) |
|---|---|---:|---:|---:|---:|---:|
| LSMix-1 oracle | **PASS** (03:30) | 1.6963 | 1.6963 | 1.7 | 1.2 | 0 |
| LSMix-1 DiariZen segment | **PASS** (14:28) | 1.7735 | 1.7735 | 1.8 | 1.27 | launcher 확인 a/b 약 0.05 (lease 대기 중) |
| LSMix-2 oracle | **PASS** (16:54) | 2.1444 | 2.1444 | 2.1 | 2.41 | 0 (짝수, 확인 완료) |
| AMI SDM oracle | 실행 중 (a, 16:54~) | – | – | 14.5 | – | 약 3.9 (a 남은 1.35 + b 1.8 + launcher 0.74) |
| LSMix-2 DiariZen segment | 대기 | – | – | 3.1 | – | 약 2.6 (driver 2개 약 0.15 + decode 2개 약 2.4 + launcher 약 0.05) |
| AMI IHM-mix oracle | 대기 | – | – | 11.0 | – | 약 4.35 |
| AMI SDM DiariZen segment | 대기 | – | – | 18.6 | – | 약 4.9 |
| AMI IHM-mix DiariZen segment | 대기 | – | – | 15.2 | – | 약 4.3 |
| **합계** | | | | | | **약 20 GPU-h** (12:35 추정 22.6에서 완료분 3.7 h와 진행분을 빼고, AMI 배치 실측 205 s/배치로 다시 계산) |

- 추정입니다. 큐가 쉬지 않고 돌면 11-30 오후 1시 전후에 마지막 decode가 끝납니다(관측 아님). 그 뒤 독립 감사, freeze, acceptance가 이어집니다.
- AMI 조건 decode는 배치당 205 s(EN2002a pilot 198 s/배치)로, 12:35에 가정한 설치당 1.55 h보다 약 15% 느립니다.
- 표의 PROVISIONAL 값(예: AMI SDM oracle 14.43)은 수정 트리 값이라 공식 측정이 아닙니다. 공식 트리 decode가 끝나야 A/B 값이 생깁니다.

**DiariZen-segment 조건의 launcher 동등성 확인 (17:18 등록, 12:46 미해결 항목 해소)**
- release의 diar 모드에서는 dataset이 diarization cut set으로 만들어지므로, 배치 item은 공식 segment driver가 만든 추정 화자입니다(`src/data/local_datasets.py:640-648`, `:118`).
- `tools/dicow_launcher_batch.py`를 같은 구성으로 diar 조건까지 확장했습니다(oracle 경로는 변경 없음). 그 설치의 driver cut set(SHA-256 확인)과 whole-condition decode가 읽은 cut set이 같을 때만 실행합니다.
- `recipes/dicow_diar_launcher_20261129.sh`(로그 `.artifacts/logs/dicow-diar-launcher-20261129.log`)가 큐 옆에서 각 설치의 decode 통과를 기다렸다가 확인을 1회씩 실행합니다. mini decode는 두 GPU lease를 잡으므로 큐와 직렬입니다.
- item 수(CPU 측정): LSMix-1 DiariZen a/b 2,629(홀수, 확인 필요), LSMix-2 DiariZen 5,207(12:35 예측, 홀수), AMI SDM DiariZen 69(예측, 홀수), AMI IHM-mix DiariZen 74(예측, 짝수). 실제 수는 각 driver 결과로 다시 셉니다.
- `tools/results.py`와 `status_levels.py`는 launcher 기록을 읽지 않습니다. 그래서 DiCoW 독립 감사에서 8개 조건의 launcher 기록을 직접 확인하게 합니다.

### DiCoW (12:35 분석, 상세 근거는 `evidence/dicow-gpu-hours-20261129.md`)
- 남은 시간은 약 **22.6 GPU-h**(범위 19.4~26.2)로 추정합니다. 기존 추정은 34 h였습니다.
- 실측값:
  - LSMix-1 oracle a는 2140.7 s, b는 2122.2 s 동안 decode했습니다. 2620개 hypothesis 파일이 a와 b에서 바이트 단위로 같습니다.
  - AMI EN2002a 공식 트리 pilot은 395 s(배치 2개)였습니다.
  - DiariZen b32 AMI SDM은 19~20분 걸렸습니다.
- 축척 추정:
  - AMI 조건은 설치 1개당 1.4~1.75 h로 봤습니다. 회의별 상대 비용은 수정 트리 실행에서 측정한 값을 썼습니다.
  - LSMix-2는 설치 1개당 약 1.2 h입니다(30초 window 수 기준).
- 기존 34 h는 AMI 1개 설치를 3.5 h로 잡은 계산으로 보입니다. 이는 분석 에이전트의 추론이며, 계산 근거 문서는 없습니다.

| Condition | Oracle/Estimated | A 남음 | B 남음 | 추가 확인 | 합계 GPU-h | 연구 우선 |
|---|---|---:|---:|---|---:|---|
| LSMix-1 | Oracle | 0 (완료) | 0 (완료) | launcher: 짝수라 GPU 불필요 | 0 | 낮음 |
| LSMix-1 | DiariZen segment | 0.6 | 0.6 | driver 0.5 | 1.7 | 낮음 |
| LSMix-2 | Oracle | 1.2 | 1.2 | launcher: 짝수라 GPU 불필요 | 2.4 | 낮음 |
| LSMix-2 | DiariZen segment | 1.15 | 1.15 | driver 0.6 | 2.9 | 낮음 |
| AMI SDM | Oracle | 1.55 | 1.55 | launcher 0.74 | 3.84 | **높음** |
| AMI SDM | DiariZen segment | 1.6 | 1.6 | driver 0.66 | 3.86 | **높음** |
| AMI IHM-mix | Oracle | 1.6 | 1.6 | launcher 0.76 | 3.96 | **높음** |
| AMI IHM-mix | DiariZen segment | 1.65 | 1.65 | driver 0.66 | 3.96 | **높음** |

- 종류별 GPU-h:
  - 공식 whole-condition decode는 oracle 8.7, segment 10.0입니다.
  - 공식 segment-driver는 2.4입니다.
  - launcher 확인은 AMI 조건에서만 GPU를 쓰며 1.5입니다.
- 채점과 수정 트리 비교(`identical_to_modified_tree`)는 GPU lease를 반납한 뒤 CPU에서 파일만 비교합니다. 수정 트리로 다시 decode하는 작업은 큐에 없습니다.

**대안 비교 (사용자 결정 사항, 적용하지 않음)**

| 방식 | GPU-h | 절감 | 기존 Strict PASS/READY 기준 충족 |
|---|---:|---:|---|
| A. 현행: 모든 승인 조건을 A/B 모두 전체 decode | 22.6 | – | 예 |
| B. A는 전체, B는 대표 샘플만 독립 decode, A 출력은 B에서 재채점 | 12.1~13.4 | 9~10.5 h | **아니오** |
| C1. 같은 작업에서 회의 조건을 먼저 | 22.6 | 0 | 예 |
| C2. 회의 조건만, LSMix는 연기 | 약 15.6 | 약 7 h | 아니오 (READY 불가) |

- B는 샘플 밖에서 생기는 A/B 차이를 놓칩니다. 또 PROTOCOL.md의 "A와 B가 각각 전체 조건을 decode한다" 규칙을 바꾸는 것이라 사용자 승인 없이는 적용할 수 없습니다.

**적용한 실행 순서 (짧은 작업 우선, 12:46 등록, `recipes/dicow_official_queue_20261129.sh`)**
1. LSMix-1 DiariZen segment (누적 1.7 h)
2. LSMix-2 oracle (4.1 h)
3. AMI SDM oracle과 launcher (7.9 h)
4. LSMix-2 DiariZen (10.8 h)
5. AMI IHM-mix oracle과 launcher (14.8 h)
6. AMI SDM DiariZen (18.6 h)
7. AMI IHM-mix DiariZen (22.6 h)

조건 하나가 끝날 때마다 결과표를 다시 만듭니다. DiCoW READY에는 8개 조건 모두가 필요하므로, 오늘 자정 전 READY는 불가능합니다.

### 기타 모델
- **DiariZen**: 마지막 조건이 끝난 뒤 신규 추론 검증만 남았습니다. 약 1 h(Community-1, Dixtral 재검증 포함)입니다.
- **Nemotron**: smoke test가 통과하면 승인 범위 약 2 h(추정)와 나머지 unified-memory 조건이 남습니다. 실패하면 0 h(BLOCKED)입니다.
- **LS-EEND, SPATEX, PhaseCoder**: 공식 자산과 저자 답변을 기다리므로 GPU 할당은 0입니다.

## 9. 외부 자산과 사용자 개입이 필요한 항목

### 9.1 재부팅 보호 (사용자 승인 필요, 아직 실행하지 않음)
부팅 시 자동 시작되는 `official-speech@*` unit은 49개입니다. 오늘 쓰는 `strict-remediation-*` unit과 체인은 transient/detached라서 부팅 때 자동 시작되지 않습니다.
- 제외 대상 작업 25개입니다. 비활성화를 권장합니다.
  - ArrayDPS 10개
  - MOSS 6개
  - 수정 트리 DiCoW 9개
- 다음 명령은 실행하지 않았습니다:
  `systemctl --user disable official-speech@array-{independent,inputs,primary,remaining-independent,remaining-primary,score-independent,score-primary,score-remaining-independent,score-remaining-primary,verified-input-links}.service official-speech@moss-{aishell-independent,aishell-primary,ali-independent,ali-primary,independent,podcast-inputs}.service official-speech@dicow-{aligned-mixtures-primary,all-independent,ami-independent,ami-primary,lsmix1-independent,meetings-primary,mixture-masks-independent,mixtures-primary,noisy-primary}.service`
- 나머지 24개는 감사 이전 파이프라인 unit입니다. 그중 일부(msdwild-reference-inputs, ramc-inputs, rsl-test-audio, rsl-source-metadata, vox-* 안의 restore 단계)는 부팅 후 입력 데이터를 복원합니다. 그래서 일괄 비활성화는 권하지 않습니다.

### 9.2 외부 자산 재확인 (12:15~12:30, 읽기 전용, 발송 없음)
세 모델 모두 고정해 둔 확인 시점(02:50) 이후 공식 자료가 새로 나오지 않았습니다. 상태 변경은 없습니다.
- **SPATEX**: HEAD는 여전히 9d0cd2d5이고 tag, release, issue가 없습니다. `data/Testset/seg_2s/*`, scene manifest, fixed-4 checkpoint, 9~10채널 자산 모두 미공개입니다. 상태는 Independent Reproduction으로 유지합니다.
- **PhaseCoder**: HEAD는 여전히 7db2e47이고 checkpoint는 `checkpoints/v1`(6M encoder)뿐입니다.
  - 1.5M checkpoint, LOCATA/RSL2019 평가 ID, speech-frame 규칙, azimuth convention은 미공개입니다. Gemma 기반 전체 시스템도 공개되지 않았습니다.
  - OpenReview는 접근 차단 페이지 때문에 읽지 못했습니다.
- **LS-EEND**: HEAD는 여전히 adcdde13입니다.
  - issue #1~#31은 변동이 없습니다. Drive에 있는 checkpoint의 크기가 로컬 `ami.ckpt`와 같습니다(49,977,074 B).
  - 8 kHz 변환, 전처리 명령, 채점 프로토콜을 명시한 공식 자료는 없습니다. 8 kHz 변환은 처음으로 검증할 수 없는 단계일 뿐이며, 성능 차이의 원인으로 확인된 것은 아닙니다.
- `research_baseline/AUTHOR_REQUESTS.md`를 정리했습니다. 상태는 NOT SENT입니다.
  - LS-EEND 문의에 다음을 정확히 요청했습니다: 전처리 명령, 8 kHz resampling 구현(도구, 버전, 필터, 파라미터, dither), 평가 프로토콜(scorer, collar, overlap 처리, 회의 목록, max_speakers, oracle SAD).
  - 발송은 사용자 승인이 있어야 합니다.
- Ego4D 라이선스는 PENDING(키 대기) 상태입니다.

### 9.3 Nemotron: 비관리자 해결책 실패. 관리자 조치가 필요합니다 (사용자 결정)

**측정 결과 (13:01, 등록된 1회 시도)**
- 직전에 이 프로젝트 파일의 page cache를 해제했습니다. MemFree가 1.08 GiB에서 33.54 GiB로 늘었습니다.
- 그래도 oversubscribed 단계가 4.1 s 만에 swap-out 약 1.9 GiB(501,747 pages)를 일으켰습니다. swap 증가 1.73 GiB가 guard 1.0 GiB를 넘었습니다.
- 그동안 MemAvailable 최솟값은 38.55 GiB, swap-in은 19,156 pages(약 75 MB)였습니다.
- PCIe 전송량은 rx 2.22 GiB, tx 11.58 GiB, GPU 최대 사용량은 15,749 MiB였습니다. 종료 코드는 -15(guard 중단)입니다.
- default와 managed 단계는 정상 종료했습니다(allocator 활성 여부 판정은 마지막 단계가 중단되어 기록되지 않았습니다).

**해석**
- "page cache 때문에 생긴 burst reclaim"이라는 가설은 반증됐습니다. 여유 메모리가 33 GiB인데도 swap-out이 일어났기 때문입니다.
- cgroup 메모리 제한은 없고, NUMA node는 1개, `zone_reclaim_mode`는 0입니다.
- 원인 가설(검증 안 됨): UVM driver가 GPU eviction 중에 호스트 메모리를 할당하면서 reclaim이 일어납니다.

**상태**
- Nemotron unified-memory 조건(AMI SDM, AliMeeting Far, AMI MHM, AliMeeting Near)은 계속 **BLOCKED (resource)**입니다.
- 같은 시험은 반복하지 않았고, GPU는 바로 다음 작업으로 넘겼습니다.
- NOTSOFAR-1 SC의 speaker-counting MISMATCH는 그대로 보존합니다.

**17:19 재측정 (읽기 전용, DiCoW AMI SDM oracle a 실행 중)**
- MemAvailable 48.2 GiB, MemFree 3.3 GiB, page cache 49.0 GiB, Shmem 7.2 GiB, AnonPages 5.6 GiB입니다.
- swap 8 GiB 중 7.0 GiB 사용(SwapFree 1.05 GiB)입니다. 그런데 **프로세스가 가진 swap은 다 합쳐도 약 60 MB**입니다(chrome 26 MB, claude 20 MB 등).
  - 나머지 약 6.9 GiB는 tmpfs 페이지입니다. `/dev/shm`에 12 GiB, `/run/user/1000`에 2.1 GiB가 있습니다. 11:45 부팅 후 입력 복원이 만든 것입니다.
  - 그중 약 5.1 GiB는 참조되지 않는 잔여물입니다: `/dev/shm/.official-rsl2019-5vkzvqnm.partial-boot-restore-20261129-1145`(5.05 GB, 디스크 사본 83개 중 82개 파일만 있음) 등 5개 폴더.
- memory pressure(PSI) some/full avg10·60·300은 모두 0.00입니다. io pressure도 0.00입니다. vmstat 15초 동안 si/so는 0입니다.
- 부팅 후 누적: compaction stall 15,064회(fail 7,268), direct reclaim scan 2.67M pages입니다. 현재 Normal zone에는 order-9 블록 554개, order-10 블록 228개가 비어 있습니다.
- **13:01 기록에서 새로 읽은 근거**: oversubscribed 단계에서만 `pgmigrate_success` 371,625 pages(NUMA 이동 0)가 기록됐습니다. default와 managed 단계는 0입니다.
  - 즉 UVM eviction이 큰 연속 호스트 메모리를 요구할 때 compaction과 reclaim이 함께 일어나고, 그 reclaim이 anon/tmpfs 페이지를 swap-out한 것으로 보입니다(가설, 검증 안 됨). 여유 메모리가 33 GiB여도 swap-out이 생긴 사실과 맞습니다.
  - 이 경로는 `vm.swappiness`로 줄일 수 있지만, root 권한이 필요합니다. root 조치 없이는 시험 조건이 13:01과 같으므로 **재시도하지 않았습니다**.

**관리자 조치 후보 (17:25 갱신, 실행하지 않음)**
- 권장 순서: DiCoW 조건 경계에서 아래 A(필요하면 B)를 적용한 뒤 smoke test를 1회만 실행합니다. 실패하면 BLOCKED를 유지하고 바로 DiCoW를 이어서 실행합니다. 성공하면 Nemotron 승인 범위를 먼저 실행합니다(P2 > P4).
- A. `sudo sysctl -w vm.swappiness=1` — 체인이 끝나면 `sudo sysctl -w vm.swappiness=60`으로 되돌립니다. 재부팅해도 원래 값으로 돌아갑니다.
- B. (선택) smoke test 직전에 `sudo sysctl -w vm.compact_memory=1`을 실행합니다. 한 번 compaction해서 큰 연속 블록을 미리 확보합니다. 몇 초 CPU를 쓰고 데이터 위험은 없습니다.
- C. (root 불필요, 삭제 확인 필요) 위 tmpfs 잔여물 5개(합계 약 5.1 GiB)를 지우면 swap과 RAM 점유가 줄어듭니다. 디스크 사본은 그대로 남습니다. 삭제 승인을 받기 전에는 지우지 않습니다.
- **정정: 13:30에 권고한 1번 `swapoff/swapon`은 더 이상 권하지 않습니다.** swap에 있는 것은 거의 다 쓰지 않는 tmpfs 페이지입니다. 그래서 RAM 약 7 GiB만 다시 쓰게 되고, swap 증가량 guard에는 도움이 되지 않습니다.
- guard 완화는 여전히 권하지 않습니다.

**13:30 당시의 관리자 조치 후보 (기록용)**
1. `sudo swapoff /swap.img && sudo swapon /swap.img`
   - 효과: 현재 swap 5.6 GiB를 RAM으로 되돌려 guard 여유를 8 GiB로 만듭니다.
   - 위험: MemAvailable이 약 47 GiB라 데이터 위험은 없습니다. 1~2분간 디스크 I/O가 늘어납니다.
   - 이 조치만으로는 증가량 guard를 통과하지 못합니다.
2. `sudo sysctl -w vm.swappiness=1`을 실행하고, 체인이 끝나면 `sudo sysctl -w vm.swappiness=60`으로 되돌립니다.
   - 효과: anon page swap-out을 실제 메모리 부족 상황으로 제한합니다. 다만 이번 swap-out이 swappiness의 영향을 받는지는 **검증되지 않았습니다**.
   - 위험: 데이터 위험은 없고 재부팅하면 원래 값으로 돌아갑니다.
3. 1과 2를 함께 적용한 뒤 smoke test를 1회만 다시 시도합니다. 새 근거가 생기므로 재시도할 수 있습니다.
   - 통과하면 승인 범위(AMI SDM, AliMeeting Far × 4 latency × cu13/cu12)를 약 2 h(추정) 실행합니다.
4. guard(1 GiB swap 증가)를 완화하는 방안은 권하지 않습니다. swap 여유가 2.4 GiB뿐이고 `vm.panic_on_oom=1`이라, swap이 가득 차면 panic으로 재부팅될 위험이 있습니다.

**참고**
- 기존 Nemotron 값으로 보면 AMI SDM 0.32 s(A 13.392, 논문 12.95)와 0.64 s(A 13.176, 논문 13.06)는 이미 허용 오차 밖입니다. 카드 명령으로 다시 실행해도 READY가 될 가능성은 낮습니다(값이 바뀔지는 실행해야 알 수 있습니다).

## 10. 로컬 Git commit과 재실행 명령
- 브랜치 `baseline-community-ready`에 로컬 commit만 만들었습니다(push 안 함).
  - 기존: 58ce5e2a6 (Community-1 READY), 4aef5352d, 2220b21d0 (Dixtral READY), 97c55915c.
  - **89d5ebe7e: DiariZen READY (13:37).** `own/baseline` 파일만 포함했습니다.
  - 84cd65e88은 다른 세션이 만든 RECOVER-16 commit이며, 손대지 않았습니다.
- 재실행 명령:
  - READY 모델 reuse 검증: `python3 tools/reproduce.py --baselines`
  - 대표 샘플 신규 추론: `python3 tools/reproduce.py --baselines --fresh-sample` 또는 `python3 tools/fresh_sample_check.py community dixtral diarizen`
  - 고정(freeze): `python3 tools/reproduce.py --freeze`
  - DiariZen 전체 공식 재현(빈 폴더에서 실행): `bash recipes/remediation_diarizen_batch32.sh`
  - DiCoW 남은 공식 조건: `setsid nohup bash recipes/dicow_official_queue_20261129.sh >> .artifacts/logs/dicow-official-queue-20261129.log 2>&1 < /dev/null &`
  - Nemotron 재시도(관리자 조치 이후): `flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock bash -c 'python3 tools/release_own_page_cache.py && python3 -u tools/nemo_managed.py smoke cu13'`

## 11. 진행 중인 실험과 다음 실행 순서 (17:25)
- GPU: DiCoW 공식 트리 큐(`recipes/dicow_official_queue_20261129.sh`)가 AMI SDM oracle a를 실행 중입니다(16:54:51 시작, 17:15 기준 7/32 배치).
- 큐 옆에서 `recipes/dicow_diar_launcher_20261129.sh`가 LSMix-1 DiariZen launcher 확인 a의 GPU lease를 기다리고 있습니다(수 분짜리 mini decode).
- 다음 순서(짧은 작업 우선, 변경 없음): AMI SDM oracle b → launcher a/b → LSMix-2 DiariZen → AMI IHM-mix oracle과 launcher → AMI SDM DiariZen → AMI IHM-mix DiariZen. DiariZen-segment 조건마다 launcher 확인이 decode 통과 직후 이어집니다.
- 예상 시점(추정, 관측 아님): AMI SDM oracle a 약 18:40, b와 launcher 약 21:20, LSMix-2 DiariZen 약 00:00, 큐 전체 11-30 오후 1시 전후.
- 8개 조건이 모두 끝나면: 독립 감사(launcher 기록 8개 포함) → BASELINE_CARDS 갱신 → reuse → freeze → acceptance → 별도 로컬 commit 순서로 진행합니다.
- DiCoW 승인 전에 고칠 항목: `tools/fresh_sample_check.py`와 `tools/reproduce.py`의 DiCoW 항목이 아직 수정 트리를 가리킵니다. 공식 트리 경로로 바꾼 뒤 신규 추론 검증을 1회 실행합니다.
- 사용자가 Nemotron 관리자 조치(§9.3 A)를 적용하면 DiCoW 조건 경계에서 smoke test를 1회만 다시 시도합니다.
- Community-1, Dixtral, DiariZen은 승인 상태를 유지합니다. 새 결함이 발견되지 않는 한 재추론이나 재감사를 하지 않습니다. DiariZen의 제한 사항(NOTSOFAR-1 reference, MSDWild UEM, torch 2.8)은 §5와 `BASELINE_CARDS.md`에 그대로 둡니다.
  - card 문구 중 "as the release's own scoring does"(CF7)는 공식 프로토콜과 완전히 일치한다고 읽힐 수 있습니다. card는 freeze 해시에 포함되므로 지금은 고치지 않습니다. DiCoW 승인 때 card와 freeze를 어차피 다시 만드니, 그때 "release에 채점 명령이 없어 공개된 공식 프로토콜과 완전히 일치하는 것은 아님"을 한 줄로 명시하겠습니다(DiariZen 판정에는 영향 없음).
