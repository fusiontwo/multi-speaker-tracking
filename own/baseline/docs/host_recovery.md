# 2026-11-22 05:14 KST 비정상 재부팅과 실험 복구

EFI에 남은 커널 패닉 20조각을 현재 부팅의 systemd-pstore 저널 FILE 필드에서 복원했다. 커널이 시스템 전체 메모리 고갈과 panic_on_oom 설정을 패닉 사유로 직접 기록했다. 페이지 할당에 실패한 시점의 호출 스택은 PID 1 systemd에 속한다. 이 스택은 메모리 압박을 일으킨 단일 프로세스를 특정하지 않는다. 05:10:08의 MemAvailable은 5.72 GiB, 스왑 사용률은 99.98%였다. 커널의 panic 재시작 지연은 10초이며 새 부팅은 05:15:19에 시작했다. 부팅 시 CF9 리셋 기록, EFI 패닉 및 직전 sysstat 표본은 각각 별도의 증거다. [EFI 원문](../results/logs/host_incident_20261122/efi_kernel_panic.txt) · [sysstat](../results/logs/host_incident_20261122/sysstat.txt) · [Linux 커널 OOM 설정](https://docs.kernel.org/admin-guide/sysctl/vm.html#panic-on-oom)

이전 실행에서는 여러 추론·학습·디코딩 프로세스가 동시에 메모리를 사용했고 원 LibriSpeech 132,553개 파일을 RAM 파일시스템에 두었다. 두 원 아카이브의 기존 검증과 각 파일의 SHA256은 디스크에 남아 있다. 재부팅 직후 실제 경로에서 사라진 FLAC은 30,481,306,354바이트였다. 같은 시점에 완료 경로를 확인한 범위는 PATSE 수식 7 추론 225/260녹음, SpatialNet 원 LibriCSS 시험 2,886/4,479발화, NOTSOFAR 연속 전사 23/129회의였다. [복구 시점 기록](../results/logs/host_incident_20261122/boot_audit.json)

## 현재 실행 방식

단일 사용자 systemd 서비스가 작업을 하나씩 실행한다. 하위 디코더와 GPU 작업을 포함한 cgroup 전체에 MemoryHigh 18 GiB, MemoryMax 24 GiB, MemorySwapMax 512 MiB와 CPU 사용 한도를 적용한다. 처음에는 3.5코어 상당을 할당했다. 원 Kaldi 디코더에서 2,637회 중 1,001회 CPU 스로틀링이 발생했고 CPU 49°C·가용 RAM 44 GiB를 확인했다. 12시 18분경 CPU 한도를 6.5코어 상당으로 조정했다. [변경 시점과 해당 녹음](../results/logs/host_incident_20261122/cpu_quota_change.json) 진입 시 가용 RAM 16 GiB·스왑 2 GiB·작업 디스크 3 GiB·공유 메모리 여유 5 GiB를 확인한다. 실행 중에는 10초 주기로 확인하며 RAM 10 GiB·스왑 1 GiB·디스크 2.5 GiB·공유 메모리 4 GiB 중 하나라도 미달하면 해당 작업 그룹을 중단한다. GPU 작업의 시작 요건은 GPU 메모리 9 GiB 이상이다. GPU 83°C 또는 CPU 93°C에서 실험을 중단한다. 이 수치는 이 PC에서 다른 프로그램과 운영체제에 여유를 주기 위한 운영 설정이다. 이미 검증한 실험 임계값과 별개다.

서비스가 부팅 시 재개되며 결과 파일과 실험 자체의 검증 영수증을 기준으로 진행한다. 메모리 압박으로 중단된 작업은 여유가 회복되면 재시도한다. 독립적인 작업은 특정 단계가 실패하더라도 진행한다. 실험 실행 오류는 최대 세 번 시도한 후 상태 파일에 남는다. 공개 가중치 복원은 이전 SHA256과 일치해야 한다. 기존 PDF, 체크포인트 및 원본 데이터는 디스크에 보존한다. 재부팅 후 다시 시작하면서 이전에 기록한 누적 시간은 해당 시점의 장비 동시 사용 조건을 따른다. [실행 설정](../configs/systemd/multispeaker-baselines.service) · [등록한 작업과 순서](../configs/serial_experiments.json) · [단계 로그](../results/logs/serial_experiments/) · [실행 상태](../results/logs/serial_experiments/state.json)

```bash
systemctl --user enable --now "$PWD/configs/systemd/multispeaker-baselines.service"
systemctl --user status multispeaker-baselines.service
python3 -m scripts.audit_host_reset
```

재부팅 후 학습 원음은 두 전체 tar의 전수 해시 목록을 인덱스로 사용한다. 새 전송 경로는 원래 샘플러가 고른 발화만 요청하고, 내려받은 FLAC의 바이트 수와 SHA256이 원 tar 멤버와 일치할 때만 디코딩한다. 조회 서버 문제 시 고정된 원 Parquet 행을 읽는다. split당 캐시 상한은 96 MiB이다. 학습 재개 출력은 별도 디렉터리에서 기존 optimizer·모델·난수 상태를 계승한다. 종전 조건과 전송 시간이 달라지므로 이전 학습 속도와 따로 해석한다. 음원 전송, 1/2/3화자 원 혼합 대조와 학습 단계는 서로 다른 영수증을 쓴다. [재개 설정](../configs/spatialnet_recovered_original.json) · [바이트 검증 구현](../baselines/spatialnet/verified_source.py)

파일 내용과 전사를 다시 검사하자, NOTSOFAR의 완료 경로 23개 중 `MTG_32046/complete.json`이 0바이트였다. 유효한 회의는 22개였다. 해당 디렉터리 전체를 장애 기록에 보존하고 그 회의는 원 디코더로 다시 처리한다. SpatialNet 2,886발화는 38개 그룹 모두 원 프로토콜과 전사·분리 해시가 일치했다. [그룹별 검증 결과](../results/logs/host_incident_20261122/group_integrity.json)

PATSE는 한 방을 렌더링하는 동안 그 방에 사용되는 원 FLAC만 보관한다. 원 혼합기와 학습기를 그대로 호출하고, 복구 파형 검사는 과거의 실제 혼합·타깃 파형 및 무음 마스크를 기준으로 수행한다. [복구 드라이버](../experiments/patse_recovered_training.py)

공식 RSL·RAMC 대형 압축본 검증은 별도의 사용자 서비스에서 한 번에 하나씩 순서대로 진행한다. 원 압축본을 통째로 RAM이나 디스크에 보관하지 않고 바이트 범위와 tar 멤버를 읽으며 해시를 계산한다. 이 서비스는 CPU 0.9코어 상당, 메모리 1 GiB, 스왑 0의 상한과 같은 호스트 가용량 감시를 받는다. 학습·추론용 서비스의 한 번에 한 모델 실행 원칙을 유지한다. [자료 검증 설정](../configs/systemd/multispeaker-source-archives.service) · [아카이브 진행 기록](../results/logs/source_archives/state.json)

재개 경로의 파형과 학습 상태도 따로 대조했다. PATSE의 기존 50개 감독 창에서 모든 타깃 샘플과 무음 마스크가 일치했고, 혼합음은 개발 창의 float32 샘플 하나만 한 ULP 차이가 났다. 동일한 70방 체크포인트에서 71번째 방을 다시 학습한 결과, 32개 창의 평균 손실 차이는 +0.007907이었다. TIGER에는 CUDA atomic 연산이 있으며, 소실된 71번 가중치와 파라미터별 대조는 불가능하다. SpatialNet의 2,020·2,040단계 공통 학습 로그는 수치까지 일치했고, 2,100단계 모델과 optimizer를 저장했다. [PATSE 파형](../results/logs/patse_recovered_mixer_parity.json) · [PATSE 학습](../results/logs/host_incident_20261122/patse_replayed_room.json) · [SpatialNet 학습](../results/logs/host_incident_20261122/spatialnet_replayed_updates.json)

이미 끝난 LibriCSS 초기화 실험 60건이 같은 Kaldi 추출 네트워크를 각각 저장하고 있었다. 파일 전체의 SHA256을 대조하고 결과 경로 60개가 같은 파생 파일 바이트를 공유하도록 바꿔 약 880 MiB를 확보했다. 이 실험을 재실행하는 공식 진입점은 새 출력 디렉터리를 요구한다. [파일별 SHA256](../results/logs/host_incident_20261122/shared_extractors.json)

완료된 diarization 예측 987개를 원래 채점 기록의 SHA256과 대조했다. 1,940,766,277바이트를 165,527,558바이트의 로컬 ZIP에 보존했다. 압축 해제한 모든 멤버와 읽기 전용 마운트의 모든 파일을 다시 검증한 뒤 원 경로를 연결했다. 재부팅 때 마운트가 자동으로 올라온다. 마운트 없이도 ZIP에서 원래 바이트를 복원할 수 있다. [검증 기록](../results/prediction_archive/placement.json) · [복원 명령](../scripts/compact_diarization_predictions.py)

공동학습 종료 시 1.4 GiB 규모의 모델과 optimizer를 로컬 디스크에 보존했다. 디스크 여유를 확보하기 위해 별도로 내려받았던 MMAU의 파생 WAV 캐시 1,000개를 원 Parquet에 직접 연결했다. 파일별 SHA256을 원 취득 영수증·마운트·교체 후 경로에서 모두 확인했고, 디스크 사용량 1,815,779,127바이트를 줄였다. 네 사용자 데이터셋의 원본 경로와 공개 원 Parquet는 그대로 보존한다. 읽기 전용 서비스는 부팅 시 활성화되고, 메모리 상한은 2 GiB이다. 원 Parquet만으로 WAV 사본을 다시 만들 수 있다. [검증 및 복원 명령](../results/mmau_audio_view/placement.json)

AMI 두 마이크 원음은 이전 전체 GET과 바이트 단위로 같은지 SHA256을 확인한 뒤 병렬 바이트 범위로 받을 수 있다. 62,230,631바이트 원본 한 건으로 검증 후 전송 방식을 바꿨다. 완료된 EDA 회의·장치 출력은 재사용한다. 음원 캐시는 해당 16개 시험 회의에 한정되고, 모델 추론은 종전과 같이 직렬로 실행한다. [전송 전환 시점 및 완료 장치 수](../results/logs/ami_source_transport/controlled_restart.json)

추가 NF-Sim 생성은 GPU 모델 큐와 별도로 한 CPU 코어에서 한 방씩 실행했다. 이 서비스의 메모리 상한은 6 GiB이고 스왑 할당은 0이다. 모델 서비스와 같은 시스템 여유·온도 검사를 적용한다. 방마다 원 소스, 7채널 혼합음, 각 화자의 early image 해시를 저장한다. 재시작 시 이미 검증된 방을 이어서 읽는다. [합성 서비스](../configs/systemd/multispeaker-near-field.service) · [실행 상태](../results/logs/near_field_renderer/state.json)

완료된 NSD 추론의 입력 창 60개는 원 NPZ 4,291,238,718바이트를 563,596,568바이트에 저장한다. 디스크 절감량은 3,727,642,150바이트(3.47 GiB)다. 압축 멤버를 해제해 재구성한 60개 경로의 SHA256을 원 추론 영수증과 모두 대조했다. 읽기 전용 마운트는 한 번에 한 NPZ를 복원한다. 일반 파일로 되돌리는 명령은 `.venv/bin/python -m scripts.nsd_window_archive restore`다. 두 마이크 전체 AMI 시험을 마친 후 중복 원음 캐시 24개(1,719,213,806바이트)도 영수증과 대조해 회수했다. 공개 원본과 결과물의 해시는 보존한다. [입력 창 검증](../results/nsd_window_archive/placement.json) · [서비스 설정](../configs/systemd/multispeaker-nsd-windows.service) · [AMI 캐시별 SHA256](../results/logs/ami_source_transport/released_cache.json)

15시 25분 이후 전체 NF-Sim 합성 서비스를 중지하고 자동 시작을 해제했다. 장기 학습 31개 작업을 활성 큐에서 제외했다. 실험 조건별 학습시간을 원문과 대조했고, 원 모델 가중치 평가와 1시간 상한의 추가 MCA 비교를 남겼다. [현재 학습 예산 및 원문 근거](training_time_audit_ko.md) · [활성 작업 변경 기록](../results/logs/hour_scale_training_policy.json)

첫 전체 SpatialNet epoch의 남은 7,900배치를 원 샘플러로 미리 순회해 15,800개 혼합에서 원음 25,451개(5,840,052,512바이트, 5.44 GiB)가 실제 선택되는 것을 확인했다. 취득 서비스는 이 목록의 FLAC만 `/dev/shm/multispeaker_spatialnet_first_epoch`에 저장한다. 이미 원 OpenSLR 배포본에서 검증한 파일별 SHA256을 검사하고 기존 학습 캐시에서 읽을 수 있도록 연결한다. 훈련은 캐시를 기다리지 않고 누락 원음을 원래 검증 경로에서 읽을 수 있다. 서비스의 MemoryMax는 7,400 MiB, MemorySwapMax는 0이다. 남은 호스트 메모리 23 GiB 또는 공유 메모리 여유 9 GiB 아래에서는 추가 파일 배치를 멈춘다. 원 30.48 GB 아카이브 전체를 공유 메모리에 다시 올리지 않는다. [원 샘플러·체크포인트와 파일별 계획](../results/metrics/spatialnet_first_epoch_inputs/plan.json) · [취득 및 SHA256 대조 코드](../experiments/spatialnet_epoch_inputs.py)

로컬 평가로 범위를 좁힌 뒤 외부 SpatialNet 학습 음원 수집을 중단하고 외부 아카이브 검증 서비스의 자동 시작을 해제했다. 주 실험 서비스는 [로컬 대기열](../configs/serial_experiments.json)만 처리한다. [실제 조치 기록](../results/logs/local_scope_queue_review.json)
