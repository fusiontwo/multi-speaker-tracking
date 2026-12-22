# 환경 감사

모든 OBS4 산출물은 /home/yereum/proj/multi-speaker/own/observation/obs4 아래에 있다. 원 저장소 HEAD는 43ccc711c1bc25e2511a788c601a5bcc11ce5ce2였다. 기존 소스와 원본 체크포인트를 읽기 전용 입력으로 사용했다. 데이터 아카이브 UUID 1897C4D00B061E53을 udisksctl로 읽기 전용 연결한 후 끊어진 N01 링크가 유효해졌다. 다른 마운트나 세션에 영향을 주는 해제는 하지 않았다.

AMD Ryzen 7 9800X3D 8코어 16스레드, RAM 60 GiB. 초기 루트 디스크 여유 17 GiB. NVIDIA RTX 5080 16,303 MiB, 드라이버 580.196.07. 초기 공유 부하 14,085 MiB와 GPU 100%를 확인해 CPU로 시작했다. A1 초기 호출은 할당 상한 700 MiB, 이후 기존 대형 프로세스가 종료된 시점에 배치 추출을 수행했다. 처리량 수치는 경합 상태가 다른 구간을 포함한다.

사용자 자원 조정 이후 GPU 작업을 종료했고 새 GPU 작업을 실행하지 않았다. [반환 기록](../logs/gpu_handoff.md) 및 [사전 고정한 CPU 대체 평가](../configs/cpu_holdout.json)를 참조한다. 완료한 GPU 캐시는 재사용했다. [환경 버전](../logs/environment.txt), [DSP 도구 탐색](../deployment/environment.txt), [입력 경로](dataset_inventory.md), [분할 검증](split_verification.md)을 별도 보관한다. CPU 모델 실행은 models/nemo.sh, 통계와 복구 학습은 env.sh, PhaseCoder 변환은 기존 JAX 환경에서 수행했다.
