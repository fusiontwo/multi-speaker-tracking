# 실행과 파일

[루트 실행 안내](../README.md), [입출력 규격](../docs/module_interfaces.md), [학습](training_protocol.md), [실시간 코드](../inference/stream.py)를 참조한다. obs4 외부 기존 코드에는 쓰지 않는다. 모델 파일은 obs4/checkpoints에 있고 모델과 설정의 식별자는 configs/locked.sha256 및 configs/contrast.sha256이다. PhaseCoder 변환 가중치와 원본 해시는 백본별 문서에 있다.

블록별 GPU·CPU 캐시는 FP32 posterior, 블록 평균 내부 표현 및 공간 특징의 FP16 저장, 일부 N01 원형 FP32를 사용한다. 배치별 증거 파일은 np.savez를 임시 파일에 저장한 후 교체한다. 검증된 자체 저장 PyTorch 체크포인트만 읽는다. 외부 파일을 같은 이름으로 덮어쓰지 않는다. 출력·통계 재계산은 기존 고정 점수 파일을 갱신하므로 논문 스냅샷은 해시로 먼저 확인한다.

데이터 생성 중 own 환경에 SciPy가 없어서 기존 lseend 가상환경을 선택했다. 초기 합성 잔향의 채널 차원 오류를 수정한 뒤 모든 shard를 다시 생성했다. 백본 캐시 기록 완료 전 접근과 PyTorch 1.13의 float 메타데이터 로딩 오류는 해당 단계에서 재실행했다. 초기 실패 로그도 남겼다. CPU와 GPU FFT 경계 위상의 ±π 문제는 backend를 결과의 일부로 기록했다. N01 4ch GPU와 CPU의 공통 창 2,840개 중 471개의 argmax가 달라졌다. 따라서 CPU 라이브러리에서 계산한 paced 시험의 정확도와 기존 GPU 캐시 정확도를 합산하지 않는다.
