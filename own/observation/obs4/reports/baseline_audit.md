# 원 모델과 비교 범위

[PhaseCoder 코드와 가중치·순서 검증](phasecoder.md), [Nemotron 설정·캐시·로짓 및 LS-EEND](nemotron.md)에서 참조 커밋과 실제 명령을 확인할 수 있다. 추론에 원본 NeMo의 상태 전이 및 내부 투영을 사용했고 SDPA 내보내기 경로와 원본 attention을 비교했다. M0은 구간 후처리 없는 0.5 이진화다. M1은 방향 추정 전용이다. M2 concat과 late, M3 attention, M4 full 및 efficient는 새 학습 대조군이다. M3는 음향과 공간 토큰을 화자 슬롯으로 조회한다. 공개 SCA-TSVAD나 SA-S2SND 복제라는 주장을 하지 않는다.

기존 폴더는 own/baseline/models 하위의 arraydps, community, diarizen, dicow, dixtral, lseend, moss, nemotron, phasecoder, spatex이고 source 및 checkpoints/release 링크를 조사했다. [경로 확인](../logs/baseline_paths.txt). ECAPA 자산은 obs3/assets/ecapa에도 있다. Community-1 및 DiariZen은 녹음 단위 처리, DiCoW와 Dixtral은 조건부 인식·전사, SPATEX는 목표 방향 정보가 필요해 동등한 330 ms 확정 시점의 ID 대조군으로 채점하지 않았다. 재현한 LS-EEND 파일 전처리 대조군은 별도 OFFLINE이다. 정식 외부 공간 diarization 모델과의 동일 마감 비교는 미완료다. 기존 구현을 승계했다는 사실과 이번 실행에서 평가했다는 사실을 구분했다.
