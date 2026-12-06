# 외부 자산 및 사용자 조치가 필요한 조건

기존 38개 조건 ID와 필요한 자산의 대응은 [접근 원장](evidence/ACCESS.md)에 있다. 이전 실행에서 해소된 문제와 자원 대기 이력은 [12월 5일 실행 기록](audit/followup-20261205/BLOCKED-at-close.md)에 보존했다.

| 대상 | 필요한 자료 또는 사용자 조치 |
|---|---|
| Dixtral Plaza/Beth | 원본 가중치가 있는 `/dev/nvme0n1p4`의 인증된 읽기 전용 마운트. 기존 로컬 명령은 `udisksctl mount -b /dev/nvme0n1p4 -o ro`다. |
| Nemotron 원본 CUDA 24조건 | VRAM 24 GB 이상 GPU에 대한 실행 권한. |
| SPATEX | 저자의 학습 완료 fixed-4 `97.pt`와 배포 출처. Variable 평가에는 논문 당시 inference 명령과 batch·precision 설정. |
| PhaseCoder | 원래 1.5M 가중치, 학습 완료 Gemma adapter·projector 및 원저자 SFT 데이터. 6M의 LOCATA 판정에는 당시 녹음 명단·speech mask·채점 분모. |
| DiCoW | 논문 실행의 sampler, rank, 마지막 batch 구성 자료. |
| DiariZen·Community-1 | RAMC 논문 당시 RTTM·UEM. MSDWild에는 22.8%를 산출한 pipeline revision 또는 저자 실행 명세. |
| LS-EEND | 논문 당시 checkpoint·commit과 AMI 입력 변환·scorer 또는 회의별 출력을 연결하는 근거. |
| Dixtral QA·요약 | 저자 judge prompt, scoring script, 사전에 적용한 마이크 선택 규칙. |
