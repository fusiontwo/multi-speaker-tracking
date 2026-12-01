# FINAL BASELINE REPRODUCTION REPORT (2026-12-02)

지시: "FINAL AUTONOMOUS BASELINE REPRODUCTION DIRECTIVE" (2026-12-02). 기준점: commit 7a7a83c36, 태그
`baseline-4ready-35pass-20261201` (STRICT READY 4/8, Strict PASS 35/149).

세 상태를 모델마다 따로 판정합니다. 하나의 성공률로 합치지 않습니다.

- **A. STRICT OFFICIAL REPRODUCTION**: 기존 기준 그대로입니다(공식 코드·가중치·데이터·평가기, A/B 두 설치, 공차 0.10, 독립 재감사,
  freeze, acceptance). 이번 작업에서 판정 코드 5개, `master_evaluation.csv`, 승인 범위, freeze 파일은 **바꾸지 않았습니다**.
- **B. PAPER-FAITHFUL REPRODUCTION**: 공식 구조·checkpoint·평가 데이터를 우선 쓰고, 공식 자료가 빠진 부분은 가장 강한 기술 근거로
  복원한 뒤(실행 전 PROTOCOL.md 등록), 가능한 전체 분할을 실제로 추론·채점하고, 논문 차이와 공식 구현과 달라진 부분을 모두
  공개하며, 독립 재실행 또는 독립 검증을 갖춘 경우입니다. 논문과 수치가 다르다는 이유만으로 거부하지 않습니다.
- **C. IMPLEMENTATION COMPLETE**: 동작하는 모델, 학습된 checkpoint(또는 명확히 구분한 재학습 모델), 재현 가능한 환경, 실제 데이터셋
  평가, 비교 가능한 지표, 추론·채점 명령, 검증과 실패 분석, 재실행 문서를 모두 갖춘 경우입니다. 공개 구성요소 일부만 갖춘 경우는
  **COMPONENT COMPLETE**로 따로 적습니다.

<!-- SECTIONS BELOW ARE FILLED IN AS RESULTS ARRIVE -->
