# 수치 준비와 후속 제작 조건

현 단계에서 그림, 렌더링 및 플롯 스크립트는 만들지 않았다. [규정 감사](figure_guideline_audit.md)를 적용해 제작하는 시점은 사용자의 후속 지시 이후다. [집계 코드](../evaluation/report.py)는 results/figure_data에 paired.csv, summary.csv, conditions.csv, bootstrap.csv, spatial.csv 및 manifest.json을 저장한다. 실험 ID는 OBS4-자료명이다. 원본 가중치 식별자는 configs의 SHA-256 목록에서 확인한다.

1. 첫 후보는 같은 시점과 처리 모드를 유지한 M5와 고정 그룹의 DER 차이 및 95% 구간이다. 녹음 및 장면별 차이를 짝지어 점과 구간으로 보이고 0을 포함한다. N01은 신뢰구간이 없는 진단으로 명시한다. AISHELL-4와 AliMeeting의 악화도 표시한다.
2. 두 번째 후보는 confirm의 상대 전력 차이별 동일 ID 재현율이다. 구간별 수와 회복 분자를 같이 검산한다. N01 재생 전 전력이나 활동 총량을 수신 전력으로 섞지 않는다.
3. 시스템 비교는 타깃 장치 전력과 긴 연속 입력의 기한 검증을 확보하기 전 보류한다. 현재의 24–48초 호스트 시험은 원본 results/raw/paced_*.json 및 results/aggregated/paced_accuracy.json에 보존한다.

## 확장 수치

[수치 폴더](../results/figure_data/obs4_extend)에서 paired.csv는 회의별 원시 합계, models.csv는 집계, runs.csv는 seed 분산과 처리별 선택, paired_intervals.csv는 녹음·방 단위 차이, conditions.csv는 음량차·각도별 약한 화자, timing.csv는 지연을 제공한다. n01 행의 source_sha256은 원본 Nemotron 출력 캐시의 해시다. checkpoint_list는 가중치 목록 파일의 SHA-256이다. 정확도는 원본, 조정 임계값, 같은 시점의 고정 처리, 학습 선택을 동일한 자료에서 함께 비교한다. 두 번째 후보는 오추가와 실제 복구의 화자시간 차이이며 세 번째는 CPU와 GPU의 프레임 나이·마감률이다. 전체 회의의 DER과 짧은 냉시작 시험의 지연을 동일 실행의 측정쌍처럼 표시하지 않는다. 현재 그림과 렌더링은 보류했다.
