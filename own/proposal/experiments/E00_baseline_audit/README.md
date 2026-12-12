# E00 · 원 제안서의 수치를 예측 원본에서 재현하는가?

원본 5개 CSV에 대해 회의·발화 키와 시간을 검증했다. 독립 시간 배정과 단어 편집거리 최적 순열을 계산했다.

선행 입력은 기존 manifests·모델별 predictions, figures 및 평가 코드이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E00 --list
python common/utils/reproduce.py E00
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E00 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/independent_metrics.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

예측·프롬프트 무결성과 실행 경로를 검사했다. 서버 가중치는 독립 고정할 수 없다.
