# E14 · 제한된 처리 예산에서 실용적인 개선이 있는가?

고정 및 추가 처리 정책을 개발에서 선택했다. 실제 원시 채널 subset에서 warm-up 후 3회 벽시간·CPU시간 중앙값을 측정했다.

선행 입력은 E11 호출 표, E13 마스크/실물 녹음이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E14 --list
python common/utils/reproduce.py E14
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E14 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/notsofar_pareto.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

버퍼가 있어야 지나간 채널 신호를 재처리할 수 있다. 전력·USB·실제 하드웨어 활성화 및 MACs는 미측정이다.
