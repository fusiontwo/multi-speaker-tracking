# E05 · 방향이 가까울 때 공간 오분류가 증가하는가?

등록 추정 대표각과 원형 거리로 구간·임계값을 분석했다. 동결한 발화에 직접경로 RIR을 적용해 분리각·거리·좌석 교환을 조절했다.

선행 입력은 E00/E01, 채널 0 및 배열 geometry이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E05 --list
python common/utils/reproduce.py E05
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E05 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/results/20261203T233924KST/angle_bins.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

NOTSOFAR의 위치·RT60 정답이 없다. 시뮬레이션은 직접경로 조건이다.
