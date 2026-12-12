# E04 · 이진 텍스트 모호성은 실제 LLM 오류를 예측하는가?

동결된 두 인코더에서 후보별 3개 예시 중 2개 평균 cosine을 사용했다. 모든 조합의 최상위 집합과 두 인코더 사이 교집합을 재계산했다.

선행 입력은 기존 동결 텍스트 인코더, E01 manifest, 원 902개 예측이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E04 --list
python common/utils/reproduce.py E04
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E04 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E04_linguistic_ambiguity/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E04_linguistic_ambiguity/results/20261203T233924KST/associations.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

독립 인간 응답은 수집되지 않았다. 사람 판단과의 일치도는 미측정이다.
