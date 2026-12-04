# E11 · 신뢰도 기반 실제 선택과 결합이 정확도를 개선하는가?

개발에서 온도·가중치·fallback·길이 임계값을 고정한 뒤 공식 평가 616개에 적용했다. 정답을 보지 않고 호출했다.

선행 입력은 E10 위험확률·후보 점수, E03 후보제한 새 예측이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E11 --list
python common/utils/reproduce.py E11
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E11 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/results/20261203T233924KST/policy_metrics.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

모두 발화 종료 시점의 오프라인 의사결정. selective의 0회도 결과로 남겼다.
