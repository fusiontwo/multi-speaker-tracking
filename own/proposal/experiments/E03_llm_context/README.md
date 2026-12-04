# E03 · 과거 문맥이나 후보 설명을 바꾸면 언어 오류가 감소하는가?

Qwen 30B/4B GGUF greedy 및 Astra 구독 호출. 0·3·10·20·30·전체 이전 발화, 후보 설명·주제 단어·S/V 상위 2개·문법 제한·이전 예측 조건을 저장한다.

선행 입력은 원 언어 등록·정답 없는 문맥 및 S/V 후보 점수이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E03 --list
python common/utils/reproduce.py E03
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E03 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/condition_metrics.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

관측한 진행률과 후보 포함률을 제시한다. Astra의 서비스 입력토큰에는 플랫폼 오버헤드가 포함된다.
