# E10 · 정답을 확인하기 전에 모달리티별 실패를 판별할 수 있는가?

훈련 회의에서 표준화·ridge logistic을 학습하고 별도 개발 회의에서 보정 및 임계값을 고정했다. 공간 peak·안정성, 음성 cosine margin, 언어 예시 민감도 등을 사용했다.

선행 입력은 E00/E04, 원 모델 점수/파형이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E10 --list
python common/utils/reproduce.py E10
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E10 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/metrics.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

Astra 서비스 confidence와 cosine·텍스트 엔트로피는 서로 다른 종류의 점수다.
