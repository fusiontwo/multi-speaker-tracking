# E08 · 동일 추출 규칙의 관찰이 다른 데이터셋으로 전이되는가?

AMI 수동 전사와 ICSI MRT를 같은 무교차·선행 3예시 규칙으로 변환했다. 완전 배열은 가능한 표적 전수, 단일 채널은 회의당 최대 32개 seed 해시 표집했다.

선행 입력은 로컬 AMI/ICSI·주석, C용 E01 coverage, 원 모델 캐시이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E08 --list
python common/utils/reproduce.py E08
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E08 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/metrics.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

ICSI의 검증된 마이크 geometry와 WOLF의 호환 화자 전사/등록을 확보하지 못했다.
