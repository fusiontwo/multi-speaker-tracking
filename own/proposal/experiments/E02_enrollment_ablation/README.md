# E02 · 이전 등록 발화의 수와 시간이 성능을 얼마나 설명하는가?

평가 발화를 등록에서 전부 제외하고 동일한 seed와 등록 구간을 공유했다. 초 기준 마지막 예시를 자르고 시간 정렬된 완전 단어만 L 입력으로 썼다.

선행 입력은 E01, 음성·공간 원본, E03 blind_requests, 외부 패널은 E08 prepare이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E02 --list
python common/utils/reproduce.py E02
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E02 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/sv_summary.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

외부 고용량 패널은 기존 E08 표적을 모두 등록에서 제외한 별도 코호트다.
