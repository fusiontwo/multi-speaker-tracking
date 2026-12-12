# E09 · 실제 화자 수와 회의 길이가 오류에 어떤 관련이 있는가?

실제 roster, 녹음 분 단위, 회의 내 상대 위치와 마지막 발언 시차로 계층을 나눴다. 코퍼스별 coverage와 기회수준을 별도 계산했다.

선행 입력은 E01, E04, E08 집계이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E09 --list
python common/utils/reproduce.py E09
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E09 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/notsofar_strata.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

UMA의 9명은 한 개 원 회의의 재생이며 자연 9명 회의의 반복 표본으로 취급할 수 없다.
