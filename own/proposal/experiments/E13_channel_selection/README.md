# E13 · 채널 수와 기하를 바꾸면 기존 오류를 복구하는가?

NOTSOFAR subset별 독립 등록과 실제 UMA-16 8회 녹음을 사용했다. A1 등록, 나머지 7회에 같은 원 회의의 표적을 재생했다. 중심/분산/최대간격/무작위 및 신호·화자 지향 선택, DAS·MVDR 후 ECAPA를 비교했다.

선행 입력은 UMA-16 원 WavPack/동기화 기록, 실제 마이크 좌표, E00이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E13 --list
python common/utils/reproduce.py E13
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E13 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/notsofar_summary.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

소프트웨어 입력을 선택했으며 새 녹음·하드웨어 조작은 하지 않았다.
