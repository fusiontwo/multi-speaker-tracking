# E12 · 정답 구간을 제거하면 검출과 귀속 오류의 비중이 어떻게 바뀌는가?

마지막 등록 이후 녹음 끝까지 같은 UEM에서 WebRTC VAD, 실제 Whisper 단어·구간, DiariZen의 단일 스트림·원 다중트랙과 oracle activity를 비교한다.

선행 입력은 E01, S/V 원 등록, ASR·DiariZen·WebRTC 캐시이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E12 --list
python common/utils/reproduce.py E12
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E12 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/summary.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

원어 전사 재배정 cpWER와 실제 ASR cpWER의 분모·단어 공급자를 명시했다.
