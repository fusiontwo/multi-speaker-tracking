# E06 · 자연적으로 짧은 음성과 같은 발화를 짧게 만든 경우가 일치하는가?

175개 ≥4초 원발화, 세 위치, 여섯 crop 길이에서 S/V를 직접 재실행했다. 902개에 합성 잡음, 다른 등록 화자의 음성 혼합을 각각 적용했다.

선행 입력은 E00/E01, 로컬 7채널 파형, ECAPA와 WeSpeaker ResNet34 체크포인트이다. 작업 루트는 `/home/yereum/proj/multi-speaker/own/proposal`이고, 이 실행의 seed는 20261203이다.

## 실행

```bash
python common/utils/reproduce.py E06 --list
python common/utils/reproduce.py E06
```

기존 journal로 분석을 재실행한다. 파형 또는 로컬 언어 추론까지 실행하는 명령은 `python common/utils/reproduce.py E06 --inference`다. 마감 이후 언어 추론을 재현할 때는 새로운 종료 시각을 ISO 8601 형식의 환경 변수 `OVERNIGHT_DEADLINE`으로 설정한다. 원 체크포인트는 각 코드베이스가 관리하며 캐시 경로를 재사용한다. 원 데이터 파일의 중복 사본은 만들지 않는다. E03 Astra 구독 조건은 명시적인 `--subscription`으로 실행한다. 자원 제한 밤샘 큐와 동일 journal을 동시에 쓰는 경우를 피한다.

## 결과

[20261203T233924KST](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/results/20261203T233924KST) · [주 결과표](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/results/20261203T233924KST/intervention_summary.csv) · [설정·통계·한계](/home/yereum/proj/multi-speaker/own/proposal/reports/overnight/20261203T233924KST/FULL_EXPERIMENT_REPORT.md)

합성 SNR은 설정값, 자연 SNR은 참고용 추정치다. 혼합의 표적 화자는 고정했다.
