# L/S/V 단일 모달리티 화자 식별 실험

NOTSOFAR-1의 동일한 실제 발화에 대해 Qwen 텍스트 추론(L), SRP-PHAT 방향 분류(S), ECAPA 음성 분류(V)를 비교한다. 측정 단위는 단어·프레임이 아닌 발화이며, SAE는 잘못 귀속한 발화의 비율이다.

- 현재 그림의 언어 모델은 Qwen3-30B-A3B-Instruct-2507이다. [실험 설계 요약](reports/experiment_design.md) · [30B 비교 보고서](reports/study_30b.md) · [최초 4B 보고서](reports/study.md) · [사전 규약](reports/protocol.md)
- 제안서용 그림은 [PDF](figures/motivation.pdf), [SVG](figures/motivation.svg), [PNG](figures/motivation.png)로 제공한다.
- [현재 수치와 CI](evaluation/results/lsv-30b/metrics.csv) · [모델 간 변화량 차이](evaluation/results/lsv-30b/contrasts.csv) · [발화별 정오표](evaluation/results/lsv-30b/joined.csv) · [4B·30B 대응 비교](llm-only/comparison-30b/results/paired_comparisons.csv)
- 모델별 설치·실행 방법은 [L · 현재 30B와 4비트 4B 대조군](llm-only/comparison-30b/README.md), [L · 최초 4B](llm-only/README.md), [S](spatial-only/README.md), [V](acoustic-only/README.md)에서 확인할 수 있다.

## 실행 환경과 데이터

이 디렉터리를 작업 루트로 사용한다. Linux x86-64와 Python 3.11에서 검증했다. 각 모델은 자체 가상환경, 설정, 추론 코드, 테스트, 결과와 로그를 가진다. 공통 전처리·통계 환경도 별도다. 실제 패키지 버전은 각 `logs/packages.txt`, 하드웨어 정보는 [실행 환경](reports/environment.txt)에 있다.

아래 예시는 bash 명령이다. `PYTHON`에는 설치된 3.11 인터프리터를 지정한다. 원본 데이터는 같은 저장소의 기존 캐시를 읽고, 없는 파일만 지정 리비전에서 내려받는다. 별도 설치에서는 `evaluation/acquire.py --existing /path/to/benchmark-datasets`로 원본 위치를 지정할 수 있다. 오디오 파일은 모델 디렉터리에 저장하지 않는다.

```bash
export PYTHON=python3.11
for d in evaluation llm-only spatial-only acoustic-only; do "$d/scripts/setup.sh"; done
evaluation/.venv/bin/python evaluation/acquire.py
evaluation/.venv/bin/python evaluation/build.py
for d in llm-only spatial-only acoustic-only; do "$d/scripts/download.sh"; done
```

획득 절차는 공개 배포본 GT 237개 전체와 선택된 47개 회의의 장치 메타데이터·7채널 파일을 원본 해시로 검증한다. 같은 회의를 포함하는 eval-small은 추가하지 않는다. [데이터 출처 및 배열 정의](data/README.md)

## 선정과 동결

모든 실제 참여 화자가 비중첩 발화를 3개씩 먼저 등록할 수 있는 회의에서 공통 cutoff 이후 전체 비중첩 발화를 평가한다. 해당 장치의 공개 train, dev, eval-full을 모두 검사한 결과 47개 회의, 등록 603개, 평가 902개였다. 고정 조건하에서 1,000개 목표보다 98개 적었다. 분할별 결과를 별도로 보고한다. [공통 매니페스트 계약](manifests/README.md)

```bash
spatial-only/scripts/run.sh --mode enroll
evaluation/.venv/bin/python evaluation/subsets.py
(cd manifests && sha256sum -c frozen.sha256)
evaluation/.venv/bin/python evaluation/validate.py
OPENBLAS_NUM_THREADS=1 evaluation/.venv/bin/python evaluation/check_array.py
```

등록 DOA와 독립 판정 여부를 먼저 확정한 뒤 모델 추론을 시작한다. 이번 실행에는 독립 평가자가 없어 사람의 언어적 모호성 판정은 미측정으로 동결했다. 그림에서 `Linguistic Ambiguity`는 등록 전사·과거 문맥·현재 전사만으로 산출한 사후 대리 지표다. [판정 방법 및 재현 명령](evaluation/linguistic_proxy/README.md) 동일 자료 재실행 시 매니페스트가 바뀌면 스크립트가 중단된다.

## 모델 실행과 평가

```bash
for d in llm-only spatial-only acoustic-only; do
  OPENBLAS_NUM_THREADS=1 "$d/.venv/bin/python" -m unittest discover -s "$d/tests" -v
  "$d/scripts/run.sh" --mode smoke
done
for d in llm-only spatial-only acoustic-only; do "$d/scripts/run.sh"; done
for d in llm-only spatial-only acoustic-only; do
  "$d/.venv/bin/python" "$d/scripts/score.py"
done
(cd evaluation && OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest -v test_score test_oracle_metrics)
evaluation/scripts/evaluate.sh
```

세 코드베이스의 `src/run.py`는 각자 자기 모달리티의 projection만 읽는다. 등록 ID를 고정하고 평가 GT와의 결합은 결과 CSV를 저장한 뒤 수행한다. 정상 비교 전 통합 평가기가 입력 해시, 실행 코드와 설정, 발화 ID·시간·행 수, 중복을 확인한다. invalid와 추론 실패는 분모에 남는다. 스모크 산출물은 `results/smoke`에 분리한다. 기존 측정 결과를 보관하며 실험하려면 모델별 `--out`으로 다른 경로를 지정한다. 통합 평가기의 기본 입력은 각 모델의 `results/predictions.csv`다.

`evaluation/scripts/evaluate.sh`는 최초 4B 결과를 재현하고, 30B·4B 대조군 예측이 있으면 현재 여섯 그림까지 다시 채점해 생성한다. 새 환경에서는 [30B 비교 실행 가이드](llm-only/comparison-30b/README.md)를 따라 두 예측을 먼저 생성한다. 주 그림의 오차막대는 회의를 10,000회 복원추출한 percentile 95% CI다. 변화량 단위는 %p이며 오류 중복 그림은 쌍별 Jaccard 비율이다.

현재 여섯 그림과 모든 지표를 재계산하려면 `OPENBLAS_NUM_THREADS=1 evaluation/.venv/bin/python llm-only/comparison-30b/evaluate.py`를 실행한다. [DER·Miss·cpWER](evaluation/results/lsv-30b/oracle_metrics.csv) · [회의별 분자·분모](evaluation/results/lsv-30b/oracle_metrics_by_meeting.csv)

기존 측정값으로 그림만 다시 그릴 때는 `evaluation/.venv/bin/python evaluation/plot.py`를 실행한다. 그림은 Times New Roman 8 pt를 사용한다. 새 환경에서는 Times New Roman을 설치하거나 정식 Regular TTF 파일을 `evaluation/.venv/share/fonts/Times.TTF`에 둔다. PDF에는 글꼴을 내장하고 SVG에는 글자 윤곽선을 저장한다.
