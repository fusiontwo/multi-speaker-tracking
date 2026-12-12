# Linguistic Ambiguity (proxy)

이 조건은 같은 문맥과 현재 전사를 보면서 화자별 등록 예시를 바꾸면 텍스트 유사도로 구별되는 화자 후보가 달라지는지를 측정한다. 원래의 H1에는 사람의 독립적인 다중 후보 판정이 필요하다. NOTSOFAR-1 공개 전사는 실제 발화자를 표기하며 문맥상 가능했던 대안 화자를 표기하지 않는다. 사람 판정과의 일치도는 아직 측정하지 못했다. [공식 주석 스키마](https://www.chimechallenge.org/challenges/chime8/task2/data) · [복수 해석의 주석 신뢰도 연구](https://aclanthology.org/2022.coling-1.322/)

## 측정

1. 902개 발화에 대해 L과 동일한 등록 전사, 이전 최대 10개 무라벨 발화, 현재 전사를 읽는다. 평가 화자 ID, 길이, 오디오, 세 모델의 예측은 대상 선정에 쓰지 않는다.
2. MiniLM과 MPNet으로 각각 텍스트를 임베딩한다. 현재 발화가 문맥을 참조하도록 이전 발화를 구분 토큰으로 나누고, 문맥화된 현재 발화 토큰만 평균 후 L2 정규화한다. 두 인코더 모두 입력은 256토큰까지다. 현재 발화는 전부 보존하고 초과 시 가장 오래된 문맥부터 줄인다. 등록 예시는 각각 단독으로 임베딩한다. 두 인코더는 문장 유사도용이고 일부 학습 자료를 공유한다. 현재 발화 구간을 따로 풀링하는 방식과 아래 화자 기준은 이 데이터에서 새로 구성한 응용이다. [MiniLM 모델 카드](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [MPNet 모델 카드](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) · [문맥화 후 구간 풀링 연구](https://arxiv.org/abs/2409.04701)
3. 인코더마다 각 화자의 등록 전사 3개와 현재 발화의 cosine을 구한다. 화자별로 2개를 남기는 모든 조합을 고려하고 두 cosine의 평균으로 순위를 매긴다. 어떤 조합에서라도 공동 1위 이상이 가능한 화자가 후보 집합에 들어간다. 예를 들어 A의 가장 높은 쌍 평균이 모든 경쟁 화자의 가장 낮은 쌍 평균 이상이면 A가 1위가 될 수 있다. 검사 알고리즘을 작은 사례의 완전 열거·동점·순서 변경과 대조했다.
4. MiniLM 후보가 A/B/C이고 MPNet 후보가 B/C/D라면 공통 후보 B/C로 인해 양성이다. 공통 후보가 한 명 이하면 음성이다. 인코더별로 유리한 등록 조합은 다를 수 있다. 제외한 등록 예시는 대리 지표의 민감도 검사에만 쓰며, 본 실험 L/S/V의 화자별 enrollment는 모두 원래의 3개다.
5. 방법과 코드를 정한 뒤 902개 플래그 및 해시를 동결하고 기존 예측과 결합한다. 이 시점은 최초 L/S/V 연구 결과가 알려진 뒤다. 모델별 오류를 본 뒤 일부 발화를 고르거나 SAE가 커지도록 문턱을 고르지 않는다. 분모와 회의 bootstrap은 다른 조건과 동일하다.

유사도는 대화 주제나 등록 문장의 대표성에도 반응한다. 두 인코더가 같은 후보들을 허용해도 사람이 화자를 구분할 수 있다. 반대로 두 인코더가 일관되게 같은 화자를 골라도 그 화자가 틀릴 수 있다. 인코더 간 일치율·우연 보정 κ, 부분집합 크기와 길이 분포를 함께 보고한다. 입력 해시와 모든 후보·원점수는 [실행 기록](receipt.json), [발화별 판정표](membership.csv)에 있다. [일치도·길이 진단](../results/proxy_diagnostics.json)

## 재현

프로젝트 루트에서 실행한다. 판정기는 기존 L 가상환경의 Torch와 Transformers를 재사용한다. 모델 가중치는 이 디렉터리 전용이며 Qwen을 로딩하지 않는다. 기존 동결 테이블로 그림을 재생성할 때는 마지막 명령만 실행하면 된다.

```bash
llm-only/.venv/bin/python evaluation/linguistic_proxy/download.py
llm-only/.venv/bin/python -m unittest discover -s evaluation/linguistic_proxy -v
OPENBLAS_NUM_THREADS=1 llm-only/.venv/bin/python evaluation/linguistic_proxy/measure.py
evaluation/scripts/evaluate.sh
```

동일 환경의 재실행은 동결된 원점수 CSV 전체와 바이트 단위로 대조한다. 다른 하드웨어에서 부동소수점 원점수가 달라지는 경우 별도 복사본에서 재계산하고 후보 집합 및 플래그를 비교할 수 있다.
