# Speaker attribution · Systems motivation revision

**교수님께 먼저 보여드릴 결과는 F7이다.** 같은 34개 회의에서 같은 검출 트랙과 같은 음성 관측 303회를 제공하고, 이미 예측한 동시 화자를 몇 명까지 출력할지만 바꿨다. 정답을 보고 한 명을 골라도 고정 신원 시간 오류는 24.06%였고, 동시 신원을 보존하면 15.85%였다. 다음으로 F4는 호출 감소가 실측 비용 절감으로 얼마나 이어지는지를 보여준다. [F7 PDF](figures/F7_output_capacity.pdf) · [F4 PDF](figures/F4_budget.pdf) · [전체 분석과 설계 요구사항](MOTIVATION_AND_DESIGN.md)

## 기존 해석에서 달라진 점

| 지난밤의 출발점 | 같은 원자료와 추가 실험에서 확인한 내용 |
|---|---|
| 0.25초는 공간, 0.75초는 Voice에 유리 | 같은 실제 발화를 늘리면 상대 정확도가 +30.71%p [21.76, 41.83] 이동한다. 특정 길이에서의 일률적 전환은 불확실하며 등록 화자의 자리 교환은 길이와 무관하게 방향 기반 신원을 무너뜨릴 수 있다. |
| Voice margin이 낮은 곳에 공간 정보를 더한다 | 실패 판별 AUROC .930, 이미 발생한 실패 중 복구 가능한 경우 판별 .655. 807회 실제 호출로 70.79초를 복구하면서 24.99초를 훼손했다. |
| 공간을 24.3%에서만 부르면 계산을 크게 절약한다 | <!-- published-cost -->전수 파형 재실행에서 항상 결합 대비 귀속 CPU 절감은 3.05%, 검출기까지 포함한 전체 CPU 절감은 0.035% [0.032, 0.039]였다.<!-- /published-cost --> |
| 과거 신호가 있으면 15개를 순복구한다 | 같은 394번 요청에서 초기 배치만 개발 최적화해도 버퍼 순복구는 5개로 준다. 고정 6채널의 정확도를 평가 데이터에서 이기는 동적 조합도 있었지만, 개발에서 고른 동적 정책의 동일 CPU 예산 우위는 불확실했다. |
| 13개 S/V 공동 실패 중 언어가 5개를 맞힌다 | Astra 언어 단독은 34개에서 10턴→전체 과거로 바꾸면 오류가 15→6개로 줄었다. 102개 실호출은 9복구·11훼손이었다. 등록·문맥 순서·후보와 후보 점수를 통제한 추가 실험까지 별도로 채점했다. |
| 단일 선택기의 정확도를 계속 높인다 | 동시 신원을 보존해 8.21%p를 회복했다. 다른 검출기의 외부 56회에서도 단일 출력 하한을 채점했다. AMI와 AliMeeting에서는 원 트랙보다 나빠졌고, AISHELL-4에서는 하한이 원 트랙보다 낮았다. |

## 결과를 읽는 순서

- [연구 Observation, 반증 사례, 선행연구와 설계 요구사항](MOTIVATION_AND_DESIGN.md)
- [비용 범위, 전체 검출 CPU 및 직접 측정한 실행 지연](COST_SCOPE.md)
- [M3 언어 대조, 후보 포함률, AMI 대화행위 및 실제 복구·훼손](LANGUAGE.md)
- [입력 시점, 분모, 개발 분리 및 통계 단위](METHODS.md)
- [원래 12개 도판, 38개 원천 표, 원시 채점·PDF 렌더링 감사](AUDIT.md)
- [새 Figure별 PDF·SVG·PNG, 영문/국문 캡션, 정확한 원천 표](FIGURES.md)
- [검증 영수증](results/VERIFICATION.json) · [원본 무결성](results/source_integrity.json) · [환경](results/environment.json) · [파일 무결성 목록](SHA256SUMS)

## 자료와 독립 재현

| 위치 | 내용 |
|---|---|
| [원래 overnight 디렉터리](../20261203T233924KST) | 원본 Figure·캡션·표·스크립트. 수정본은 이 디렉터리 한 곳에 저장했다. |
| [원래 E00–E14 실험](../../../experiments) · [원 Manifest](../../../common/manifests/20261203T233924KST) | 원본 예측, 정답·입력 인터페이스, 모델·코퍼스별 추론 영수증 |
| [분석 및 파형 실행 코드](code) · [재현 명령](code/reproduce.sh) | 새 추론·실측·독립 평가·설계 검증 |
| [발화·트랙·회의별 자료](source_data) | 각 판정의 입력 조건, 예측 및 채점 기여. RIR과 검출기 원출력은 results의 해당 디렉터리에 보존 |
| [요약·불확실성·원시 서비스 응답](results) | 회의 단위 불확실성, 무작위·oracle 대조, CPU 시계, Qwen SQLite와 Astra 원응답 |
| [논문 그림](figures) · [그림에 들어간 행](figures/source_data) · [생성기](code/figures.py) | 7개 도판, 400 dpi PNG와 편집 가능한 SVG, 임베드 벡터 PDF |
| [실행 로그와 PDF 렌더링](logs) | 외부 scorer 및 재현 단계, 렌더링 검토 |

기존 체크포인트와 데이터가 있는 이 저장소에서 아래 명령을 실행한다. 첫 명령은 측정된 파형, CPU, 원응답 기록을 사용해 채점과 도판을 다시 만든다. 두 번째 명령은 **새 이름의 인접 디렉터리**에 코드를 복사하고 CPU 파형·검출기·로컬 언어 모델부터 다시 실행한다. 이미 나온 원격 응답은 그대로 채점한다. 출력 시간은 호스트 상태에 따라 달라진다.

```bash
cd /home/yereum/proj/multi-speaker/own/proposal
bash figures/overnight/20261204_systems_revision/code/reproduce.sh cached
bash figures/overnight/20261204_systems_revision/code/reproduce.sh fresh systems_independent_replay
```

F7만 다시 그리는 예시다. 다른 그림은 F1부터 F6까지 해당 번호를 지정한다.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 evaluation/.venv/bin/python figures/overnight/20261204_systems_revision/code/figures.py --figure F7
```

새 원격 응답은 `code/astra_control.py`가 과거와 동일한 포함 구독 실행 조건 및 허용량 검사에서만 요청한다. 자동 재현 명령은 보존 영수증을 재사용한다. 전단은 회의 전체를 본 오프라인 DiariZen이고, 후단 정책은 해당 구간 끝까지 관측한 자료로 결정한다. 실제 UMA-16 전력, 물리 채널 온·오프, 신규 인물 독립 회의에 대한 스트리밍 성능은 이 결과로 추산하지 않는다.
