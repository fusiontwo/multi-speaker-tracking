# aDSP 이식성 검증 작업

목표는 현재 PCM만 보는 4채널 선택기의 수치와 연산량을 재현하고 AP로 넘길 데이터를 정하는 것이다. 전체 화자 모델, 전력, 실제 DSP 실행 여부는 이 단위 검증의 범위를 벗어난다.

- 입력은 16 kHz 동기화 파형이다. C ABI는 7, 8 또는 16개 채널을 인터리브한 3,840프레임을 받는다. Python 기준은 `models.spatial.select(x,4,"adaptive")`다.
- 코드는 `deployment/scout.h`, `deployment/scout.c`에 있다. `obs4`에서 `bash deployment/check.sh`를 실행한다. GPU나 외부 서비스는 사용하지 않는다.
- `scout_init`은 한 번만 호출한다. `scout_block`은 배열당 후보 두 개 또는 네 개의 실수 점수, 승리한 후보 색인 및 해당 마이크 번호 4개를 0부터 세어 반환한다. 입력 형식은 FP32, Q15, signed 8-bit 중 하나다. 고정소수점 모드도 정규화와 최종 점수는 FP32다. 초기화 후에는 동적 할당하지 않는다.
- 검증 대상은 부분 DFT, 채널별 정규화, 네 쌍의 위상 일관성, 선택 순서, 입력 종료 경계, 동적 범위다. Python 원형, 소음과 무음, 단일 채널 고장, 클리핑 입력을 포함한다. FP32 점수 오차와 결정 차이, 양자화에 따른 차이, 호스트에서의 연산 시간과 메모리를 따로 기록한다.
- 산출물은 `deployment/vectors.npz`, `deployment/measurements.json`, `deployment/environment.txt`, `reports/hardware_feasibility.md`이다. 숫자 검증과 한계 공개까지가 이 이식성 단위 작업의 완료 기준이다. 단말 실측에는 대상 보드와 SDK가 추가로 필요하다.

## 추가 구현 및 결과 확인

- `scout_push10`은 정적 Q15 160샘플을 추가한다. 24번째 콜백에서만 4채널 선택을 확정하며 다음 블록의 커서는 0이 된다. 콜백 사이의 저장 공간은 호출자가 제공한다.
- `scout_features`는 `models.scout.scout`이 계산하는 첫 두 그룹의 2×9 FP32 정책 입력을 구한다. Python에서는 `from deployment.scout import Scout` 후 `Scout().features(x)`로 호출한다. 이 함수에는 학습된 정책·회복 헤드가 없다.
- 직접 정수화에서 차이가 발생해 상위 비트 PCM에 동일 블록의 공통 이득을 먼저 적용하는 `scout_scale`을 추가했다. Python 호출은 `Scout(1).features(x,scale=True)`이다.
- 기존 벡터를 독립 확인하려면 `source env.sh` 후 `python deployment/verify.py`를 실행한다. `bash deployment/sanitize.sh`로 잘못된 길이, 채널 수, 고정소수점 포화 입력과 C++ 헤더도 확인한다.
- 일반 PCM 576블록에서 FP32 4채널 선택은 모두 일치했다. 별도 합성 램프의 일부 정책 통계에서 수치 허용 오차를 초과했다. `deployment/stress-results.json`과 `reports/hardware_feasibility.md`를 함께 참조한다.

## V14 선택기 이식

[route.h](../v14/dsp/route.h)와 [route.c](../v14/dsp/route.c)를 C11로 빌드한다. obs4에서 `bash v14/dsp/check.sh`를 실행하면 호스트 선택 함수의 OV30 일치율과 지연이 result.json에 기록되고 vectors.npz에 점검용 정답 출력과 입력 8건을 저장한다. 입력은 240 ms마다 두 후보군과 두 마이크 그룹의 64개 관측을 3개 구간에 대해 FP32로 보내고, 후보 logit과 유효 마스크를 추가한다. 3,312 B/블록이다. m은 FP32 42,344 B로 초기화 한 번만 필요하다. Python이 추출한 coarse 관측을 고정해 테스트한다. 실시간 오디오와 연결하기 전에 독립적으로 교차 빌드할 수 있다.

AP와의 교환을 최소화하려면 통계와 IPD 특징은 DSP에 남기고 현재 Nemotron 후보와 PhaseCoder 요약을 반환받아야 한다. 초기 호스트 에뮬레이션에서는 전체 입력과 2개 효용을 전송한다고 가정한다. 액션은 U1>U0에서만 B이며 동률은 A다. 타깃에서는 expf, 실수 단정도 나눗셈과 누적 순서의 차이를 확인한다. CI 검사 기준은 전체 결정 불일치 0과 최대 효용 차이 0.001 미만이다. 불일치가 있으면 해당 벡터와 임계값 여유를 기록한다. 컴파일러, ISA, 정적 스택, 실제 스택 최고점, cycles/블록, 왕복 지연과 평균 전력은 장치 식별자와 함께 별도 기록한다. 호스트 수치를 보드 수치로 전용하지 않는다.
