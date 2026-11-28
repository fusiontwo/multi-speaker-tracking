# ArrayDPS의 공식 평가 자료와 프로토콜 검증

11월 26일 23시 19분(KST)에 동일 장비에서 기존 31회의 추론 영수증을 대조한 뒤 4마이크·2화자 Table 2의 복원, 원음 분리, 채점 및 독립 실행 대기를 재개했습니다. 2026년 11월 26일 17시 34분(KST)에 표 2·4·5·7의 본 추론 작업을 GPU 대기열에서 꺼냈고, 원음 복원도 진행하던 위치에서 멈췄습니다. 각 표의 채점과 독립 재실행 대기 작업도 보류했습니다. 완료된 31회 추론의 기록 파일 해시를 변경 전후 대조했습니다. 원음 복원 재개 위치와 실행 인자는 실행 기록의 `logs/arraydps-last-priority.json`에, 400단계 출력의 해시는 아래 실측 파일에 보존했습니다. [실행별 검증 기록](inputs/arraydps-measured-time.json)


Gaussian IVA 중간 출력은 복원한 2화자·3화자 10개 원음으로 검사했습니다. 독립 실행한 공식 IVA의 출력 25개 중 23개에서 저자 공개 IVA 음원과의 파형 상관계수가 0.998 이상이었습니다. 가장 큰 차이는 3화자 예제 4의 두 화자에서 관측했고 상관계수는 0.86226과 0.87732였습니다. 배포 분리기 입력의 길이를 2의 거듭제곱으로 패딩한 경로도 같은 녹음마다 보존했습니다. [개별 입력 해시와 화자별 비교](inputs/arraydps-iva-demos.json)

논문 Table 1의 ArrayDPS-A는 2화자 SMS-WSJ에서 여섯 마이크 중 1·3·5번을 사용합니다. 공개된 체크포인트로 저자 데모 혼합음의 8,192샘플을 새로 추론했습니다. 데모 WAV는 단일 채널입니다. 전체 분리 실행 전 데이터 검사 결과 이 작업 공간에서 완전한 observation/early/tail 세트를 갖춘 혼합음은 0/1,332개였습니다. [저자 코드](https://github.com/ArrayDPS/ArrayDPS) · [원 논문](https://arxiv.org/abs/2505.05657v3)

| 확인한 배포처 | 확인 결과 |
|---|---|
| SMS-WSJ 원저자 | 공개 Makefile은 Zenodo의 RIR과 사용자가 제공하는 WSJ 원음을 조합합니다. 저자 코드의 평가 인덱스는 WSJ0 `si_et_20.ndx`의 333발화입니다. [생성 규칙](https://github.com/fgnt/sms_wsj/blob/master/Makefile) · [WSJ 인덱스 선택 코드](https://github.com/fgnt/sms_wsj/blob/master/sms_wsj/database/wsj/create_json.py) |
| Paderborn / Zenodo | 50.8 GB, 5개 분할 파일입니다. FGNT Makefile은 이를 RIR 디렉터리에 풉니다. [배포 레코드](https://zenodo.org/records/3517889) |
| ArrayDPS 저자 데모 | Git 트리에서 `demo_results/mixture/smswsj` 아래 혼합음 8개를 확인했습니다. [데모 트리](https://github.com/ArrayDPS/ArrayDPSDemo/tree/main/demo_results/mixture/smswsj) |
| Hugging Face | `SMS-WSJ` 및 `sms_wsj` 검색 결과는 0건이었습니다. `6PK/wsj02mix`의 2,331,677,019바이트 ZIP에서 중앙 디렉터리 29,576개 항목을 조회했습니다. `si_et_20` 또는 저자 예제 발화 `442c040o`와 일치하는 경로는 0개였습니다. `hyk5007/WSJ0-CHIME3`의 공개 트리에는 `.gitattributes`만 있었습니다. [확인한 ZIP 배포본](https://huggingface.co/datasets/6PK/wsj02mix/tree/c07686ed59d54f6603d65f1caf326a77fd99774d) |
| LDC | 공식 WSJ0 배포에는 5천 단어와 2만 단어 평가 원음이 포함됩니다. 이용 계약 및 접근 권한이 필요한 자료입니다. 현재 제공된 경로 및 권한으로 원본을 확보할 수 없었습니다. [LDC93S6A](https://catalog.ldc.upenn.edu/products/LDC93S6A) · [NIST 1992 평가 디렉터리 설명](https://catalog.ldc.upenn.edu/docs/LDC93S6B/csrnov92.html) |

현재 판정은 데이터 단계의 **BLOCKED**입니다. 완전한 SMS-WSJ test_eval92 또는 공식 생성에 사용할 수 있는 WSJ 원음이 있으면 [전체 분리 레시피](../recipes/arraydps_full.sh)로 진행할 수 있습니다. 검색 API와 ZIP 디렉터리 조사 결과는 [실행 증거 압축 파일](execution.tar.gz)의 docs 아래에 있습니다.

추가 대조에서 WSJ0-2mix 공개 ZIP에 440–447번 화자 전원이 포함되어 있음을 확인했습니다. 파일명 접두부는 이 화자들의 `c02`·`o03`이었고, ArrayDPS 저자 예시에 등장하는 서로 다른 `c04` 발화 16개의 일치 수는 0개였습니다. 별도의 WSJ+WHAMR 시험 ZIP 2,547개 항목에서도 이 16개 원발화 ID를 확인하지 못했습니다. [WSJ0 ZIP의 화자·발화별 대조](inputs/arraydps-source-coverage.json) · [WHAMR 시험 배포본 대조](inputs/arraydps-whamr.json)

필요한 WSJ0 원음은 Sennheiser 녹음입니다. LDC의 해당 배포 번호는 LDC93S6B이고, 단일 채널 16비트 16 kHz SPHERE 형식입니다. SMS-WSJ 생성 코드는 평가용으로 `11-13.1/wsj0/doc/indices/test/nvp/si_et_20.ndx`를 선택합니다. 배포에 접근 가능한 경우 이 인덱스로 필요한 발화를 식별할 수 있습니다. [LDC93S6B 배포 및 이용 조건](https://catalog.ldc.upenn.edu/LDC93S6B) · [SMS-WSJ 인덱스 정의](https://github.com/fgnt/sms_wsj/blob/master/sms_wsj/database/wsj/create_json.py)

SMS-WSJ 시험 녹음으로 실험한 두 논문의 음원 데모에서 혼합음 20개, 대응하는 direct sound 또는 clean speaker image 40개도 내려받아 WAV 헤더와 SHA-256을 검사했습니다. 60개 모두 단일 채널이며, 이 배포본에서는 ArrayDPS 입력에 필요한 마이크 1·3·5의 관측 파형을 구성할 수 없습니다. [시험 예제 10개의 분리 데모](https://zqwang7.github.io/demos/SMSWSJ_demo/taslp20_SMSWSJ_demo.html) · [UNSSOR 시험 예제 10개](https://zqwang7.github.io/demos/UNSSOR-demo/index.html) · [60개 파일 검증 결과](inputs/arraydps-other-demos.json)

## Spatialized WSJ0-2Mix와 WSJ0-3Mix

MERL이 배포한 두 ZIP에서 2화자·3화자 시험 목록 각 3,000건, 각 혼합음의 방·마이크·음원 좌표와 T60, 검산용 8채널 혼합음 2개와 RIR 2개를 확보했습니다. 2화자 시험에 필요한 1,770개 발화와 3화자 시험에 필요한 1,840개 발화의 정확한 경로가 공개 WSJ0 WAV ZIP에 모두 들어 있습니다. 두 목록의 합집합은 1,857개입니다. 2화자 첫 다섯 조합에서 MERL의 짧은 발화 기준 길이는 35,269·38,899·38,899·38,899·44,898 프레임으로 ArrayDPS 저자 데모 다섯 개와 차례로 일치합니다. 데이터셋 생성의 검산 기준은 MERL 검증 WAV의 전 채널 PCM과 대응하는 RIR입니다. [MERL 데이터 및 생성 코드](https://www.merl.com/research/highlights/deep-clustering) · [ArrayDPS 저자 입력·정답 데모](https://arraydps.github.io/ArrayDPSDemo/) · [원발화 배포본](https://huggingface.co/datasets/6PK/wsj02mix/tree/c07686ed59d54f6603d65f1caf326a77fd99774d)

Table 1은 SMS-WSJ 마이크 1·3·5, Table 2는 Spatialized WSJ0-2Mix의 첫 네 마이크입니다. 부록 Tables 4–7의 2·3·6채널 및 3화자 조건도 결과표에 등록했습니다. 각 혼합음에서 생성한 다섯 표본으로 평균과 표준편차, 지표별 최대값, 혼합음 재구성 SNR이 가장 큰 표본의 점수를 각각 집계합니다. 독립 재실행 허용 오차는 기존 사전 기준을 그대로 적용합니다. [원 논문](https://arxiv.org/abs/2505.05657v3)

공식 Git의 분리기 import에서 배포본에 없는 `FCP_V2` 참조가 오류를 냈습니다. 실제 계산에는 `FCP_V1`만 쓰이므로 사용하지 않는 이름 하나를 제거한 뒤 원래 환경에서 import와 저자 검산 WAV의 4채널 추론을 검증했습니다. PyTorch 1.11 CUDA 11.3 빌드는 현 RTX 5080에서 덧셈 커널부터 실패하여 원래 환경의 CPU 실행을 보존하고 CUDA용 PyTorch 2.8 환경을 별도로 설치했습니다. [수정 diff](../patches/arraydps-sampler-import.patch) · [분리 레시피](../recipes/arraydps_spatial.py)

Appendix C.3은 FCP hop 64, 최종 noise level 1e-6, churn 30, reference guidance 1.3을 명시합니다. 배포 README는 hop 128과 guidance 0.3을 넘기고 실행 파일은 최종 noise level을 1e-4로 덮어씁니다. 옵션 이름에 기록한 churn 30은 실제 SDE에 전달되지 않아 설정 파일의 5가 적용됩니다. 또한 공개 명령은 정답으로 계산한 SI-SDR에 따라 다섯 회 이전에도 멈출 수 있습니다. CSV의 SDR 함수는 스케일 투영을 사용하며 논문의 Vincent SDR을 계산하지 않습니다. 공식 예제는 가상 음원 텐서를 WAV에 쓰고 기준 마이크로 투영한 추정치를 별도로 저장하지 않습니다. 논문 조건의 실행기는 설정 출처, 기준 마이크 추정치와 혼합음 재구성 SNR을 보존합니다. 논문과 일치하는 네 지표의 전체 결과 및 독립 검증은 진행 중입니다. [공식 분리기](https://github.com/ArrayDPS/ArrayDPS/blob/750ac2b7c75458f4ca5bad203dafda528f575e55/separate.py) · [공식 SDR 함수](https://github.com/ArrayDPS/ArrayDPS/blob/750ac2b7c75458f4ca5bad203dafda528f575e55/sdr.py)

독립 검산에서 MERL의 test 목록 1,000번째 혼합음은 44,000프레임·8채널입니다. Octave 기본 resample 필터로 만든 PCM의 최대 차이는 700이었습니다. MATLAB 문서의 40차 least-squares FIR과 Kaiser 창(beta 5), 동일 지연 보상으로 생성하면 최대 1이었습니다. 대응하는 6개 RIR 배열의 최대 차이는 5.21e-18 이하였습니다. 2화자 ArrayDPS 데모 5건의 마이크 1 혼합음과 화자별 정답 총 15개는 원음에서 생성한 결과와 590,592개 PCM 값 전부가 일치했습니다. 3화자 데모의 MERL 시험 인덱스는 0부터 세어 2·3·4·6·7이고, 20개의 공개 파형에서 최대 차이는 2 PCM 단위였습니다. 3화자 원래 스크립트는 구버전 MATLAB의 wavwrite를 호출합니다. 같은 MERL 배포의 명시적인 정수 반올림과 Octave 기본 WAV 직렬화를 같은 원발화에 적용한 결과도 보존했습니다. [실측 대조표](inputs/arraydps-spatial-controls.json) · [MATLAB의 resample 필터 정의](https://www.mathworks.com/help/signal/ref/resample.html) · [원발화 1,857개 파일 검증](inputs/arraydps-merl-originals.json)

전체 생성기는 각 혼합음의 원발화 해시·목록 인덱스·RIR 인덱스·8채널 생성 WAV 해시를 기록합니다. 평가에 쓰는 첫 네 관측 채널과 첫 채널의 화자별 정답은 FLAC 저장 후 PCM을 전부 다시 읽어 대조합니다. [전체 생성기](../tools/prepare_arraydps_spatial_split.py)

2화자 시험 목록 3,000개에서 마이크 1 혼합음을 그대로 채점했습니다. 원발화 1,770개를 사용했으며, 새로 생성한 관측음 3,000개와 화자별 정답 6,000개의 PCM 및 파일 해시를 검증했습니다. 138,986,471프레임에서 SDR 0.15864 dB, SI-SDR −0.00041 dB, PESQ 1.81076, eSTOI 0.545309로 Table 2·4·5의 Mixture 행 네 값이 모두 표기 정밀도까지 일치했습니다. [전체 입력·수치·해시](inputs/arraydps-2mix-unprocessed.json)

3화자 입력의 인덱스 2123에서 좁은 대역 PESQ가 세 번째 정답에 대해 `NoUtterancesError`를 반환했습니다. 주변의 정상 입력과 오류 입력 한 개씩 검증한 뒤, 채점기가 예외 종류와 해당 화자를 기록하고 나머지 지표를 계속 계산하도록 수정했습니다. 해당 화자의 PESQ와 그 화자가 필요한 전체 평균은 결측으로 유지합니다. [수정 전 중단 로그 해시와 두 입력의 수정 후 결과](inputs/arraydps-pesq-interruption.json) · [PESQ 예외 문서](https://github.com/ludlows/PESQ)

3화자 시험 3,000개와 정답 9,000개의 전체 검산에서 Table 7의 분리 전 기준값은 SDR −3.00293 dB, SI-SDR −3.26170 dB, eSTOI 0.371279였습니다. 세 값 모두 논문과 같은 자릿수로 반올림됩니다. PESQ는 인덱스 2123의 화자 3과 2237의 화자 1에서 산출되지 않았습니다. 측정 가능한 8,998개 정답의 평균은 1.49595입니다. Table 7의 전체 PESQ 1.50에 대한 판정은 보류합니다. [전체 재생성·채점 증거](inputs/arraydps-3mix-unprocessed.json)

동일 신호를 양쪽에 넣어 예외의 범위를 검사했습니다. 인덱스 2123에서는 화자 3의 정답을 자기 자신과 비교해도 발화를 검출하지 못했습니다. 인덱스 2237에서는 정답끼리와 혼합음끼리 비교하면 각각 PESQ 4.54864가 나왔고, 화자 1의 정답과 혼합음을 비교할 때만 예외가 재현됐습니다. [원음별 크기·해시와 세 조합의 결과](inputs/arraydps-pesq-identity.json)

Appendix C.2 식 57·58은 전 채널 손실과 기준 채널 손실의 기울기를 각각 정규화한 뒤 합칩니다. 배포 소스에서는 두 손실을 더한 뒤 기울기를 한 번만 정규화하고 잘라냅니다. 이 차이를 발견한 시점에 원본 런타임의 첫 전체 길이 시험을 34/400 step에서 종료하고 로그를 보존했습니다. 새로운 diff는 두 기울기에 논문 정의를 적용하고 식 56의 실제 적분 구간 수와 Heun 보정의 다음 step 인덱스를 사용합니다. Algorithm 1의 초기 평균은 IVA 출력 자체입니다. 공식 코드의 import만 수정한 사본도 보존했습니다. 동일한 검산 입력·가중치·난수 시드로 CPU에서 변경 전후 두 step의 동작을 확인하고 전체 길이 시험을 다시 시작했습니다. 수식 복원 결과의 논문 점수 일치는 전체 시험과 독립 재실행에서 판단합니다. [수식 복원 diff](../patches/arraydps-paper-equations.patch) · [논문 Appendix C](https://arxiv.org/abs/2505.05657v3)

체크포인트의 step 필드는 839999입니다. 공식 EMA 로더로 조립한 405,491,100개 파라미터의 434개 텐서 모두가 체크포인트의 EMA 배열과 값·shape·dtype까지 일치했습니다. 434개 모두 같은 파일의 일반 학습 상태와 수치가 달랐습니다. [텐서별 SHA-256과 검증 결과](inputs/arraydps-ema-tensors.json)

논문 Algorithm 2의 9–12행은 초기에 현재 추정 음원에서 필터를 다시 구하도록 적었습니다. 본문과 부록 C.2는 첫 100단계에서 IVA로 초기화한 필터를 사용한다고 설명하며, 공개 코드도 이 순서로 실행됩니다. 두 해석의 영향을 MERL 검산 음원의 첫 8,192샘플에서 확인했습니다. 같은 가중치와 난수로 만든 첫 업데이트에서 필터만 바꾸자 화자 두 명의 posterior score 16,384개가 모두 달라졌습니다. 두 벡터의 차이를 IVA 초기 필터 결과의 L2 노름으로 나눈 값은 0.66761이었습니다. 주 실행은 공개 코드의 순서를 사용합니다. 이 비교만으로 저자 데모와의 전체 점수 차이를 설명할 수는 없습니다. [첫 업데이트의 입력·출력과 해시](inputs/arraydps-first-filter-order.json) · [논문 Algorithm 2 및 부록 C.2](https://arxiv.org/pdf/2505.05657v3) · [공개 코드의 필터 선택](https://github.com/ArrayDPS/ArrayDPS/blob/750ac2b7c75458f4ca5bad203dafda528f575e55/src/sampler_spatial_v1_reverb_iva_8kHz.py#L239-L242)

Spatialized WSJ0-2Mix·3Mix의 공식 시험 목록과 원발화 길이로 Table 2·4·5·7의 전체 추론량을 확인했습니다. 표당 3,000개 혼합음에 각 5회로 첫 실행은 합계 60,000회입니다. 모든 화자의 기준 마이크 출력을 float32로 보존할 때 무손실 압축 전 예측 파형은 24,197,047,140바이트입니다. 실제 저장량은 압축률에 따르며 평가 입력, 로그 및 독립 재실행은 별도입니다. [입력 길이 대조와 표별 산출 내역](inputs/arraydps-output-volume.json)

재생성을 완료한 시험 목록 6,000개의 실제 프레임 수로 이 용량을 다시 확인했습니다. 표별 첫 혼합음의 실측 5회 평균이 해당 표의 3,000개 혼합음에 그대로 적용된다고 가정하면, 단일 GPU에서 네 표의 첫 추론에 합계 92.16일이 걸립니다. 녹음 길이와 GPU 동시 사용량이 달라 실제 시간은 달라지며 채점과 독립 재실행 시간은 별도입니다. [표별 20개 실행 시간·입출력 크기·해시](inputs/arraydps-run-cost.json)

같은 400단계 분리에서 확인한 31개 완료 기록으로 실행 시간 추정을 갱신했습니다. 각 표의 첫 혼합음 다음에 완료한 11회 속도를 표별로 외삽하면 첫 60,000회의 순차 추론 시간은 40.32일입니다. 같은 11회에서 프레임당 시간을 구하고 전체 6,000개 혼합음의 길이를 반영하면 50.10일입니다. 앞선 20회의 속도로는 92.16일입니다. 표당 2~3개 혼합음에서 나온 추정이므로 전체 소요 기간의 신뢰구간은 산출하지 않았습니다. GPU 대기, 모델 기동, 채점, 독립 재실행, 저장 공간 대기는 별도입니다. [표별 시간과 검증된 출력 해시](inputs/arraydps-measured-time.json)

Table 2 첫 혼합음 35,269샘플에서 400단계 CUDA 실행 5회의 복원 SNR은 19.36285, 19.41651, 19.50391, 19.39184, 19.40919 dB였습니다. 저자 데모는 인덱스 2를 ML로 표시합니다. 공개 PCM16 예측을 합해 계산한 SNR은 인덱스 0에서 23.76267 dB로 가장 높고, 인덱스 2에서는 23.41784 dB였습니다. 배포 분리기가 WAV에 저장하는 가상 음원이라고 가정하여 공식 FCP로 같은 4채널 혼합음에 투영한 후에도 인덱스 0이 23.00809 dB로 가장 높았습니다. 저자의 투영 전후 부동소수점 출력, 생성 난수 상태와 실제 시험별 SNR 로그가 확인되지 않아 데모의 선택 차이는 미해결입니다. [공개된 다섯 WAV 쌍과 새 추론 다섯 회의 측정값](inputs/arraydps-author-and-local-five.json) · [원저자의 선택 및 WAV 링크](https://github.com/ArrayDPS/ArrayDPSDemo/blob/11473a599130de39069f90e99d326e3cce560686/index.html#L2358-L2370)

**SMS-WSJ.** 데이터 저자의 Zenodo 배포 파일 처음 2 MiB에 들어 있는 검증실 `cv_dev93/459`의 WAV 네 개를 확보했습니다. 공개 당시 소스와 현재 C++ 생성기의 코드를 바이트별로 대조하고, 검증실에서 응답 네 개를 재생성해 196,608개 계수의 최대 절대차 1.11×10⁻¹⁶을 측정했습니다. 이어 공식 시험실 1,332개의 배열·음원·실내 좌표 및 시험실 0번 응답 네 개를 생성했습니다. LDC 목록의 `si_et_20` 333개는 흔히 배포되는 5K 단어 평가 분할과 발화가 다릅니다. 공개된 방 정보만으로 음성·잔향 초기/후기 정답을 만들 수 없어 이 시험의 분리 지표는 미측정입니다. [배포 아카이브와 범위 해시](inputs/arraydps-sms-room-publisher.json) · [검증실 WAV 및 계수 대조](inputs/arraydps-sms-room-pilot.json) · [시험실 생성 기록](inputs/arraydps-sms-room-test.json) · [SMS-WSJ 배포 자료](https://zenodo.org/records/3517889) · [LDC 분할 목록](https://catalog.ldc.upenn.edu/docs/LDC93S6B/csrnov92.html)

### SMS-WSJ 공개 시험 예시의 입력 복원

ArrayDPS 저자는 시험실 0, 15, 999, 1015, 1120의 첫 마이크 혼합음, 두 화자의 잔향 정답, 시간 정렬된 무잔향 입력, 3채널 IVA 분리 결과를 공개했습니다. Git 객체와 파일 해시로 WAV 35개를 검증했습니다. FGNT 코드의 방 좌표, 예시 ID로 정해지는 화자 가중치·잡음 및 초기·후기 잔향 처리를 적용했습니다. 두 환경에서 3채널 및 6채널 입력을 확인했습니다. 원래의 333개 WSJ 발화와 전체 1,332개 FLOAT 혼합음의 동일성은 이 5개 PCM16 공개 예시로 확인할 수 없습니다. [방별 대조](inputs/arraydps-sms-demo-chain.json) · [저자 음원](https://github.com/ArrayDPS/ArrayDPSDemo/tree/11473a599130de39069f90e99d326e3cce560686) · [FGNT 생성 함수](https://github.com/fgnt/sms_wsj/blob/f6b94bb987d620fc8bbe005a92bd042e09a68d9b/sms_wsj/database/utils.py)

첫 방에서는 libsox를 쓰는 torchaudio 0.11과 현대 디코더가 같은 FLOAT WAV의 3채널 혼합음 213,756개 값 중 209,646개를 다르게 읽었습니다. 최대 절대차는 0.0000000302534였습니다. 원래 디코더가 읽은 값을 FLOAT 파일로 내보낸 뒤 현대 환경의 공식 데이터 로더로 다시 읽자 5개 방 모두 혼합음·초기 잔향·후기 잔향 텐서의 SHA-256이 원래 환경과 일치했습니다. 첫 녹음의 8,192샘플에서는 공개 체크포인트로 두 단계 추론에 7.36초가 걸렸습니다. 논문 분리에 쓰는 400단계 실행은 별도 기록입니다. [원래 디코더](inputs/arraydps-sms-native-input-0-sox011.json) · [현대 환경 대조](inputs/arraydps-sms-native-input-0-modern.json) · [체크포인트와 실행 기록](../.artifacts/outputs/arraydps-sms-demo-room0-release-smoke/recordings.json)

### 공개 데모의 투영과 ML 선택

다섯 방에서 5회씩, 회당 두 화자의 가상 음원과 대응하는 마이크 출력 WAV 100개를 저자 Git 객체로 확인했습니다. 공개된 가상 음원을 입력으로 사용해 공식 FCP의 FFT 길이 512, 과거 프레임 13, 정규화 0.002를 고정하고 두 문서에서 다르게 명시한 hop을 비교했습니다. 마이크 출력 50개에서 배포 명령의 128샘플 설정으로 측정한 상관계수는 0.99999932–0.99999982였습니다. 논문 부록의 64샘플에서는 0.981240–0.997426이었습니다. 파형 크기를 맞춘 상대 RMS 오차는 각각 0.090–0.201%와 7.17–19.28%였습니다. [공개 WAV 목록·SHA-256](inputs/arraydps-sms-author-trials.json) · [첫 방의 5회 투영](inputs/arraydps-sms-paired-projection-0.json) · [저자 명령](https://github.com/ArrayDPS/ArrayDPS/tree/750ac2b7c75458f4ca5bad203dafda528f575e55) · [원 논문 부록 C.2](https://arxiv.org/abs/2505.05657v3)

| 시험실 | 저자 ML 시도 | 공개 마이크 WAV 복원 SNR 최대 | 재투영 후 첫 마이크 SNR 최대 | 전체 3마이크 잔차 제곱합 최소 |
|---|---:|---:|---:|---:|
| [0](inputs/arraydps-sms-likelihood-0.json) | 4 | 4 | 4 | 4 |
| [15](inputs/arraydps-sms-likelihood-15.json) | 0 | 0 | 0 | 0 |
| [999](inputs/arraydps-sms-likelihood-999.json) | 3 | 2 | 2 | 2 |
| [1015](inputs/arraydps-sms-likelihood-1015.json) | 0 | 2 | 2 | 2 |
| [1120](inputs/arraydps-sms-likelihood-1120.json) | 1 | 1 | 1 | 1 |

ArrayDPS 저자가 인용한 UNSSOR 데모에서 같은 SMS-WSJ 시험실 5개와 추가 5개의 첫 마이크 혼합음 및 두 화자의 잔향 정답을 확보했습니다. 총 30개 WAV의 Git 객체와 SHA-256을 검증했습니다. 분리 전 혼합음을 공식 음원과 대조한 BSS Eval SDR은 화자 20명 모두 원저자 표의 0.1 dB 반올림 정밀도에서 일치했습니다. 최대 차이는 0.04859 dB였고, 복원한 다섯 방의 혼합음과 정답으로 검증한 화자 10명에서도 최대 차이는 0.04630 dB였습니다. [입력과 출처](inputs/arraydps-sms-unssor-reference.json) · [20개 화자별 채점](inputs/arraydps-sms-unssor-score-ten.json) · [UNSSOR 저자 데모](https://zqwang7.github.io/demos/UNSSOR-demo/index.html)

## 다섯 시행의 배치 실행 동등성(CPU 검증, 2026-11-28)

벤치마크 래퍼는 혼합음마다 정확히 다섯 번, 시행마다 시드 하나로 공식 `separate`를 호출한다. 다섯 시행을 배치 차원으로 묶는 얇은 래퍼(`recipes/arraydps_batched/batched_sampler.py`)는 공식 소스 줄을 바꾸지 않고 시행별 `torch.Generator`, 시행별 gradient norm, 혼합음당 한 번의 IVA·초기 필터를 쓴다. Table 2 첫 혼합음의 앞 16,000프레임, 축소 일정(16단계)에서 CPU 1스레드 배치 실행은 다섯 시행 모두 순차 공식 실행과 비트 단위로 같았다. 4스레드에서는 다섯 중 셋이 최대 4.3×10⁻⁵만큼 달랐고, 원인은 `nn.SiLU`의 OpenMP 청크 경계 반올림이었다. 공식 코드 자체는 4스레드와 1스레드 사이에 최종 샘플이 최대 5.7×10⁻²까지 달라진다. CPU 다섯 시행 시간은 순차 268.3초, 배치 122.5초(4스레드)였다. [대조 기록](inputs/arraydps-batched-cpu) · [명령](../recipes/arraydps_batched/commands_cpu.sh)

GPU 동등성과 속도는 아직 측정하지 않았다(`recipes/arraydps_batched/commands_gpu.sh`). 기존 프로파일에서 추정한 GPU 속도 향상은 다섯 시행 배치 2.6–3.9배, 열다섯 시행 3.6–7배다. 이 범위를 적용해도 네 표·두 환경은 약 330–900 GPU시간이며 RTX 5080 한 장으로는 2–5주가 걸린다. 기본 CUDA 설정에서는 공식 코드가 같은 시드도 순차 실행에서 재현하지 못하므로(최대 절대차 0.525) 배치 실행의 GPU 검증은 비트 일치가 아니라 결정적 설정에서의 일치와 분포 동등성으로 등록해야 한다.
