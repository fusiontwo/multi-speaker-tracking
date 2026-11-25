# ArrayDPS의 SMS-WSJ 전체 평가 자료 확인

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
