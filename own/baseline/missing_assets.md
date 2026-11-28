# 공식 평가 자산과 접근 상태

Community-1의 AliMeeting 원배포 TextGrid와 Far 변환기를 확보했다. 두 원음 실행은 모두 공식 메모리 내 DER 21.146653%를 기록했다. 공개 20.3%와의 차이를 회의별로 좁히려면 Community-1 배포 표에 실제 사용한 입력·UEM manifest와 회의별 원래 DER 구성요소 또는 화자 구간이 필요하다. 이전 버전 3.1에서 공개된 회의별 참조 점수는 확보했으나 Community-1에 해당하는 회의별 공개 파일의 위치는 확인되지 않았다. [원음 실행 비교](evidence/inputs/community-alimeeting-independent-full-native.json) · [원본 이름과 RTTM 직렬화 대조](evidence/inputs/community-alimeeting-tier-effect.json)

PhaseCoder 비교 모델 GI-DOAEnet의 배포 예제 18개에는 화자별 샘플 마스크가 들어 있다. 이 마스크를 녹음 시작에 정렬한 10 ms 격자로 바꾸면 공식 STFT의 발화 판정 70개가 달라진다. 해당 배포 예제에서 검증한 마스크는 PhaseCoder Table 1 LOCATA 녹음 ID별 원본 마스크를 제공하지 않는다. [예제별 원본과 판정 대조](evidence/inputs/phase-comparator-source-masks.json)

SPATEX 저자가 `results/SOURCES.json`에 기록한 fixed·matched·unmatched 상세 원본 CSV 세 개의 SHA-256을 공식 커밋 7개의 모든 CSV 버전 17개와 대조했다. 어느 것도 원본 해시와 일치하지 않았다. 세 공개 요약표에는 각각 500개 장면의 마이크 수와 SNR·SI-SNR **개선량**이 있다. 입력 또는 출력의 절대 SNR 값과 평가 WAV 해시는 빠져 있어, 이 표만으로 개별 원음의 SNR이나 동일성을 역산할 수 없다. 저자가 명시한 상세 파일 경로와 해시를 확보했으며 해당 파일의 다른 배포 위치는 미확인이다. [원본 파일명·해시와 공개 열 목록](evidence/inputs/spatex-source-export-hashes.json)

RSL2019 배포 발화 25,920개의 이름과 해시를 두 번 대조했다. PhaseCoder 저자에게 확인할 사항은 Table 1 개발 분할의 녹음 ID, 250 ms 프레임별 발화 판정 규칙·마스크, 2채널인 `RSL_100_210_F001_30.wav`의 포함 여부 및 포함했다면 사용한 4채널 파일이다. 코퍼스의 100 cm·135° MATLAB 분할 명령과 30개 원음 추론의 창 수는 일치한다. 이 명령은 문장 길이와 채널 추출을 명시하며, 문장 안의 발화 프레임 판정은 제공하지 않는다. [전체 원본 목록 검산](evidence/inputs/phase-rsl-complete-corpus-inventory.json) · [배포 분할 스크립트 대조](evidence/inputs/phase-rsl-utterance-generation-pilot.json)

PhaseCoder 고정 커밋까지 도달 가능한 6개 Git 트리를 전수 확인했다. 후반 3개 트리에 들어 있는 15개 checkpoint 경로는 모두 `v1`에 속했고, 앞선 3개에는 가중치가 없었다. 실제 복원한 `v1` 모델은 6,138,437개 파라미터다. 서로 다른 공개 노트북 두 버전에는 LOCATA·RSL2019의 평가 목록이나 마스크가 없었다. 공식 저장소의 공개 branch·tag·PR head 조회에서 main만 확인했고, 해당 시점의 GitHub 이슈와 릴리스 및 Kaggle 모델명 조회 결과는 각각 0건이었다. 소형 1.5M 가중치의 다른 배포 위치는 확인되지 않았다. [트리·blob·공개 인덱스와 SHA-256](evidence/inputs/phase-weights-all-trees.json) · [공식 저장소의 고정 버전](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa)

2026-11-27 감사에서 사용한 출처와 확보 범위다. 조건 ID별 상태와 체크포인트 해시는 [공식 프로토콜 manifest](official_protocol_manifest.json)에 있다. 아래의 저자 확인 사항은 발송하지 않았다.

| 해당 모델·평가 | 확인한 공식 경로 및 확보한 자산 | 엄격한 평가에 필요한 자산 또는 답변 |
|---|---|---|
| Nemotron, NOTSOFAR MHM 및 AliMeeting Near | NeMo 커밋 `9b3fd802`, NVIDIA 카드, Microsoft Small·Full 공통 세션의 헤드셋·단일 마이크 음원과 동일성, 공식 stream 설정. [NOTSOFAR 공식 배포 대조](evidence/inputs/nsf-small-full-release.json) · [실행별 채널과 해시](evidence/inputs/nemo-count-region-matrix.json) | 저자가 사용한 device ID별 혼합 WAV, 입력 채널/정렬/합산 방식 또는 manifest와 회의별 예측 화자 수. 공개 여부 미확정. |
| LS-EEND AMI | 공식 `adcdde132`까지 208개 커밋, 스크립트·설정 247개 텍스트 blob, 저자 이슈 답변 및 8 kHz 조건. [전체 조사](evidence/inputs/lseend-ami-release-history.json) · [공식 소스](https://github.com/Audio-WestlakeU/FS-EEND/tree/adcdde1327bc731cc4e718aa009b8d78317388e5) | 저자의 8 kHz WAV 해시나 Kaldi wav.scp, resampler 버전·filter·dither 명령. 개발 대조로 dither의 영향을 확인했다. 저자 방식은 미확정. |
| LS-EEND Sim1–8 | 상위 EEND 합성 스크립트·splitter 및 공개 예시 2건의 RTTM. [생성기·버전·시드 조사](evidence/inputs/lseend-simulation-source-recipe.json) | 각 1–8화자 시험의 실제 소스·배경·RIR·offset·시드 및 job 번호 manifest. 상위 생성 명령만으로 저자 test 세트를 특정할 수 없다. |
| SPATEX | 공식 history, 옛 실험 결과, 가중치와 구성, 저자 GitHub 프로젝트·Gist·Issues·CI artifacts, HF 모델/데이터, Zenodo 및 DataCite, arXiv 소스·데모를 조회했다. [조회 URL과 결과](evidence/inputs/spatex-public-asset-search.json) · [가중치별 대응](evidence/inputs/spatex-checkpoint-coverage.json) | 논문 평가용 2초 WAV 및 reference, 또는 각 장면의 원발화·offset·기하·RIR·생성 순서·RNG 버전/seed·generator commit. fixed-four 모델은 epoch 97 weights도 필요하다. 공개 위치 미확인. |
| PhaseCoder LOCATA / RSL2019 | PMLR 배포 파일·OpenReview·저자 페이지·모델 repository refs·릴리스, LOCATA 주최 측 toolkit과 실제 tracker/VAD, RSL 원배포. [논문 배포 조사](evidence/inputs/phase-paper-public-assets.json) · [체크포인트 조사](evidence/inputs/phase-checkpoint-availability.json) · [LOCATA toolkit](https://github.com/cevers/sap_locata_eval/tree/2787cdabf21bc96453c0d4f3c66db9c9c9f40434) | Table 1 Task 2의 14개 식별자와 250 ms 창별 speech mask, multi-source 선택 규칙, RSL dev/test 발화·방위각 목록과 활동 마스크. 1.5M 체크포인트 다운로드 위치. 주최 측 자료로 저자 선택을 특정할 수 없다. |
| MOSS Movies·장시간 전사 | 고정 모델·tokenizer, 논문 Appendix A.2와 공개 scorer, Movies 800개와 Podcast 25편의 구·신 배포 metadata, Git blob과 원음 SHA-256을 대조했다. [전체 배포 이력 및 녹음별 채점](evidence/inputs/moss-evaluation-label-history.json) · [CI와 평가 버전](evidence/inputs/moss-serving-comparison.json) | 논문 Table 2에 사용한 Movies·Podcast metadata의 revision 또는 SHA-256, 당시 corpus reducer, inference backend와 종료 설정이 필요하다. Podcast 원본 25편의 녹음별 전사 길이, 오디오 분할·결합 여부와 EOS 설정도 필요하다. [25편의 전사 길이만으로 얻은 오류 하한](evidence/inputs/moss-podcast-error-bounds-full.json) |
| Dixtral NSF-QA | 19,512개 평가 입력과 four-question batch, 5개 참조 요약, 고정 체크포인트. HF 데이터 트리 27,683개 파일, repo refs 및 저자 관련 저장소를 확인했다. [평가 roster](evidence/inputs/dixtral-native-qa-full-protocol.json) · [judge history](evidence/inputs/dixtral-judge-release-history.json) | Content/emotion/gender 채점용 저자의 judge prompt/모델 버전·응답 추출 및 집계. 요약은 동일 질문의 다섯 회차 중 저자가 사용한 응답을 결정하는 규칙과 평가 토큰화 설정이 필요하다. 원음 추론은 계속 가능하다. [응답 회차에 따른 ROUGE-L 변화](evidence/inputs/dixtral-summary-repeat-score-sensitivity.json) |
| ArrayDPS SMS-WSJ Tables 1/6 | 공식 SMS-WSJ 메타데이터·설명, test_eval92 방 목록과 RIR, ArrayDPS 저자의 공개 예시, WSJ0 배포 및 공개 대체 경로 조사. [취득 조사](evidence/ARRAYDPS.md) · [원 예시 파형·채점 체인](evidence/inputs/arraydps-sms-demo-chain.json) | 원본 si_et_20 333발화 또는 1,332개 test_eval92 관측·early/tail 정답 쌍. 현재 전체 자산 접근 경로가 없고 공개 데모 다섯 방만 원음 대조가 가능하다. MERL spatialized WSJ0-2/3Mix 6,000건은 별도 벤치마크로 복원했다. |
| Community-1·DiariZen·Nemotron·LS-EEND·Dixtral 라이선스 분할 | DIHARD II/III, CALLHOME Part 2, REPERE phase 2, Ego4D dev, Mixer 6 CH4의 조직위와 LDC/ELRA 배포를 확인했다. [배포 카탈로그와 필요한 패키지](evidence/ACCESS.md) | 해당 라이선스·자격 증명과 전체 원음·공식 annotation. 공개 예시만 있는 DIHARD의 전 분할 값을 등록하지 않았다. |

DiariZen AISHELL-4에서는 저자의 모노 변환 명령을 최초로 기록한 Git 커밋과 두 Hub 저장소의 총 36개 리비전을 확인했다. 원본과 같은 모노 파일을 식별할 SHA-256, 또는 실제 SoX 빌드·dither 실행 조건이 필요하다. 두 가중치에서 같은 8채널 원본의 서로 다른 정상 변환본이 첫 청크의 화자 결정을 바꿨다. [최초 공식 변환 명령](https://github.com/BUTSpeechFIT/DiariZen/blob/6e2234d2a6f889a3de27197556320b8d1e1441f4/README.md) · [공식 배포 이력](evidence/inputs/diarizen-checkpoint-publication-history.json)

Community-1·DiariZen의 RAMC는 원 데이터의 대화 참가자 두 명과 배포 변환기가 추가로 기록한 G00000000 처리 규칙에 대한 확인이 남았다. 양쪽 reference를 보존했다. [공식 변환기와 label 대조](evidence/inputs/ramc-native-publisher-reference.json)

DiariZen 저장소의 main과 develop을 포함한 111개 커밋에서 파일 경로 전체와 실험 스크립트·설명서 77개 경로의 171개 버전을 확인했다. RAMC에 대한 언급은 README와 모델 라이선스에 있었다. 제1저자와 연구실의 데이터 준비·RTTM 도구 저장소 다섯 곳도 조사했다. 실제 시험 녹음 43개·20.644시간·참가자 86명은 논문 Table I의 반올림 통계와 일치한다. 저자가 `G00000000`의 잡음·웃음 구간을 평가 때 제외했는지를 식별할 43개 참조 RTTM 또는 변환 옵션이 남아 있다. [커밋·파일·공식 저장소별 조사 기록](evidence/inputs/diarizen-ramc-protocol-history.json)

PhaseCoder의 ICML 저자 발표에서 9장의 정지 슬라이드와 영어 자막을 확인했다. 2분 40.68초의 평가표에서 두 모델 크기의 RSL dev·test, LOCATA 집계 12개가 논문 셀과 일치한다. 3분 44초부터 설명하는 argmax 표시는 STARSS23 시연에 사용됐다. 발표에는 LOCATA Task 2에서 선택한 14개 녹음 ID, 프레임별 활동 마스크, RSL 발화별 시험 목록이 없다. [저자 발표](https://slideslive.com/39076020) · [평가 슬라이드](https://slideslive-slides.b-cdn.net/39076020/slides/original/ru2l3RxMZOIHm6qB.png?class=1080) · [자료별 해시와 12개 셀 대조](evidence/inputs/phase-icml-talk-evaluation.json)

Community-1 고정 릴리스까지 17개 Hub 커밋의 전체 파일 트리를 조회했다. RAMC 행은 OpenSLR 원배포를 가리킨다. 저자 측 시험 RTTM이나 표식 처리 설정을 포함한 파일은 이 트리에서 찾지 못했다. CSSD에 참가한 X-Lance 팀은 개별 논문에서 VAD 학습에는 미식별 표식을 유지하고 CDER 개발 점수에서는 제외했다고 명시했다. 적용 데이터와 평가 지표가 달라서 이 자료로 Community-1 및 DiariZen의 RAMC DER 정책은 확정할 수 없다. [Community-1 revision 대조](evidence/inputs/community-checkpoint-publication-history.json) · [X-Lance 연구진의 CSSD 보고서 §4.1.1, §4.2](https://doi.org/10.1109/ISCSLP57327.2022.10037955)

PhaseCoder 저자에게 필요한 LOCATA 추가 정보는 두 명 이상이 겹친 프레임에서 단일 방위각을 어느 화자와 대조했는지, 또는 복수 추정·제외·가중 집계를 사용했는지다. 인용된 GI-DOAEnet PM 행은 12채널·외부 화자 수·순열 매칭으로 얻었다. 31개 공개 녹음에서 동시에 활성인 방향 수와 각도 차이를 주최 측 tracker와 VAD로 직접 확인했다. [원 논문](https://doi.org/10.1109/TASLPRO.2025.3577336) · [녹음별 결과](evidence/inputs/phase-locata-overlap-targets.json)

LS-EEND 제1저자의 공개 GitHub 계정에서 EEND_PyTorch fork의 단일 branch와 7개 commit을 확인했다. 7개 모두 상위 개발자의 커밋이었다. 과거 트리 전체의 파일명과 텍스트 blob 24개에서 AMI용 map, resampling 명령 또는 설정을 찾지 못했다. 두 저장소의 `load_wav` 함수는 구문 트리가 동일했다. Edinburgh 원음 IS1008a의 첫 16,000샘플을 실제로 읽었을 때 두 함수 모두 16 kHz를 반환했고 출력 해시도 같았다. 외부에서 지정하는 `wav.scp`의 실제 변환 명령이 여전히 필요하다. [제1저자 공개 fork](https://github.com/DiLiangWU/EEND_PyTorch/tree/8b9651b5932604243f8e265f659c47bb932c8f4a) · [과거 트리와 원음 시험](evidence/inputs/lseend-author-fork-recipe.json)


RAMC 시험 전사에는 `[+]` 표식이 628개 있다. 이전 powerset 논문 저자의 공개 변환기는 이 표식을 두 참가자의 중첩 발화로 처리한다. 같은 저장소의 `database.yml`과 생성기의 출력 디렉터리가 달라서 이 파일들이 실제 기준표에 사용됐는지 알 수 없다. 필요한 확인은 43회의 정답 RTTM 해시와 중첩·비언어 표식별 변환 규칙이다. [원본 변환기](https://github.com/FrenchKrab/datasets-pyannote/blob/5f1b1b33216d05afb121d629c58e418fc96e77bf/ramc/prepare_uri_rttm.py) · [실제 전체 변환 및 점수](evidence/inputs/ramc-plaquet-overlap-recipe-full.json)

MSDWild에 대해서는 pyannote 조직 fork가 마지막 정답 발화까지 사용하는 UEM 생성을 공개했다. 이 구간은 이전 릴리스 3.1에서 490개 전체 녹음의 FA를 발표표 오차 0.016초 이내로 복원했다. Community-1의 해당 평가에 사용한 protocol 이름, UEM 및 기준 RTTM을 특정할 수 있는 파일이 더 필요하다. [조직의 OriginalFew 설정](https://github.com/pyannote/datasets-pyannote/blob/df76b39ea5e15ac60f781eafa9e66feb0a7061b8/msdwild/database.yml) · [FA·누락·혼동의 녹음별 대조](evidence/inputs/community-msdwild-fork-uem-full.json)

SPATEX가 선행 코드로 명시한 M2M-TSE의 공개 트리도 확인했다. 예시 시험 방의 원본 메타데이터에는 잔향 시간 1.16초와 음원 위치 5개가 있다. SPATEX가 배포한 세 평가 구성은 모두 0.15–0.7초와 음원 3개이고, 원발화는 LibriSpeech test-clean이다. 선행 코드의 예시는 FSD2018/TAU2019를 쓰므로 논문 평가 파형이나 RIR를 제공하지 않는다. [선행 코드의 원본 방](https://github.com/kaistss/M2M-TSE/blob/c0d266fff0e5d0f651c6cb3be8a3e200d90cea36/assets/RIR_test_00000000_reverb.txt) · [Git blob 및 세 구성 대조](evidence/inputs/spatex-predecessor-rir.json)

Dixtral NSF-QA의 평가자는 화자별 요약 하나에 정답 5개 중 최대 ROUGE-L을 적용한다고 기술했다. 공개 로더는 같은 화자의 요약 프롬프트를 참조별로 총 5회 제공한다. 두 환경의 고정 접두부에서 72개 중 18개는 반복 생성 문자열이 달랐다. 추가로 필요한 자산은 공개 수치를 낸 요약 생성 입력 목록 또는 반복 답변에서 하나를 선택한 코드와 ROUGE tokenizer 설정이다. [실제 입력과 반복 결과](evidence/inputs/dixtral-native-summary-repetitions.json) · [논문 3.2절](https://arxiv.org/abs/2606.18134v1)

LS-EEND의 IEEE 논문 DOI에 대해 Crossref 관계, DataCite 역방향 관련 DOI와 제목, 제1저자의 공개 ORCID를 조회했다. DataCite의 제목 결과는 arXiv 사전 공개본 한 건이고 IEEE DOI를 참조하는 등록 건은 0개였다. 저자 연구실 출판 목록은 논문과 공식 코드로 연결한다. IEEE의 미디어 페이지와 PDF 경로는 이 환경에 읽을 수 있는 문서를 반환하지 않았다. 저자의 AMI 8 kHz 음원이나 변환 명령을 이 경로에서 확보하지 못했다. [질의·응답·HTTP 상태](evidence/inputs/lseend-journal-asset-search.json) · [저자 연구실 출판 목록](https://audio.westlake.edu.cn/Publications.htm)

RSL2019 녹음 저자의 배포 페이지에 남은 35개 개정본에서 다운로드 경로 세 곳을 복원했다. 현재 Zenodo 버전 목록은 한 건이며 18,450,132,997바이트 압축 파일의 공개 MD5가 원음 조사 기록과 일치한다. 과거 Dropbox 경로는 오류 HTML을 반환했고 NUS 저장소는 이 장비의 연결 요청을 종료했다. 공개 Hugging Face 후보의 유일한 개정본에는 README와 속성 파일만 있다. 두 설치가 읽은 `RSL_100_210_F001_30.wav`는 RIFF 크기, 채널당 16비트, 4바이트 블록과 실제 데이터가 모두 44.1 kHz 스테레오 98,247프레임에 맞았다. 같은 배포의 대조용 시험 녹음은 6채널로 읽혔다. 해당 개발 발화의 네 마이크 녹음 또는 논문에서 이 파일을 처리한 규칙이 필요하다. 과거 배포본의 내용은 확인할 수 없었다. [공식 배포 페이지](https://bidishasharma.github.io/RSL2019/) · [개정별 주소와 실파일 검증](evidence/inputs/phase-rsl-distribution-history.json)

ArrayDPS Table 7의 PESQ를 대조하려면 3화자 무처리 혼합에서 PESQ가 정의되지 않은 발화를 처리한 코드와 집계 분모가 필요하다. 저자에게 확인할 파일은 인덱스 2123의 세 번째 정답과 2237의 첫 번째 정답이다. 이들에 대해 다른 PESQ 버전·입력 파형을 사용했는지, 실패한 경우 화자·혼합 단위 중 어디에서 집계했는지 확인해야 한다. [원발화 식별자와 자기 비교](evidence/inputs/arraydps-pesq-identity.json) · [검출 실패의 서로 다른 원인](evidence/inputs/arraydps-pesq-vad-trace.json)

## SPATEX 2초 장면의 원본 식별

저자 공개 6초 unmatched 000002는 8채널이고, 같은 번호의 2초 평가 결과표는 4채널이다. fixed·matched·unmatched 세 데모에서 각각 모든 2초 구간을 대조해도 복원한 혼합음 및 표적의 첫 마이크와 정확히 일치하는 구간은 없었다. 필요한 자료는 2초 장면별 혼합음 및 표적의 해시, 또는 동일한 원음을 재생성할 수 있는 원본 구간 오프셋·난수 및 방 시뮬레이터 설정이다. 이 증거는 두 자료의 규격 차이를 확정하지만 원저자가 2초 세트를 별도 배포했는지는 확정하지 않는다. [두 공식 자료와 파형 비교](evidence/inputs/spatex-demo-duration-unmatched.json)

## Dixtral에서 추가로 필요한 저자 실행 정보

NSF-QA 동일 요약의 회차 선택은 한 문항에서 3.3052점 차이를 만들었다. 저자에게 확인할 항목은 중복 프롬프트의 대표 답변을 산출한 규칙, 원본 제출 예측 또는 요약 집계 스크립트다. 또한 공개 체크포인트 업로드와 논문 제출 사이에 화자 마스크 계산이 바뀌었으므로 Table 3·4를 산출한 정확한 코드 커밋을 확인할 필요가 있다. 현재 공식 실행에는 제출 시점 공개 코드와 동일한 마스크를 사용한다. [실제 GPU 배치별 차이](evidence/inputs/dixtral-native-summary-attention-gpu.json) · [가중치와 코드 날짜 대조](evidence/inputs/dixtral-mask-history-origins.json)

LS-EEND AMI dev/test의 두 배포 버전과 OpenSLR 미러에서 단어·화자 정답을 확보해 전체 RTTM을 복원했다. LS-EEND 저자가 평가에 읽은 8 kHz MHS 원음의 해시 또는 필터·변환 명령은 계속 필요하다. 같은 저자들의 RS-EEND 설정에도 AMI의 연구실 내부 경로가 기재되어 있다. MOSS Podcast 입력 특징은 전체 25편에서 두 공개 백엔드가 일치했다. 조기 종료를 확인한 `val_000011`에 대한 논문 시점의 원시 출력과 디코딩 설정이 있으면 출판 결과와 처음 갈라지는 토큰까지 비교할 수 있다. [AMI 정답](evidence/inputs/lseend-ami-manual-full.json) · [저자 RS-EEND 설정](https://github.com/Audio-WestlakeU/FS-EEND/blob/a5f6e87e1823187211bc3b4e2fb218e4e5da61f7/RS-EEND/configs/datasets/rir_rts_diar_label.yaml) · [MOSS 생성 기록](evidence/inputs/moss-podcast-terminal-paired-episodes.json)

RSL2019의 배포 파일명과 위치별 길이표 대응을 10개 위치 1,790건에서 확인했다. 100 cm·35°의 51개 길이 차이는 이름 정렬로 설명된다. 논문의 4채널 평가 녹음 선정, 예외적인 2채널 녹음 처리, 프레임별 발화 마스크와 공식 정답 집계는 이 대응에서 결정되지 않는다. [원음 창 수](evidence/inputs/phase-rsl-utterance-order-full.json) · [다른 위치의 같은 발화 대조](evidence/inputs/phase-rsl-utterance-order-waveforms.json)

NOTSOFAR 헤드셋에서는 공식 주최 측 코드에서 나온 160개 세션의 참가자별 원음과 강제 정렬 정답을 대조했다. 회의마다 두 장치가 같은 라펠을 공유하며, NeMo 실제 추론에서도 회의 쌍이 같은 배치에서 같은 출력을 냈다. NVIDIA 공개 점수의 원음 구성을 식별하려면 세션 ID별 혼합 파일이나 재생성 명령(채널 선택·정렬·합성 포함)과 세션별 집계 가중치가 필요하다. 확보된 자료는 379개 개별 라펠과 CHiME 판독기이며, NVIDIA가 사용한 혼합 파일의 공개 여부는 미확정이다. [원음 대조](evidence/inputs/nemo-nsf-chime-headset-full.json) · [8건의 실제 배치](evidence/inputs/nemo-nsf-headset-native-batches-full.json)

## 2026-11-28 기준 모델별 상한과 필요한 조치

공개 자산만으로 Strict PASS가 가능한 조건 수의 상한과, 그 이상을 얻기 위해 필요한 것이다(17:05 KST 갱신). 아래 요청은 발송하지 않았다. 근거 파일은 `evidence/inputs/` 아래의 `nemotron-speaker-count-first-divergence.json`, `lseend-oracle-sad-official-scorer.json`, `dixtral-meeting-first-divergence.json`, `moss-first-divergence-20261128.json`, `spatex-phasecoder-official-assets-20261128.json`, `ramc-official-reference-definition.json`이다.

| 모델 | 현재 / 전체 | 공개 자산 상한 | 상한을 막는 것 | 필요한 자산·조치 |
|---|---:|---:|---|---|
| pyannote Community-1 | 7/12 | 8 | CALLHOME Part 2, DIHARD 3, REPERE(유료). Ego4D는 사용자 라이선스 승인 대기. MSDWild는 입력이 저자 posterior와 같고(평균 차 4.3e-7) 저자 UEM으로도 23.331이라 확정 실패 | LDC2001S97, LDC2022S12/S14, ELRA REPERE, Ego4D 라이선스 |
| DiariZen | 13/16 | 13 | DIHARD3 2건(유료). s80 AISHELL-4는 공식 SoX 변환의 시계 시드 dither가 결과를 정한다(추가 변환 8회 중 5회만 허용 오차 안) | LDC2022S12/S14. 저자의 AISHELL-4 모노 파일 |
| DiCoW | 8/20 | 20 | 없음(연산). 공식 구현 대조는 모든 데이터 유형에서 바이트 동일 | 남은 12건 디코딩: 두 작업자 합계 약 108 배치/분으로 약 12시간(2026-11-29 05:30경 완료 예상) |
| Nemotron 3 | 11/32 | 11–12 | DIHARD III·CALLHOME 8건(유료). 공식 두 스택에서 확정 실패 9건(AMI SDM 3, NOTSOFAR SC 4, AliMeeting Far 0.64 s, AliMeeting Near 30.4 s). NOTSOFAR MHM 4건은 혼합 방법 미공개(기존 결과상 공개되어도 30.4 s 1건만 범위 안) | 저자의 NOTSOFAR MHM·AliMeeting Near 혼합 스크립트, LDC 라이선스 |
| LS-EEND | 3/17 | 3–4 | CALLHOME·DIHARD II/III 5건, 모의 데이터 8건. AMI dev oracle SAD는 53,165 오류로 허용 한계 53,163.2를 2프레임 넘는다 | LDC2001S97, LDC2021S10/S11, LDC2022S06/S07, LDC2022S12/S14, Switchboard-2·Cellular, SRE 2004–2008, 저자의 500개 혼합 목록, 저자의 8 kHz AMI 파일 또는 변환 명령 |
| Dixtral | 3/10 | 3 | Mixer 6 CH4, NSF-QA 4건. AMI SDM·NOTSOFAR는 공식 설정과 생성 인자가 모두 같은데 긴 입력의 탐욕 디코딩에서 스트림 하나의 붕괴(수백 단어)가 허용 오차 전체보다 크다 | LDC2013S03. 저자의 Table 3 AMI manifest(`ami-sdm_cutset_test_5min.jsonl.gz`), 병합 전 QA_FT 체크포인트, 세션별 출력, Gemini 채점 프롬프트와 요약 집계 스크립트 |
| MOSS | 0/5 | 0 | 공개 가중치가 긴 Podcast에서 16,330–16,479 생성 토큰 부근에 EOS를 낸다(25개 중 19개, 문맥·출력 한도까지 46,284토큰 이상 남음). upstream issue #26·#57에서 관리자가 결함을 인정하고 다음 버전에서 고친다고 답했다. 저자 측 서빙 CI도 Podcast 32.75–32.99%, Movies 5.76–5.80%, AISHELL-4 13.79%로 Table 2와 다르다 | 수정 가중치. Table 2(arXiv v6)를 만든 체크포인트 식별자·진입점·생성 인자·채점기, Movies 평가 목록과 프롬프트, AliMeeting 분할·채널 |
| SPATEX | 0/12 | 0 | 저자 문서가 밝힌 대로 평가는 저장된 WAV로 했고 재생성본과 대조되지 않았으며, 9–10마이크 생성기와 고정 배열 가중치가 미배포다. 시드 42+번호로 재생성하면 마이크 수 500/500, 장면별 SI-SNRi 480/500이 0.1 dB 안이지만 0/500이 정확히 같지 않고 18개 장면은 실행 간 편차 밖이다 | `data/Testset/seg_2s/{1_4ch_fixed,3_var_match,4_var_unmatch}`(또는 파일별 SHA-256과 meta), 9·10마이크 세트와 생성 설정, `97.pt` |
| PhaseCoder | 0/7 | 0 | 논문 세 판 모두 발화 검출기·녹음 목록·다중 음원 규칙·평균 방식을 정의하지 않는다. LOCATA 공식 배포는 과제 2가 15개인데 논문은 14개다. 규칙 432가지(LOCATA)·252가지(RSL) 조합 중 두 지표가 모두 맞는 것이 없다 | LOCATA 과제 2의 14개 녹음 ID와 과제 3 목록, 프레임별 발화 검출기, RSL 개발 목록, 1.5M 체크포인트 |
| ArrayDPS | 0/18 | 12 | SMS-WSJ 6건은 WSJ0 `si_et_20`, 나머지 12건은 연산 | LDC93S6B. 배치 실행을 적용해도 약 330–900 GPU시간(RTX 5080 한 장으로 2–5주). 최후순위로 중단 |

무료 공식 평가 범위 81건 기준 현재 45건, 상한 57건(70%; Ego4D 승인 시 58건)이다. 나머지 24건은 확정 실패 14건, 프로토콜 미공개 5건(NOTSOFAR MHM 4, Dixtral NSF-QA ROUGE-L 1), 자산 미공개 4건(PhaseCoder), 라이선스 대기 1건(Ego4D)이며, 이 중 공식 근거로 고칠 수 있는 것은 없다. 판단이 개입된 PASS는 11건이다: LS-EEND AMI 3건(100 ms 프레임 채점), Nemotron AliMeeting Near 3건(카드의 입력 정의), DiariZen v2 AISHELL-4 1건(등록된 고정 시드 변환, 시계 시드 변환 8회 중 3회만 범위 안), RAMC 3건(기준 RTTM을 저자 공개 자료로 식별), pyannote VoxConverse 1건(배포처 음원; 저자 사본은 17–68 ms 짧고 미공개).
