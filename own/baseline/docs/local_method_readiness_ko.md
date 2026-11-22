# 7개 방법의 구현·가중치·추론 검증

같은 모델이라도 공개된 가중치의 범위와 실제 실행 경로가 다르다. 아래의 종단 추론은 입력부터 명시된 출력까지 실제로 실행한 범위다. 개발 데이터에서 가중치를 선택한 결과와 시험 분할에서 측정한 결과는 별도로 기록했다.

| 방법 | 아키텍처·특징·알고리즘 | 학습된 가중치 | 실제 종단 추론 | 지정 데이터 성능 평가 | 원문과의 차이 및 다음 학습 조건 |
|---|---|---|---|---|---|
| Beyond DER | TA·EDA, attractor와 첫 정지 counting, gated loss·화자 가중·hybrid를 재구현 | 로컬 4개 설정의 150 epoch 학습·검증 가중치 확보. 저자 사전학습 가중치 미확보 | 실제 파형 → 화자 활동·수 → NIST 채점. 기준 TA는 378개 녹음 전수 | LibriCSS·NOTSOFAR와 MCoRec Train/Dev. MCoRec Test는 명단 크기만 대조 | 원 사전학습 초기화·일부 전처리 차이. 원 조건으로 옮기려면 약 80,000시간 합성 사전학습에 해당하는 초기화가 필요. 로컬 4회는 각 2,400 업데이트, 학습·검증 합계 32.7~127.1분 |
| MCA-DCF-DS | NSD-MS2S·IPD·Conformer·MVDR·SI-SSD·cACGMM·합성 적응·KD 구현. 독립 RTM 결합의 저자 동등성 미확인 | 선행 SC 모델 531개 텐서 및 로컬 MC·teacher·student. 저자 최종 MC·독립 RTM 미확보 | 실제 배열 → 로컬 마스크·MVDR 파형 → ASR 대표 장치에서 실행. 별도로 SC→NSD 160개 장치 전체 | LibriCSS·NOTSOFAR 구성요소와 제한 학습 모델. 160개 장치 tcpWER은 단일 원 마이크 단어열에 화자를 배정한 결과 | 원 시뮬레이션 약 1,000+700시간·20 epoch와 대상별 5 epoch. 근접 음성 로컬 12창·240회, GPU 12.92 GiB 실측. 원 teacher와 대응 감독 신호 필요 |
| SpatialNet | 공식 Small/Large의 narrow-band·cross-band 블록, 감독 학습·분리·연속 추론 | 로컬 중간 가중치. 해당 태스크의 최종 검증 가중치 미확보 | 다채널 → 분리 파형 → 원 Kaldi ASR. Small 1,000회는 LibriCSS 시험 전체 | 시험 4,479발화, 2,100회 Small은 개발 544발화. 정답으로 출력 스트림을 선택한 WER | 20,000 혼합/epoch·batch 2. 2,100회에서 첫 epoch까지 관측 속도 기준 약 7.0~8.1시간에 개발 평가 비용 추가. 최적 검증 epoch 전후 10개 가중치 평균과 수렴 평가 필요 |
| PATSE | TIGER·MCFF·DOA 인코더·조건부 추출, 4초 창·2초 hop 세션 추론 재구현 | TIGER 초기화와 28회 업데이트 PATSE. 최종 타깃 감독 가중치 미확보 | **외부** LOCATA에서 실측 좌표 조건 파형 추론. LibriReplay에서는 기하 가정을 명시한 전사 평가 | 네 데이터셋에 검증된 화자별 타깃 DOA가 없어 로컬 추출 성능 미측정 | 50시간 학습·6시간 검증에 정합된 타깃 파형·화자 활동·방/마이크 좌표 필요. 합성기·학습기와 준비된 71개 방을 보존. 원 감독 분포와 종료 epoch 미확인 |
| PhaseCoder | 공식 JAX STFT·마이크 위치 인코딩·Transformer·3개 head. 공간 encoder의 2단계 감독 학습기를 원문 기반으로 추가 | 공개 가중치 95개 leaf 전체 복원 | 실제 다채널 파형 → azimuth/elevation/distance 확률 및 256차원 embedding | NOTSOFAR 129개 시험 회의에서 임베딩 식별 진단. 명목 기하를 사용했고 로컬 물리 방위각 오차를 낼 위치 정답이 없음 | 가중치 재학습 없이 추론 가능. 학습의 gradient·재시작·단계 전환을 점검. 원 RIR/라벨 인코딩·정확한 데이터 순서·TPU 분산 학습, 후속 Gemma 결합은 미검증 |
| ArrayDPS | 공식 diffusion prior·blind RIR·400단계 sampler·후처리. 공개 LibriTTS 학습 코드와 설정 확인 | 공식 anechoic EMA 434개 텐서 복원 | 실제 LibriCSS·NOTSOFAR → 두 음원 파형 → 동일 대역폭 ASR | LibriCSS 개발 10구간은 상위 세션 하나. NOTSOFAR 시험 4초 1구간. RTF·cpWER 측정 | 정답 화자 수·구간 조건부. 정답 SDR로 재시도하는 원 코드의 중단 조건 대신 사전 고정 횟수. 전체 재학습 불필요. 공식 trainer의 8 kHz 설정을 읽었고 LibriTTS 원음과 학습 의존성이 있어야 최적화 재실행 가능 |
| RAISE | Semantic router·DIRECT·IMAGINE·EXTRACT·검증 흐름 재구성. 비공개 프롬프트·라우팅 결정 일치 미확인 | Qwen/Stable Audio/SAM-Audio 구성요소 실행. 독립된 공동 학습 가중치가 없는 training-free 방법 | 외부 QA 음원에서 분기별 실행. 원 GPT-4o-mini가 직접 경로를 고른 전체 추론 미검증 | 네 코퍼스에 음향 추론 질문·보기·정답이 없어 원 정확도 미측정 | 학습으로 해결할 항목 없음. 해당 라우터 접근 및 원 프롬프트·적합한 QA 정답이 필요 |

각 셀의 실행 파일·로그 해시, 데이터셋별 범위 및 원문 수식과의 대응은 아래 자료에 있다.

[구조·가중치·추론·학습 진입점과 근거 CSV](../results/tables/local_model_readiness.csv) · [28개 모델·데이터셋 조합](../results/tables/local_baseline_dataset_status.csv) · [방법별 수식–코드 명세](specs) · [학습 시간 실측](training_time_audit_ko.md)
