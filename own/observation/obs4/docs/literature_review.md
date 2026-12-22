# OBS4 선행연구 대조

원문을 기반으로 34건을 대조했다. [가장 가까운 연구와 평가 수치](closest_prior_work.md), [기여별 선행 대조](novelty_matrix.md), [로컬 eHALT 원고](difference_from_ehalt.md)를 함께 참조한다. N/A는 논문·저자 공개 자료에서 해당 코드·정확한 가중치를 확인하지 못한 경우도 포함한다. 일반 툴킷이나 데이터 생성기 링크는 학습된 모델이나 전체 재현 패키지의 공개를 보장하지 않는다. 부제는 일부 생략하고 저자 다수는 첫 저자로 줄였다.

2026-12-18 기준 원문·학회 기록·저자 코드에서 확인한 범위다. 표의 링크는 원문과 해당 구현의 출처다. N/A는 공식 코드를 확인하지 못했거나 저자가 해당 실험을 보고하지 않은 경우다. 공개 저장소가 없다는 단정은 피했다. 기술보고서에는 확인한 버전을 표기했다. 배치 단위, 알고리즘 지연, 실측 처리 시간은 별도 개념이다. 아래 수치는 원 논문의 조건이며 OBS4 실험값에 합산하지 않는다. 마지막 열 쪽 차이점은 비교할 **연구 질문**이다. 구현과 성능은 실험별 보고서를 기준으로 한다.

|Paper|Authors|Venue / Year|Input|Output|Online / Offline|Multi-channel Support|Overlapping Speech Support|Weak Speaker Handling|Speaker Identity Tracking|Adaptive Channel Selection|Compute Constraints|Limitation|Difference from Our Method|Official Paper URL|Official Code URL|Official weights|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|PhaseCoder|Artem Dementyev·Wazeer Zulfikar 외|ICML 2026|파형과 xyz|방위·고도·거리 분포|250 ms 창|예|단일 분포|잡음 증강|없음|없음|6M|복수 ID 부재|중간 층의 두 번째 방향 검증|[PMLR](https://proceedings.mlr.press/v306/dementyev26a.html)|[DeepMind](https://github.com/google-deepmind/phasecoder)|[v1](https://github.com/google-deepmind/phasecoder/tree/main/checkpoints/v1)|
|Nemotron 3 Diarization|Ivan Medennikov 외|arXiv 2026|16 kHz mono|8슬롯 posterior|둘 다|아니오|예|고해상도 경계|AOSC|없음|99M|9인 이상 용량 제한|빈 슬롯에 공간적 증거 추가|[논문](https://arxiv.org/abs/2611.12246) · [카드](https://huggingface.co/nvidia/Nemotron-3-Diarization)|[Speech](https://github.com/NVIDIA-NeMo/Speech)|[NVIDIA](https://huggingface.co/nvidia/Nemotron-3-Diarization)|
|Streaming Sortformer|Ivan Medennikov 외|Interspeech 2025|mono|4슬롯 활동|스트리밍|아니오|예|별도 없음|도착순 cache|없음|80 ms 출력|슬롯 포화|기존 슬롯 보존과 추가 복구의 동시 평가|[ISCA](https://www.isca-archive.org/interspeech_2025/medennikov25_interspeech.html)|[NeMo](https://github.com/NVIDIA/NeMo)|[논문 v2](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2)|
|LS-EEND|Di Liang·Xiaofei Li|TASLP 2025|음향 특징|프레임별 다중 라벨|프레임 순차|아니오|예|별도 없음|온라인 attractor|없음|시간 선형|공간 단서 없음|기존 출력 수정의 순효과 평가|[논문](https://arxiv.org/abs/2410.06670)|[FS-EEND](https://github.com/Audio-WestlakeU/FS-EEND)|N/A|
|SpkGuideDOA|Yongseok Choi·Davin Kim·Joon-Hyuk Chang|Interspeech 2026|다채널 STFT|화자별 DP-IPD와 방향|인과 모듈·pooling|예|최대 2|근접각 분리|국소 PIT|없음|2.8M, 1.1 GFLOP/s|장기 발화 ID 미평가|장기 슬롯 연결과 누락별 추적|[ISCA](https://www.isca-archive.org/interspeech_2026/choi26g_interspeech.pdf)|N/A|N/A|
|SA-S2SND|Li Li·Ming Cheng·Juan Liu·Ming Li|Interspeech 2026|음향·SRP-DNN DOA|활동과 갱신 임베딩|블록 1차·오프라인 2차|예|예|방향 분리|등록 버퍼|가중 결합|16.56/45.96M 변형|전처리까지 인과성 별도|동결 모델에서 중첩 누락량 직접 측정|[ISCA](https://www.isca-archive.org/interspeech_2026/li26la_interspeech.pdf)|N/A|N/A|
|Spatially Aware Self-Supervised Models for Multi-Channel Neural Speaker Diarization|Jiangyu Han 외|ICASSP 2026|다채널 WavLM|구간·군집|오프라인|예|예|공간 attention|VBx|임베딩 선택·가중|pruned 변형|전 채널 인코딩|정밀 처리 전 subset을 결정|[MERL](https://www.merl.com/publications/TR2026-047)|[DiariZen](https://github.com/BUTSpeechFIT/DiariZen)|N/A|
|Improving Streaming Speaker Diarization for LLM Based Multi-talker Speech Understanding|Ju Lin 외|Interspeech 2026|안경 배열|화자 역할·전사|스트리밍|예|역할 분리|분리 후 분류|역할 수준|빔 정규화|경량 Conformer|다자 ID 제한|기존 8슬롯과 연결|[ISCA](https://www.isca-archive.org/interspeech_2026/lin26f_interspeech.pdf)|N/A|N/A|
|Spatio-spectral diarization of meetings|Tobias Cord-Landwehr·Tobias Gburrek 외|Interspeech 2025|배열 또는 분산 마이크|화자별 구간|전체 군집|예|예|분리·강화|전역 군집|없음|TDOA·군집|전체 세션 의존|마감이 있는 슬롯 갱신|[논문](https://arxiv.org/abs/2506.16228)|[fgnt](https://github.com/fgnt/spatiospectral_diarization)|N/A|
|Target-Speaker Voice Activity Detection|Ivan Medennikov 외|Interspeech 2020|MFCC·i-vector|4인 VAD|오프라인|다채널 확장|예|화자 조건부|초기 i-vector·반복|attention|BLSTMP|초기 프로파일 의존|별도 등록 없는 스트리밍|[ISCA](https://www.isca-archive.org/interspeech_2020/medennikov20_interspeech.pdf)|N/A|N/A|
|Online Neural Speaker Diarization With Target Speaker Tracking|Weiqing Wang·Ming Li|TASLP 2024|블록·과거 임베딩|활동과 프로파일|온라인|확장 있음|예|이력 기반|자체 갱신|하드 선택 없음|블록 지연|오염 전파 가능|방향 잔여와 보수적 추가의 기여 검증|[IEEE](https://ieeexplore.ieee.org/abstract/document/10768974)|N/A|N/A|
|When the Output Goes Silent, HTR|Wenxuan He 외|arXiv 2026|Sortformer pre-head|최고 순위 1인 복원|스트리밍|아니오|복원은 전 슬롯 비활성 시|miss 직접|기존 순위|없음|추가 480 ms|이미 1인이 활성인 중첩 사각지대|비활성 슬롯 간 화자별 재순위|[논문](https://arxiv.org/abs/2612.05889)|N/A|N/A|
|Why Do Low-Activity Speakers Disappear in Speaker Diarization?|Fumiaki Yamaguchi|arXiv 2026|Nemotron 등 출력|누락 분류·재할당|오프라인|주요 경로 mono|분석|저활동 화자 직접|윈도 간 정합|없음|재처리|8인 이내 개선 제한|프레임별 음량 차·순효과|[논문](https://arxiv.org/abs/2611.19160)|[사용 라이브러리](https://github.com/panchorange/voxmap)|N/A|
|Beyond DER, Speaker Counting in Crowded End-to-End Diarization|Lahiru Samarakoon·Hongxu Zhu|arXiv 2026|mono|활동·화자 수|오프라인|downmix|예|화자별 가중|attractor|없음|대규모 재훈련|발화량과 음압의 차이|저음량에 의한 누락 분리|[논문](https://arxiv.org/abs/2609.27315)|N/A|N/A|
|SLT-IME|Feng Ma 외|ICASSP 2024|초기 diarization·배열|활동·마스크|긴 청크 반복|예|예|저 SNR 보정|초기 ID|없음|반복 추정|기존 결과 광범위 수정|추가 전용 결정의 손상 검증|[저자 PDF](https://sprateam-ustc.github.io/Publications/fengma-2024.pdf)|N/A|N/A|
|Multi-Channel EEND with Distributed Microphones|Shota Horiguchi 외|ICASSP 2022|분산 채널|2인 활동|오프라인|예|예|별도 없음|PIT|dropout 훈련|시간·채널 attention|전역 ID 추적 미검증|고정 호출 비용에서 복구|[논문](https://arxiv.org/abs/2110.04694)|N/A|N/A|
|TS-SEP|Christoph Boeddeker 외|TASLP 2024|오디오·추정 화자 벡터|TF 마스크·활동|오프라인|예|예|조건부 분리|초기 임베딩|없음|마스킹 또는 빔|추정 임베딩 필요|전사 없이 슬롯 복구 자체 평가|[MERL](https://merl.com/publications/docs/TR2024-006.pdf)|[저자](https://github.com/merlresearch/tssep)|N/A|
|SPATEX|Wen Wen·Changda Chen 외|arXiv 2026|배열·좌표·목표 DOA|마이크별 target image|구간 처리|가변|예|지정 방향 추출|방향만|유효 채널 마스크|다채널 출력|목표 DOA 필요|미관측 약화자 방향 추정|[논문](https://arxiv.org/abs/2611.03119)|[저자](https://github.com/Wenanzhi/SPATEX)|[epoch 85](https://github.com/Wenanzhi/SPATEX/tree/main/checkpoints)|
|Channel and channel subband selection for speaker diarization|Ahmed Isam Ahmed 외|Computer Speech & Language 2022|분산 마이크|전단 특징·분할|회의 단위|예|N/A|잔향 회피|후단|품질·다양성·대역|선택 비용|실시간 누락별 검증 없음|복원·추가 오류 공동 평가|[원문](https://doi.org/10.1016/j.csl.2022.101367)|N/A|N/A|
|Communication-Cost Aware Microphone Selection|Jonah Casebeer·Jamshed Kaikaus·Paris Smaragdis|ICASSP 2021|ad hoc 배열|강화 음성|프레임별 요청|예|음성·잡음|잡음 억제|없음|순차 요청|통신 벌점|ID 손실 없음|동일 k에서 약한 화자 검증|[논문](https://arxiv.org/abs/2011.07348)|[저자](https://github.com/jmcasebeer/cost_aware_enhancement)|N/A|
|DeepFIR, Towards Sub-millisecond Latency Real-Time Speech Enhancement Models on Hearables|Artem Dementyev 외|arXiv 2024|음성|강화 파형|DSP 실시간|단일 경로|N/A|잡음 억제|없음|없음|626k LSTM|분리 ID 없음|DSP 단계와 전체 추론 계측 구분|[논문](https://arxiv.org/abs/2409.18239)|[보충자료](https://google-research.github.io/sound-separation/papers/deepfir/)|N/A|
|MC-TSE with Seamless Speaker Enrollment|Tongtao Ling 외|arXiv 2026|양이 배열|목표 음성|스트리밍|예|예|정면 등록 후 추적|단일 표적|없음|등록 1.05, 추출 0.94 GMAC/s|정면 표적 조건|동시 후보의 미검출 ID 결정|[논문](https://arxiv.org/abs/2612.18019)|N/A|N/A|
|Semi-Supervised Joint Separation and Diarization for Multichannel Noisy Speech Mixtures|Yuto Nozaki 외|Interspeech 2026|다채널 noisy mixture|분리·구간|오프라인|예|예|잡음 모델|신경 FCASA|없음|공분산 추정|합성 위주|제한 채널 인과 복구|[ISCA](https://www.isca-archive.org/interspeech_2026/nozaki26_interspeech.pdf)|N/A|N/A|
|SCA-TSVAD|Hongyu Zhang·Ming Cheng·Jing Feng·Ming Li|Interspeech 2025|채널별 fbank와 화자 벡터|4인 활동|오프라인·oracle VAD|예|예|채널 마스크|초기 군집과 반복 갱신|가용 채널 attention|16초 창|정답 무음 제거|정밀 처리 전 관측 선택|[ISCA](https://www.isca-archive.org/interspeech_2025/zhang25p_interspeech.pdf)|[데이터 생성](https://github.com/SCATSVAD/DataSimu)|N/A|
|Source cancellation in cross-correlation functions for broadband multisource DOA estimation|David Díaz-Guerra·José R. Beltrán|Signal Processing 2020-05|GCC|여러 방위|반복 추정|예|예|강한 방향 억제|없음|없음|반복 공간 탐색|화자 신원 부재|투영 이후 ID 회복과 손상|[DOI](https://doi.org/10.1016/j.sigpro.2019.107442)|N/A|N/A|
|Reference Channel Selection by Multi-Channel Masking|Wang Dai 외|EUSIPCO 2024-08|양이 신호|강화 파형|구간 평가|예|예|표적별 마스크|지정 표적|학습 정답 채널 최적화|이중 마스크|다중 활동 미평가|추론 전 정밀 채널 선택|[학회본](https://eurasip.org/Proceedings/Eusipco/Eusipco2024/pdfs/0000241.pdf)|N/A|N/A|
|Collapse of Learned Per-Bin Microphone Array Weighting|Jian Zhu 외|arXiv 2026-12|채널별 크기·복소 스펙트럼|ASR|구간 평가|예|회의|최대 크기 편향|없음|TF 가중|전체 채널|ASR 중심|단순 최대값으로 대체 가능한지 검증|[논문](https://arxiv.org/abs/2612.00837)|N/A|N/A|
|Uncertainty-Guided Counterfactual Sensor Selection|Shirong Guo 외|arXiv 2026-10-26|손상 센서 창과 신뢰도|수락·복원·이관|통제된 복원 replay|복수 센서|N/A|손상 센서 복원|없음|가치 예측|비용과 위험|실제 재획득과 차이|동시 화자별 오류 차이|[논문](https://arxiv.org/abs/2610.35344)|N/A|N/A|
|COVA-MTL|Minjun Kim·Gyuho Choi|Mathematics 2026-12-13|운전 장면 preview|부분집합 및 4과제 분류|고비용 분기 전 결정|복수 양식|N/A|결측 입력|없음|손실차 예측|분기 비용|화자 시간 이력 부재|기저 슬롯 보존 및 추가 오류 구분|[DOI](https://doi.org/10.3390/math14244606)|N/A|N/A|
|Task-Aware Multi-Modal Sensing Control for IoT Systems|Yeunwoong Kyung 외|Sensors 2026-09-22|무선·기기 센서|위치와 감지 설정|폐루프 평가|복수 양식|N/A|낮은 신뢰도|없음|수준 조절|모델링 에너지|전력 실측 구분|현재 블록별 ID 정답 이득|[DOI](https://doi.org/10.3390/s26196001)|N/A|N/A|
|VOILA|Mustafa Bilgic·Lise Getoor|AAAI 2007|부분 특징과 비용|획득 집합과 분류|순차 획득|범용 특징|N/A|N/A|없음|정보가치|특징·오분류 비용|확률모형 필요|다중라벨 활동의 직접 효용|[저자](https://linqs.org/assets/resources/bilgic-aaai07.pdf)|N/A|N/A|
|The Lagrangian Structure of Cost-Penalized Active Feature Acquisition|Joseph Bingham|arXiv 2026-10-15|특징 일부·비용|획득 또는 종료|순차 정책|범용 특징|N/A|N/A|없음|정보이득|비용과 예산|대규모 최적성 미보장|같은 비용에서 행동 차이 측정|[논문](https://arxiv.org/abs/2610.21919)|N/A|N/A|
|MOSEL|Bodun Hu 외|EMNLP 2024|서빙 부하와 프로파일|양식별 실행 설정|오프라인 프로파일·온라인 선택|복수 양식|N/A|N/A|없음|동적 양식 선택|서비스 지연·정확도|배치 서버|개별 회의 관측의 한계효용|[ACL](https://aclanthology.org/2024.emnlp-main.501/)|N/A|N/A|
|Wireless group conversation enhancement with the Tympan open-source hearing aid platform|Ryan M. Corey|WASPAA 2025 시연|근접 2·원격 2 마이크|양이 강화 음성|하드웨어 실시간|예|그룹 대화|원격 전달|송신기별 필터|없음|4입력 보청기|별도 무선 마이크|원격 화자별 신호 없이 슬롯 회복|[시연](https://www.waspaa.com/waspaa25/proceedings/WASPAA2025-294.pdf)|N/A|N/A|

## 학습 신호와 평가에서 유의할 차이

아래 번호는 위 표의 행 순서이며 링크한 원문을 근거로 한다.

1. PhaseCoder는 LibriSpeech와 150만 합성 RIR, 3–8개 마이크를 사용한다. 250 ms 창의 STFT와 위치를 Transformer로 통합하고 분류 손실의 방위·고도·거리 가중치는 1, 1, 0.5이다. LOCATA 등에서 각도 오차와 허용각 정확도를 본다. 단일 softmax의 2위 bin을 두 번째 화자라고 해석할 수 없다.
2. Nemotron은 31층 RoPE Transformer와 subpixel upsampling을 사용한다. 실측 수동·의사 라벨 약 1만 시간과 합성 82,600여 시간에 도착순·순열·활성·phantom loss를 적용한다. AMI, AliMeeting, DIHARD III 등은 overlap 포함 zero collar, CALLHOME은 250 ms다. [모델 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization)는 ICSI 전체를 포함한다.
3. Streaming Sortformer는 FastConformer와 Transformer, 가변 chunk, 도착순·순열 학습, posterior 기반 캐시 압축을 쓴다. 합성 5,150 h와 실제 2,030 h로 학습하고 지연 설정별 DER을 비교한다.
4. LS-EEND는 Switchboard·SRE 모사 대화에서 인원과 길이를 점진적으로 늘린다. causal Conformer와 retention, 온라인 attractor 및 프레임 활동 학습을 결합하고 CALLHOME·DIHARD·AMI의 DER과 RTF를 본다.
5. SpkGuideDOA는 LibriSpeech와 gpuRIR로 이동 음원 5초 장면을 만든다. 화자별 가이드의 VAD 보조 손실과 직접음 IPD 회귀에 동일한 PIT를 적용한다. LOCATA task 3–6의 구면 각도 MAE·누락·오경보는 방위 단독 MAE와 다르다.
6. SA-S2SND는 VoxCeleb2 혼합에 모사 방향을 넣고 실제 AliMeeting 등에는 SRP-DNN을 쓴다. ResNet·Conformer 및 두 decoder를 단계별 학습한다. 과거·현재·우측 문맥과 신뢰도 가중 프로파일을 쓰며 AliMeeting zero-collar DER을 평가한다. WPE와 두 번째 패스의 미래 의존성을 별도로 봐야 한다.
7. Han 등은 WavLM 앞 4개 층에 채널 통신을 추가해 국소 EEND를 훈련하고 임베딩을 선택하거나 결합한다. AMI·AliMeeting·AISHELL-4·NOTSOFAR·CHiME-6에서 oracle 군집과 VBx를 나누며 CHiME만 250 ms collar다.
8. Lin 등은 LibriSpeech 모사 장면에서 분리기를, 실제 1천 녹음의 사람 주석으로 F0·RMS 등을 받는 GBDT를 학습한다. NLCMV로 기하 차이를 줄이며 3개 언어쌍의 WER·역할 배정 오류를 본다.
9. Spatio-spectral은 TDOA 벡터의 시간 제약 군집화, 강화 구간 임베딩과 전역 군집을 쓴다. 다채널 학습 없이 LibriCSS와 같은 모임을 재녹음한 LibriWASN을 비교한다. 두 데이터의 독립성 가정에 주의한다.
10. TS-VAD는 CHiME-6 강제 정렬과 음성·비표적 예시를 이용한다. 4개 i-vector에 공유 BLSTMP와 공동 판정기를 적용한다. 반복 갱신과 채널 결합을 개발·평가 분할의 DER로 검증한다.
11. [온라인 TS-VAD 저자 원문](https://sites.duke.edu/dkusmiip/files/2024/11/main_taslp_weiqing_24.pdf)은 VoxCeleb2 사전학습 ResNet/Conformer를 사용한다. 모사 대화에서 실측으로 전환하며 블록 활동으로 프레임 벡터를 집계한다. DIHARD III와 AliMeeting DER을 비교한다.
12. HTR은 frozen pre-head를 64차원으로 투영하고 단방향 GRU를 speech BCE로 학습한다. 학습 415개 녹음과 dev 35개를 쓰며 6개 코퍼스에서 overlap 포함 zero collar로 Miss·FA·confusion을 측정한다. 원래 postprocessing 확정 대기 480 ms를 추가한다.
13. 저활동 화자 진단은 990개 녹음에서 overlap·병합·miss를 분류하고 파일 기준 309/681로 보정·평가한다. 재학습 없이 긴 회의의 윈도별 신원을 재배정한다. 30분 조건의 사후 선택을 저자들이 명시한다.
14. Beyond DER는 약 8만 시간 LibriSpeech 모사 대화와 실측 7개 코퍼스를 활용한다. attractor 존재와 활동의 결합 손실을 화자별 가중하고 JER·화자 수 오차·DER을 함께 평가한다.
15. SLT-IME는 초기 활동으로 cACGMM을 초기화하고 화자·잡음별 TF 마스크를 반복 추정한 뒤 임계화한다. 이 단계는 지도식 추출기 재학습 없이 CHiME-6·DiPCo·Mixer6에서 DER과 WER을 검증한다.
16. 다채널 EEND는 SRE·Switchboard 2인 대화와 10채널 RIR 모사, MUSAN, CSJ를 사용한다. 채널·시간 attention 또는 co-attention과 순열 기반 활동 학습, 채널 dropout의 DER을 비교한다.
17. TS-SEP는 합성 LibriSpeech 회의에서 TS-VAD로 초기화한 뒤 TF 분리 목표로 전환한다. LibriCSS에서 임베딩 추정과 마스킹·빔포밍에 따른 인식 오류를 평가한다.
18. SPATEX는 LibriSpeech clean 100/dev/test에서 8 kHz 3인 혼합을 합성한다. 간격 ≥15°, 간섭원별 SIR ±5 dB, 추가 잡음 없음이다. 마이크별 잔향 target과 IPD·복소 coherence의 보존을 학습하고 SI-SNRi·PESQ·STOI 등을 본다.
19. 채널·subband 선택은 품질과 다양성, 잔향에 따른 대역 선택을 beamforming과 비교한다. RT-05S 및 CHiME-6 Track 2가 평가 대상이다. 공개 초록·발췌로 확인하여 세부 학습 및 지연 설정은 N/A다.
20. 비용 기반 마이크 선택은 Microsoft Scalable Noisy Speech 음성·잡음과 이동 음원 RIR을 이용한다. attention 기반 요청 횟수 벌점과 스펙트럼 복원 손실을 결합하여 고정 마이크 수와 비교한다.
21. DeepFIR는 CHiME-2 WSJ0에서 학습한 LSTM으로 최소 위상 FIR을 갱신하고 샘플별로 처리한다. SI-SDRi와 실제 DSP 지연·명령 처리량을 구분해 측정한다.
22. MC-TSE는 LibriSpeech, RIR·HRTF와 시제품 녹음을 사용한다. 정면 ±30° 등록, 주파수별 특징, direct-path 목표 및 Silero 활동 라벨을 결합한다. 두 번째 수집 세션에서 개별 녹음의 재혼합으로 평가했다.
23. Nozaki 등은 LibriSpeech와 DEMAND로 4채널·최대 4인 장면을 구성했다. 활동 주석·혼합 신호·환경 잡음으로 음원 분리와 잡음 억제를 학습한다. 합성 test 198개에 DER과 SDR·STOI·PESQ를 함께 쓴다.
24. SCA-TSVAD는 ResNet34의 프레임·등록 벡터와 채널별 유효성 마스크를 이용해 BCE로 학습한다. SonicSim·AliMeeting 모사 배열과 실측을 다룬다. 합성 표 1에는 oracle VAD와 250 ms collar를 적용했다. 채널 가중과 채널 사전 선택의 비용은 다르다.
25. GCC 제거는 학습 없이 강한 방향의 상관 기여를 투영한 뒤 SRP를 반복한다. [저자 공개 PDF](https://zaguan.unizar.es/record/165789/files/texto_completo.pdf)는 음원 상대 전력·반향을 바꾸며 두 번째 방향의 5° 성공률을 평가한다.
26. [Dai 외](https://arxiv.org/pdf/2406.03228)는 SPEAR D4의 모사 다자 대화에서 양이 마스크를 합하고, 훈련 시 가장 높은 SI-SDR의 깨끗한 기준 채널로 손실을 계산한다. 정답의 최적화와 실제 정밀 처리 채널의 축소는 서로 다르다.
27. Zhu 외는 화자 회의 ASR과 크기 기반 채널 가중을 공동 학습한다. 최대 크기 복사와 학습 가중의 CER이 AISHELL-4에서 39.27/39.44%, AliMeeting에서 29.86/29.72%다. 입력 위상·기하를 보지 않는 해당 scorer의 결과다. 모든 채널 학습의 실패로 확대하지 않는다.
28. Guo 외는 동결 PGIK-Fusion에서 손상 창의 각 센서를 원상 복구한 분류 손실 차이로 가치를 회귀한다. LARa 미관측 피험자의 7개 손상 설정에서 실행 비율을 맞춘 무작위 대비 자동 처리 정확도 +18.5%p다. 보조 풍력터빈 실험은 사건 내부 분할이다. 통제된 복원은 정답 신호 접근이 가능한 분석이고 실장 센서 요청 비용과 구분된다.
29. COVA-MTL은 preview에서 유효한 양식 부분집합마다 과제별 손실 변화를 예측하고 최소 집합을 정한다. AIDE의 운전자 감정·행동과 교통·차량 상태 4과제에서 seed 3개의 평균 정확도 85.40±0.61%, 양식 수 3.76±0.49다. 양식별 사전 가치 추정이 OBS4와 직접 겹친다.
30. TA-MSC는 실내 위치 추론의 상위 점수 차에 따라 Wi-Fi, BLE, 셀룰러, 기기 센서를 조절한다. 기기 간 평가 Top-1은 96.14%, 최대 설정은 97.37%다. 에너지는 모델로 산출했다.
31. VOILA는 베이지안 네트워크에서 분류 기대비용을 낮출 특징 집합을 구조적으로 탐색한다. 5개 실데이터에서 획득비용과 오분류 비용을 비교한다. 기대 정보가치의 선례다.
32. Bingham은 예상 정보이득과 비용 벌점의 차이를 사용하고 하드 예산 최적 정책과의 차이를 분해한다. 4,000개 소규모 정확해와 MIMIC-IV 규모의 진단 범위가 다르다. 정보 엔트로피를 줄이는 행동과 특정 화자 오류를 줄이는 행동은 일치할 필요가 없다.
33. MOSEL은 ViLT·HuBERT·MMSA 등 양식 조합별 지연·메모리·정확도를 미리 재고 부하에 맞게 선택한다. 서버 요청 시나리오에서 처리량과 완료 시간, SLO 충족을 평가한다. 실제 마이크 도착부터 확정 출력까지의 측정과 직접 비교할 수 없다.
34. Corey의 Tympan 시연은 각 원격 마이크에 두 개의 적응 필터를 두고 귀 위치의 양이 응답 초기 부분을 추정해 시간·스펙트럼을 정렬한다. 별도의 신경망 학습 없이 4입력 기기에서 대화를 시연한다. 화자 ID 정답이나 DER 평가는 N/A다.

## 인용 경로와 대조 원칙

저활동 화자 논문의 §2가 인용한 [Beyond DER](https://arxiv.org/abs/2609.27315)와 [Nemotron](https://arxiv.org/abs/2611.12246)을 함께 검토했다. 전자는 화자별 손실 가중과 인원수 추정, 후자는 도착순·슬롯 유지와 배포 시 설정의 출처다. [HTR](https://arxiv.org/pdf/2612.05889)이 비교한 [Streaming Sortformer](https://www.isca-archive.org/interspeech_2025/medennikov25_interspeech.html)의 원 논문과 사용한 v2.1의 버전을 구분한다. [SA-S2SND](https://www.isca-archive.org/interspeech_2026/li26la_interspeech.pdf)의 다중 방향 검출과 [GCC 제거](https://doi.org/10.1016/j.sigpro.2019.107442)는 제거에 쓰는 표현이 다르며 두 방법 모두 방향 제거 자체가 선례임을 보인다. 최신 arXiv 원고에는 심사 완료나 학회 채택을 가정하지 않았다.
