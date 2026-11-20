# Adversarial literature review — 2026-11-05 cutoff

결론: 누락 화자, 공간 조건부 추출, LLM 재청취, 비용 기반 도구 선택, 음향 검증은 각각 이미 연구됐다. 이들을 연결하는 것만으로 algorithmic novelty를 주장할 수 없다. 본 검토는 1차 자료를 확인한 비교이며 전체 문헌에 대한 부재 증명은 아니다.

원문 title/날짜는 `results/literature/primary_metadata.json` 및 보관된 HTML/PDF로 추적한다. 학회가 확인되지 않은 항목은 preprint로 남겼다. “코드/가중치 미확인”은 공개되지 않았다는 단정이 아니다. RAISE는 웹 도구의 접근 실패 뒤 공식 PDF를 직접 받아 확인했다. 기존 보고서에서 인용된 별칭도 정확한 제목으로 다시 구별했다.

## 정확한 서지·재현성·중복 위험

| Method | 검증된 정확한 제목 / 1차 자료 | 발표 | 코드·checkpoint | 연구 중복 |
|---|---|---|---|---|
| DABse | [Deep Ad-hoc Beamforming Based on Speaker Extraction for Target-Dependent Speech Separation](https://arxiv.org/abs/2012.00403) | 2020 preprint; Speech Communication 2022 | 공식 코드/가중치 미확인 | Target-dependent channel selection와 neural mask/MVDR 조합은 기존 기능이다. |
| PickNet | [PickNet: Real-Time Channel Selection for Ad Hoc Microphone Arrays](https://www.microsoft.com/en-us/research/publication/picknet-real-time-channel-selection-for-ad-hoc-microphone-arrays/) | ICASSP 2022 | 공식 논문 페이지 확인; 코드/가중치 미확인 | Frame-level microphone switching; 단일 active talker 가정의 범위를 구별한다. |
| Cost-aware mic selection | [Communication-Cost Aware Microphone Selection For Neural Speech Enhancement with Ad-hoc Microphone Arrays](https://arxiv.org/abs/2011.07348) | 2020 preprint; ICASSP 2021 | 코드/가중치 미확인 | 마이크 선택과 enhancement의 공동학습 및 communication cost 최적화가 이미 존재한다. |
| TS-SEP | [TS-SEP: Joint Diarization and Separation Conditioned on Estimated Speaker Embeddings](https://arxiv.org/abs/2303.03849) | 2023 preprint; IEEE TASLP 2024 | [core](https://github.com/merlresearch/tssep), [recipe/checkpoint links](https://github.com/fgnt/tssep_data) 확인; 미실행 | 추정 speaker embedding 기반 diarization/separation 공동 모델. ASR action scheduling과는 구별. |
| GPU GSS | [GPU-accelerated Guided Source Separation for Meeting Transcription](https://arxiv.org/abs/2212.05271) | Interspeech 2023 | [공식 코드](https://github.com/desh2608/gss), 학습 checkpoint 불필요; 실행 | 기존 activity로 target-conditioned extraction. 누락 speaker inventory를 자동 보완하는 것으로 해석할 수 없다. |
| CHiME-8 STCON | [STCON System for the CHiME-8 Challenge](https://arxiv.org/abs/2410.13411) | CHiME-8 workshop 2024 / arXiv | [공식 baseline recipes](https://github.com/espnet/espnet/tree/master/egs2/chime8_task1); STCON 전체 checkpoint 실행 미확인 | GSS/TSE/refinement 계열과 직접 경쟁해야 한다. 본 DiariZen-GSS screen은 challenge 최고 시스템 재현이 아니다. |
| CHiME-8 NTT | [Microphone array geometry-independent multi-talker distant ASR: NTT system for DASR task of CHiME-8 challenge](https://doi.org/10.1016/j.csl.2025.101820) | Computer Speech & Language 2025 | publisher 확인; 전체 코드/가중치 미확인 | Geometry-independent multichannel counting/EEND-VC/TS-VAD/SP-MWF 계열. 단순 공간+AI 결합은 차별점이 아니다. |
| MC-LExt | [MC-LExt: Multi-Channel Target Speaker Extraction with Onset-Prompted Speaker Conditioning Mechanism](https://arxiv.org/abs/2510.15437) | 2025 preprint; ICASSP 2026 (author CV) | 코드/가중치 미확인 | Onset prompting을 통한 target conditioning; unknown target 생성과 구별. [author venue](https://zqwang7.github.io/cv/Zhong-Qiu_Wang_cv.pdf) |
| PATSE | [Position-Aware Target Speaker Extraction for Long-Form Multi-Party Conversations: A Diarization-Free Framework for ASR](https://arxiv.org/abs/2606.29497) | Interspeech 2026 accepted (arXiv comments) | 공식 공개 코드/checkpoint 미확인 | DOA별 target stream에서 VAD를 후처리하므로 기존 diarization이 없는 발화 탐색 주장과 강하게 겹친다. 고정 위치·sparse activity·replayed/real conversation 평가까지 비교해야 한다. |
| Directional-SpeechLLaMA | [Thinking in Directivity: Speech Large Language Model for Multi-Talker Directional Speech Recognition](https://arxiv.org/abs/2506.14973) | Interspeech 2025 | [ISCA](https://www.isca-archive.org/interspeech_2025/xie25_interspeech.pdf); 코드/가중치 미확인 | Directional beamforming과 speech LLM의 결합은 기존 기능. 본 논문의 별칭과 정확한 제목을 구별했다. |
| PhaseCoder | [PhaseCoder: Microphone Geometry-Agnostic Spatial Audio Understanding for Multimodal LLMs](https://arxiv.org/abs/2601.21124) | ICML 2026 (공식 author/repository) | [공식 코드와 checkpoints/v1](https://github.com/google-deepmind/phasecoder) 확인; 미실행 | Raw multichannel와 microphone coordinates로 spatial embedding 및 거리/각도 추정. Geometry-agnostic은 좌표 입력이 없다는 뜻이 아니다. |
| Dixtral | [Grounding Spoken LLMs in Multi-Speaker Audio via Diarization Conditioning](https://arxiv.org/abs/2606.18134) | Interspeech 2026 | [공식 코드](https://github.com/BUTSpeechFIT/Dixtral), [weights](https://huggingface.co/BUT-FIT/Dixtral) 확인; 미실행 | Diarization-conditioned spoken LLM; 외부 diarization 누락을 자동 고친다고 볼 근거는 별도 필요. |
| DiarizationLM | [DiarizationLM: Speaker Diarization Post-Processing with Large Language Models](https://arxiv.org/abs/2401.03506) | Interspeech 2024 | [공식 코드](https://github.com/google/speaker-id/tree/master/DiarizationLM), [weights](https://huggingface.co/google/DiarizationLM-8b-Fisher-v2) | Transcript speaker-label correction은 이미 알려져 있다. 음향적으로 없는 텍스트를 생성하는 것과 실제 누락 발화 복구는 다르다. |
| RAISE | [RAISE: Resolving Ambiguity in Audio Understanding with Imagination and Selective Extraction](https://www.isca-archive.org/interspeech_2026/lin26i_interspeech.html) | Interspeech 2026 | 공식 HTML/PDF 내려받아 확인; 코드/가중치 release 미확인 | DIRECT/IMAGINE/EXTRACT routing, target extraction, acoustic re-evaluation 및 invalid/low-energy fallback이 이미 있다. Multi-audio clips를 microphone multichannel로 오해하지 않는다. |
| CoFi-Agent | [Bridging the Perception Gap: A Lightweight Coarse-to-Fine Architecture for Edge Audio Systems](https://arxiv.org/abs/2601.15676) | arXiv 2026; 학회 미확인 | 코드/가중치 미확인 | Coarse-to-fine uncertainty routing과 re-listen/ASR 도구, edge/cloud 비용 절충이 이미 연구됐다. |
| ReListen | [ReListen: Training-Free Evidence Localization in Hour-Long Audio with Frozen Audio Language Models](https://arxiv.org/abs/2611.04480) | arXiv 2026-11-03; cutoff 내 | 공식 release 코드/가중치 미확인 | Frozen ALM evidence scan뿐 아니라 appendix K–N에 acoustic detector 후보 union, cross-fit logistic fusion, ordinal posterior, cost ablation이 있다. 단순 후보+LLM fusion도 차별점이 아니다. 미전사 화자 복구나 joint spatial-ASR budget은 별도 검증 대상. |
| RECOVER | [RECOVER: Robust Entity Correction via agentic Orchestration of hypothesis Variants for Evidence-based Recovery](https://arxiv.org/abs/2603.16411) | arXiv 2026; 학회 미확인 | 코드/가중치 미확인 | Multi-hypothesis ASR entity repair와 evidence-constrained verification은 기존 기능. Entity omission을 whole utterance discovery로 확대 해석하지 않는다. |
| READ | [Read What You Hear: Reference-Free Hypotheses Evaluation with Acoustic Discrepancy](https://arxiv.org/abs/2606.04680) | Interspeech 2026 accepted; arXiv revised 2026-10-28 | 코드/가중치 미확인 | Reference-free acoustic discrepancy를 이용한 hypothesis 평가/개선. 독립 음향 검증 그 자체는 신규 알고리즘 주장이 될 수 없다. |
| SIMA | [Selective Invocation for Multilingual ASR: A Cost-effective Approach Adapting to Speech Recognition Difficulty](https://arxiv.org/abs/2505.16168) | Interspeech 2025 | [ISCA](https://www.isca-archive.org/interspeech_2025/xue25_interspeech.pdf); 코드/가중치 미확인 | Speech difficulty별 ASR 호출 및 비용 절감은 이미 알려졌다. |
| Beyond DER | [Beyond DER: Speaker Counting in Crowded End-to-End Diarization](https://arxiv.org/abs/2609.27315) | arXiv 2026-09-23; 학회 미확인 | 코드/가중치 미확인 | Crowded EEND의 low-activity speaker under-count를 명시적으로 다루고 speaker-weighted existence/activity loss를 제안한다. Rare-speaker omission 문제 발견 자체의 novelty는 기각. |
| Multi-step TSE | [Training-Free Multi-Step Inference for Target Speaker Extraction](https://arxiv.org/abs/2603.10921) | arXiv 2026; 학회 미확인 | 코드/가중치 미확인 | Frozen TSE의 반복 적용 및 metric-dependent 선택. 추가 처리의 이득/손상 문제는 이미 존재한다. |
| Enhancement distortions | [Rethinking Processing Distortions: Disentangling the Impact of Speech Enhancement Errors on Speech Recognition Performance](https://arxiv.org/abs/2404.14860) | 2024 preprint; 최종 학회 미확인 | 코드/가중치 미확인 | Enhancement artifact가 downstream ASR을 손상시킬 수 있다는 현상 자체는 신규가 아니다. |
| Neural robust MVDR | [Joint Learning of Covariance Estimation and White Noise Gain for Robust MVDR Beamforming](https://arxiv.org/abs/2606.24137) | Interspeech 2026 accepted | 코드/가중치 미확인 | Covariance와 white-noise-gain의 joint learning. 공간 필터와 neural predictor의 결합은 선행됨. |
| Listen first | [Listen first: Output-based multi-microphone speech enhancement](https://arxiv.org/abs/2607.12529) | arXiv 2026; 학회 미확인 | 코드/가중치 미확인 | Output-based filter evaluation/selection은 input confidence 이상의 선택 기준과 겹친다. |
| DiariZen compact | [Fine-tune Before Structured Pruning: Towards Compact and Accurate Self-Supervised Models for Speaker Diarization](https://arxiv.org/abs/2505.24111) | Interspeech 2025 | [공식 코드](https://github.com/BUTSpeechFIT/DiariZen), [사용 checkpoint](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2) | 공개 overlap-aware powerset/VBx baseline을 실제 실행했다. 이 행의 compact paper와 사용한 large checkpoint를 동일 모델로 취급하지 않는다. |
| DiariZen efficient | [Efficient and Robust Speaker Diarization via Structured Pruning of Self-Supervised Models](https://arxiv.org/abs/2506.18623) | 2025 preprint; 최종 학회 미확인 | DiariZen repository 확인 | Structured pruning의 계산 효율. 고정 모델 개선과 동적 recovery scheduling은 별도 문제. |
| Unknown-event audio diarization | [Audio Diarization: A New Paradigm for Exploring Audio Recordings with Unknown Event Classes](https://arxiv.org/abs/2607.12703) | arXiv 2026; 학회 미확인 | 코드/가중치 미확인 | Unknown event class 탐색과 overlap은 관련되지만 speaker-attributed missed utterance와 같지 않다. |
| Near-field radial beamforming | [Radial Acoustic Beamforming via Near-Field Array Processing in the Spherical Harmonics Domain](https://doi.org/10.1109/SSP64130.2025.11073362) | IEEE SSP 2025 | publisher 확인; 코드/가중치 미확인 | 거리와 방향에 따른 near-field filter 자체는 확립된 신호처리이다. |
| Predicted SDR microphone selection | [Maximizing Predicted Signal-to-Distortion Ratio: A New Microphone Selection Criterion for Beamforming in Acoustic Sensor Networks](https://doi.org/10.1109/TASLPRO.2025.3574841) | IEEE TASLPRO 2025 | publisher 확인; 코드/가중치 미확인 | Subset 및 reference-channel joint selection은 기존 접근이다. |
| DiCoW | [DiCoW: Diarization-conditioned Whisper for target speaker automatic speech recognition](https://doi.org/10.1016/j.csl.2025.101841) | Computer Speech & Language 95, 2026 | [공식 코드](https://github.com/BUTSpeechFIT/DiCoW), [checkpoint](https://huggingface.co/BUT-FIT/DiCoW_v3_3_large) | Diarization-conditioned Whisper target ASR. 사용 checkpoint v3.3과 원 논문의 수치를 동일시하지 않는다. |

## 기능 비교

Y = 명시적으로 다룸. P = 부분/인접 기능 또는 제공된 speaker prior에 의존. N = 확인한 방법의 기능으로 보고되지 않음. ? = 확인 불충분. N은 가능한 모든 구현에 대한 부재 증명이 아니다.

Q1 화자 활동 추적; Q2 기존에 없던 누락 후보 생성; Q3 microphone 공간 정보; Q4 near-field/거리 모델; Q5 LLM/ALM; Q6 동적 재처리 호출; Q7 spatial filter와 AI inference action 공동 선택; Q8 비용 최적화; Q9 손상 검증·기각; Q10 화자별 누락 최적화. Q7의 P는 joint representation/training 또는 인접 선택이며 본 연구가 요구하는 budgeted joint action controller와 동일하다는 뜻은 아니다.

| Method | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 |
|---|---|---|---|---|---|---|---|---|---|---|
| DABse | P | N | Y | ? | N | Y | P | P | N | N |
| PickNet | N | N | Y | ? | N | Y | N | Y | N | N |
| Cost-aware mic selection | N | N | Y | ? | N | Y | P | Y | N | N |
| TS-SEP | Y | P | Y | ? | N | N | P | P | N | N |
| GPU GSS | P | N | Y | ? | N | N | N | Y | N | N |
| CHiME-8 STCON | Y | P | Y | ? | N | Y | P | P | N | N |
| CHiME-8 NTT | Y | P | Y | ? | N | Y | P | P | N | N |
| MC-LExt | P | N | Y | ? | N | N | N | N | N | N |
| PATSE | Y | P | Y | ? | N | N | N | N | P | P |
| Directional-SpeechLLaMA | P | N | Y | ? | Y | N | P | N | N | N |
| PhaseCoder | P | P | Y | Y | Y | N | P | N | N | N |
| Dixtral | Y | N | N | ? | Y | N | P | N | N | N |
| DiarizationLM | Y | N | N | N | Y | N | N | N | P | N |
| RAISE | N | P | N | N | Y | Y | N | Y | P | N |
| CoFi-Agent | N | P | N | N | Y | Y | N | Y | P | N |
| ReListen | N | P | N | N | Y | Y | N | Y | P | N |
| RECOVER | N | P | N | N | Y | Y | N | P | Y | N |
| READ | N | N | N | N | P | Y | N | P | Y | N |
| SIMA | N | N | N | N | Y | Y | N | Y | N | N |
| Beyond DER | Y | Y | N | N | N | N | N | N | P | Y |
| Multi-step TSE | P | N | N | N | N | Y | N | P | P | N |
| Enhancement distortions | N | N | P | N | N | N | N | N | P | N |
| Neural robust MVDR | N | N | Y | ? | N | Y | P | N | N | N |
| Listen first | N | N | Y | ? | N | Y | P | P | P | N |
| DiariZen compact | Y | P | N | N | N | N | N | Y | N | P |
| DiariZen efficient | Y | P | N | N | N | N | N | Y | N | P |
| Unknown-event audio diarization | P | P | N | ? | P | N | N | N | N | N |
| Near-field radial beamforming | N | N | Y | Y | N | N | N | N | N | N |
| Predicted SDR microphone selection | N | N | Y | ? | N | Y | P | P | N | N |
| DiCoW | Y | N | N | N | N | N | P | N | N | N |

## 신규성 판정

**Already established:** rare/short speaker omission 및 DER의 duration bias; joint diarization/separation; DOA-conditioned target streams; dynamic microphone selection; neural beamforming; LLM tool routing/re-listening; acoustic hypothesis verification; confidence/cost-based selective ASR.

**Potentially differentiable:** 기존 inventory에 없는 후보를 생성한 뒤, 동일한 관측으로 회복과 손상의 반사실적 이득을 예측하고 공간·추론 행동을 제한된 예산에서 공동 선택하며, 새 화자 오탐과 기존 화자 손상을 함께 제한하는 문제. 이는 연구 질문 후보이며, 현재 구현한 Ridge action-value model을 새로운 알고리즘으로 인정한다는 뜻이 아니다. PATSE·TS-SEP·CHiME 시스템에 더해 READ·ReListen·RAISE·CoFi-Agent와 역할별 대조가 필요하다.

**Not yet verified:** 이러한 공동 정책의 우월성, near-field 실제 배열에서의 16채널 새 발화 발견, LLM 고유 이득, room/geometry-independent 일반화, 실제 고정 예산 지연·메모리 우위. 기능표에서 Y가 적다는 이유로 novelty를 확정하지 않는다.

현 단계에서 Direction A/B/C/D 중 하나를 논문 기여로 확정하지 않는다. 먼저 강한 baseline에 남은 실패와 deployable recovery의 차이를 설명해야 한다.
