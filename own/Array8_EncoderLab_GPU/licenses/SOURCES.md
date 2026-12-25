# 출처 및 변경 내역

## 구현 경계

공개 가중치와 공개 모듈을 재사용한 비교용 구현이다. 아래 표의 마지막 열은 원저자들이 검증한 모델의 일부로 인용하면 안 된다.

| 경로 | 공식 구성 | 이 실습에서 추가하거나 변경한 부분 |
|---|---|---|
| Spatial Model (PhaseCoder) | PhaseCoder 위치 임베딩, STFT 패치, Transformer 5층, CLS, dense 2층 | 직전 10 ms 연결, 7·8채널 배열, 빔별 Silero VAD, 온라인 군집화 |
| Acoustic Model (Nemotron) | Nemotron 3 Diarization 31층 및 활동 헤드 | 화자 캐시 없이 최근 최대 1.44초 재계산, 15층 토큰 평균, 새 청크 활동 기반 군집화 |
| Context Model (Nemotron) | 같은 체크포인트의 별도 인스턴스, Nemotron3DiarizationSpeakerCache, FIFO, 활동 헤드 | 공식 streaming_config 유지 (AOSC 264, FIFO 264, 이동 단위 222). 240 ms 청크와 우측 문맥 0, 8개 출력에 직접 ID 부여 |
| Shared ASR | NVIDIA Nemotron Speech Streaming, FastConformer 및 RNN-T | 과거 기준 STFT, 인과 마스크하에서 3스텝을 모아서 호출, 단일 스트림 greedy 루프, 첫 단어 조각에 ID 배정 |
| 측정 | Multi-Talker-SD RTTM | 10 ms 격자 DER, ID 분포, 지연 진단 |

### 공간 모델 소스 대응표

| 원본 경로 및 기호 | 현재 경로 및 기호 |
|---|---|
| phasecoder_model.py · PhasecoderModel | [spatial.py](../encoder/backbones/spatial.py) · SpatialBackbone |
| model_transformer.py · TransformerSelfAttentionBlock | [attention.py](../encoder/backbones/attention.py) · TransformerSelfAttentionBlock |
| model_hparams.py · HParams | [config.py](../encoder/backbones/config.py) · SpatialConfig |
| utils.py · get_mag_phase_features | [spatial_encoder.py](../encoder/spatial_encoder.py) · patch_features |

## PhaseCoder

- GPU 실행 경로는 encoder/spatial_encoder.py입니다. 이전 JAX 구현은 encoder/spatial_jax.py에 비교용으로 남겼습니다. 마이크 좌표 계산 함수는 두 구현이 공유하는 encoder/mic_geometry.py로 이동했습니다. STFT, 4헤드 자기 어텐션, 5개 블록, 위치 인코딩 및 세 출력 헤드를 PyTorch로 이식했고 기존 NPZ를 그대로 사용합니다. PyTorch 버전은 이 프로젝트의 이식본입니다.

- [Google DeepMind PhaseCoder](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa) · [논문](https://arxiv.org/abs/2601.21124)
- Copyright 2026 Google LLC. Software Apache License 2.0. Other materials CC BY 4.0. 원본 안내문은 [공식 README](spatial-upstream.md)에 있다.
- encoder/backbones/의 코드는 공식 phasecoder_jax에서 가져왔다. 모듈·클래스 이름과 내부 import, 설명을 변경했다. spatial_jax.py는 원본 전처리와 PhasecoderModel 및 TransformerSelfAttentionBlock 호출 순서에 텐서 관찰을 추가했다. 모델 가중치는 Google DeepMind checkpoints/v1에 배포된 OCDBT의 95개 배열이다. 원본 Orbax 로더에서 구조 메타데이터 문제가 발생하여 TensorStore로 읽고 형식만 NPZ로 바꿨다. 모델 파라미터의 dtype과 배열 이름을 유지했다. 실습에서는 변환된 파일을 models/spatial/weights.npz에서 직접 읽는다.
- 원본 코드를 직접 읽을 때 중요한 지점은 utils.py의 get_mag_phase_features, phasecoder_model.py의 PhasecoderModel.__call__, model_transformer.py의 TransformerSelfAttentionBlock이다.

## Nemotron 3 Diarization

- [NVIDIA 모델과 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba) · 모델 카드의 OpenMDW-1.1 조건 참고. Nemotron 가중치는 ZIP에 포함하지 않았다.
- [Transformers 5.27.1 코드](https://github.com/huggingface/transformers/tree/v5.27.1/src/transformers/models/nemotron3_diarization) · [음향 전처리](https://github.com/huggingface/transformers/tree/v5.27.1/src/transformers/models/nemotron_asr_streaming). Copyright 2026 The HuggingFace Inc. team. Apache License 2.0.

- [공식 지원 Transformers 배포 소스](https://github.com/huggingface/transformers/tree/v5.27.1/src/transformers/models/nemotron3_diarization). encoder/acoustic_encoder.py에서 AutoModelForAudioFrameClassification으로 로드한 Nemotron3DiarizationForAudioFrameClassification.forward를 직접 실행한다. num_lookahead_frames=0, num_lookback_frames=0을 명시한다. 별도 전처리는 preprocess/features.py다.
- encoder/context_encoder.py에서 같은 모델을 새로 로드하고 Nemotron3DiarizationSpeakerCache를 유지한다. get_embeds, update, _compress는 설치한 Transformers 원본 코드가 실행한다. 캐시의 크기는 이 프로젝트 설정이다.
- [모델 카드의 Training Datasets](https://huggingface.co/nvidia/Nemotron-3-Diarization#training-datasets)에 AMI train 및 development가 포함되어 있다. 본 프로젝트의 분할과 사전학습 데이터 노출을 구분해야 한다.

## Nemotron Speech Streaming

- [NVIDIA 모델과 설정](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b/tree/ebe59e5a817142986528bbbee5dba8db7b38ed50) 및 모델 카드의 이용 조건을 따른다. NVIDIA 체크포인트 두 개 모두 사용자가 설치할 때 고정 리비전에서 다운로드한다.
- [Transformers 원본](https://github.com/huggingface/transformers/tree/v5.27.1/src/transformers/models/nemotron_asr_streaming). decoder/asr.py는 NemotronAsrStreamingForRNNT의 get_audio_features, decoder, joint와 NemotronAsrStreamingRNNTDecoderCache를 직접 호출한다. 입력은 80 ms 단위 우측 문맥 0 모드다. 공식 generate 전체를 호출하지 않고 단어 조각과 발생 스텝을 노출했다.
- 위 구현은 NVIDIA가 공개한 체크포인트를 Transformers에서 실행한다. 원본 NeMo 런타임이나 PhaseCoder의 전체 LLM 파이프라인을 재현한 결과로 해석하면 안 된다.
- Apache License 2.0 사본은 [라이선스 파일](LICENSE-Apache-2.0.txt)에 포함했다.

## Idiap WOLF

- Hayley Hung and Gokul Chittaranjan, [The Idiap Wolf Corpus: Exploring Group Behaviour in a Competitive Role-Playing Game](https://publications.idiap.ch/attachments/papers/2010/Hung_ACMMM2010_2010.pdf), ACM Multimedia, 2010. [Idiap 데이터 설명](https://www.idiap.ch/en/dataset/wolf), [Zenodo 배포처](https://zenodo.org/records/4633635).
- 원본은 접근이 제한된 자료입니다. 기존 로컬 사본의 동기화된 중앙 어레이 8개 채널만 사용합니다. 원본과 변환한 WAV의 이용 및 공유는 제공처의 조건을 따릅니다.
- `wolf_4`에서 48 kHz 채널 쌍의 GCC-PHAT 피크 지연을 살펴보면 인접 채널은 약 10샘플, 맞은편 채널은 약 27–28샘플에 이릅니다. 음속 343 m/s에서 28샘플은 약 20 cm에 해당합니다. 이에 따라 모델에 주는 좌표는 반지름 10 cm의 정팔각형으로 근사합니다. 절대 방위와 실측 좌표는 확인되지 않았습니다.
- `wolf_4` 좌석 좌표는 사용자 제공 배치도에서 읽은 근삿값입니다. 방향 보정을 위해 별도 세션 `wolf_3`의 개인 마이크에서 채널별 중앙값보다 15 dB 넘게 크고 다른 모든 채널의 상대 레벨보다 5 dB 넘게 큰 100 ms 구간을 골랐습니다. 이 구간의 중앙 어레이 28쌍에서 250–5000 Hz GCC-PHAT 합이 최대인 방위각을 1도 간격으로 추정했습니다. 채널 1을 0도로 잡으면 A–J 순서로 348, 326, 314, 294, 278, 262, 249, 231, 217, 201도였습니다. 도면 방위각과의 차이에 대한 원형 평균이 약 −179도여서 회전량을 180도로 근사했습니다. 양 끝 좌석은 회전 후에도 추정 방향과 최대 약 50도 차이가 나므로 도면은 대략적인 방향 정보로만 사용합니다. 추론에서는 개인 마이크를 읽지 않습니다.

## Multi-Talker-SD

- AISG Speech Lab, [데이터 카드](https://huggingface.co/datasets/yihao005/Multi-Talker-SD), [저장소](https://github.com/wyhzhen6/MULTI-TALKER-SD). 데이터 카드의 Apache-2.0 표기를 따르며 사본은 LICENSE-Apache-2.0.txt에 있습니다. 영어 원 발화는 LibriSpeech입니다. V. Panayotov et al., LibriSpeech: an ASR corpus based on public domain audio books, ICASSP 2015.
- HF 버전 be2d372003fd880ac80a34aca41ce848ec6d2eed의 test/GT/*.rttm 및 test/multichannel-wavs/json/*_info.json 가운데 01_00015_dis, 01_00007_pre의 원본을 수록했습니다. 원본 음향 시뮬레이션 설명과 평가를 위한 파일입니다. 추론에서 화자 수, 이름, 좌석 및 정답 시각을 읽지 않습니다.
- 오디오는 test/multichannel-wavs/noisy/*_array_2.wav를 첫 실행 시 해시 검증하고 사용합니다. 각 세션에서 원형 한 대 다음이 선형 어레이입니다. [시뮬레이터](https://github.com/wyhzhen6/MULTI-TALKER-SD/blob/main/src/acoustic/multichannel_rir_room.py)와 [기본 설정](https://github.com/wyhzhen6/MULTI-TALKER-SD/blob/main/config/noise/config.yaml)에서 선형 어레이 간격과 방향을 가져왔습니다. 개별 세션 JSON은 선형 어레이 중심과 마이크 수만 명시하므로 간격은 공개 설정에 따른 가정입니다.
- 01_00015_dis의 일부 구간을 디코더 설정 확인에 사용했습니다. 이 구간의 결과는 개발 중 진단입니다.

## Silero VAD

- Silero Team, [Silero VAD](https://github.com/snakers4/silero-vad), [silero-vad 6.2.0](https://pypi.org/project/silero-vad/6.2.0/), MIT. 배포 wheel의 silero_vad/data/silero_vad.jit과 LICENSE-Silero.txt를 동봉합니다. 별도 파이썬 패키지 설치 없이 PyTorch에서 호출합니다.

## 추가 평가 녹음

각 코퍼스는 이 컴퓨터에 있던 로컬 사본을 사용했다. 원본과 파생 오디오, 전사는 각 제공처의 이용·재배포 조건을 확인한 후 취급한다.

- [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/meetingrooms.shtml)의 ES2004a Array1과 manual 1.6.2 words XML을 썼다. 반지름 10 cm로 구성했다.
- [Microsoft NOTSOFAR-1](https://github.com/microsoft/NOTSOFAR1-Challenge)의 240825.1 평가 세트에서 MTG_32110의 mc_rockfall_0만 썼다. 마이크 0이 중심인 6각형으로 근사했다. 반지름은 4.25 cm를 가정했으며 실측치가 아니다. 회의 주석은 해당 녹음의 gt_transcription.json을 썼다.
- [LibriCSS](https://github.com/chenzhuo1011/libri_css) OV20 session 0의 record/raw_recording.wav와 transcription/meeting_info.txt를 썼다. [어레이 구성](https://pmc.ncbi.nlm.nih.gov/articles/PMC8240467/)에 따라 반지름 4.25 cm의 6각형과 중앙 마이크를 썼다.
- [LOCATA](https://www.locata.lms.tf.fau.de/datasets/) 개발 세트 task6/recording1/dicit, Documentation_LOCATA_final_release_V1.pdf의 표 1과 VAD_dicit_talker*.txt를 사용했다. 1부터 세어 채널 3–6, 9–12를 선택했다.
- Multi-Talker-SD의 [공개 시뮬레이터](https://github.com/wyhzhen6/MULTI-TALKER-SD/blob/21a8bc2be093972e4035bf913d33b614004f8a7b/src/acoustic/multichannel_rir_room.py#L408-L475)와 [마이크 간격 설정](https://github.com/wyhzhen6/MULTI-TALKER-SD/blob/21a8bc2be093972e4035bf913d33b614004f8a7b/config/noise/config.yaml#L101-L102)을 확인했다. 공개 코드의 커밋과 배포 WAV를 만든 정확한 코드가 같은지는 확인되지 않았다.
