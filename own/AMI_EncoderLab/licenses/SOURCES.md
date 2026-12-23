# 출처 및 변경 내역

## 구현 경계

공개 가중치와 공개 모듈을 재사용한 비교용 구현이다. 아래 표의 마지막 열은 원저자들이 검증한 모델의 일부로 인용하면 안 된다.

| 경로 | 공식 구성 | 이 실습에서 추가하거나 변경한 부분 |
|---|---|---|
| Spatial | PhaseCoder 위치 임베딩, STFT 패치, Transformer 5층, CLS, dense 2층 | 10 ms 과거 신호 연결, 채널 좌표 가정, 에너지 게이트와 코사인 군집화 |
| Acoustic | Nemotron 3 Diarization 31층 및 활동 헤드 | 청크마다 캐시 초기화, 현재 3토큰 평균, 화자 활동 기반 군집화 |
| Context | 같은 체크포인트의 별도 인스턴스, Nemotron3DiarizationSpeakerCache, FIFO, 활동 헤드 | AOSC 64, FIFO 24, 이동 단위 12, 240 ms 청크에 우측 문맥 0 |
| Shared ASR | NVIDIA Nemotron Speech Streaming, FastConformer 및 RNN-T | 과거 기준 STFT, 인과 마스크하에서 3스텝을 모아서 호출, 단일 스트림 greedy 루프, 첫 단어 조각에 ID 배정 |
| 측정 | AMI 단어와 RTTM | 10 ms 격자 DER, Levenshtein 기반 cpWER와 기본 정규화, 실시간 마감 보고 |

### 공간 모델 소스 대응표

| 원본 경로 및 기호 | 현재 경로 및 기호 |
|---|---|
| phasecoder_model.py · PhasecoderModel | [spatial.py](../encoder/backbones/spatial.py) · SpatialBackbone |
| model_transformer.py · TransformerSelfAttentionBlock | [attention.py](../encoder/backbones/attention.py) · TransformerSelfAttentionBlock |
| model_hparams.py · HParams | [config.py](../encoder/backbones/config.py) · SpatialConfig |
| utils.py · get_mag_phase_features | [spatial_encoder.py](../encoder/spatial_encoder.py) · patch_features |

## AMI Meeting Corpus

- [AMI Consortium, AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) · [녹음실과 어레이](https://groups.inf.ed.ac.uk/ami/corpus/meetingrooms.shtml) · [배포 조건](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- J. Carletta et al., The AMI Meeting Corpus: A Pre-announcement, MLMI, 2005.
- [원본 디렉터리](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/audio/). ES2002a.Array1-01.wav부터 ES2002a.Array1-08.wav까지의 샘플 [1036800, 1420800)을 채널 순서대로 한 파일에 저장했다. 다른 캠코더나 헤드셋 신호는 포함하지 않았다.
- [pyannote/AMI-diarization-setup](https://github.com/pyannote/AMI-diarization-setup/tree/67c2d539286e89f68952d5dcf83912bd9f01dfae), only_words/rttms/train/ES2002a.rttm. 동봉한 주석은 전체 회의 기준이다. 원본 회의 시간과 화자 ID를 유지했다. 저장소는 Apache-2.0, AMI 원본 자료는 CC BY 4.0이다.

## PhaseCoder

- [Google DeepMind PhaseCoder](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa) · [논문](https://arxiv.org/abs/2601.21124)
- Copyright 2026 Google LLC. Software Apache License 2.0. Other materials CC BY 4.0. 원본 안내문은 [공식 README](spatial-upstream.md)에 있다.
- encoder/backbones/의 코드는 공식 phasecoder_jax에서 가져왔다. 모듈·클래스 이름과 내부 import, 설명을 변경했다. spatial_encoder.py는 원본 전처리와 PhasecoderModel 및 TransformerSelfAttentionBlock 호출 순서에 텐서 관찰을 추가했다. 모델 가중치는 Google DeepMind checkpoints/v1에 배포된 OCDBT의 95개 배열이다. 원본 Orbax 로더에서 구조 메타데이터 문제가 발생하여 TensorStore로 읽고 형식만 NPZ로 바꿨다. 모델 파라미터의 dtype과 배열 이름을 유지했다. 실습에서는 변환된 파일을 models/spatial/weights.npz에서 직접 읽는다.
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

## AMI 분할과 가공 내역

- [AMI Full-corpus-ASR](https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml), [AMI manual annotations 1.6.2](https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip), [AMI-diarization-setup](https://github.com/pyannote/AMI-diarization-setup/tree/67c2d539286e89f68952d5dcf83912bd9f01dfae). AMI Consortium, CC BY 4.0. F. Landini et al., Bayesian HMM clustering of x-vector sequences (VBx) in speaker diarization, 2021.
- ES2011a.Array1-01.wav부터 -08.wav까지 샘플 [1152000,1536000)을 채널 순서대로 결합했다. [원본](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2011a/audio/). ES2002a도 같은 배열 순서다.
- data/splits는 lists/*.meetings.txt의 순서를 유지해 uems의 종료 시간과 corpusResources/meetings.xml의 global_name을 결합했다. data/references.zip 안의 split별 TSV는 words/*.words.xml에서 구두점을 제외한 시간 있는 단어와 global_name을 시간 순으로 정렬한 결과다. RTTM은 only_words/rttms 원본이다.
