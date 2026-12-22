# 출처 및 변경 내역

## 논문에서 구분할 구현 범위

| 이 프로젝트의 모듈 | 사용한 기존 구성 | 이 프로젝트에서 바꾼 부분 |
|---|---|---|
| [공간 표현](../encoder/spatial_encoder.py) | PhaseCoder의 입력 특징, 위치 인코딩, Transformer 5개, 분류 헤드와 사전학습 파라미터 | 과거 10 ms와 현재 240 ms 연결, NPZ 로딩, 중간 출력 기록 |
| [음향 표현](../encoder/acoustic_encoder.py) | Nemotron 3 Diarization의 Mel 필터, 8프레임 묶음, Transformer 31개, 화자 분류 헤드 | 기준 채널 선택, 미래 청크를 읽지 않는 창 정렬, 레이어별 관찰 |
| [문맥 상태](../encoder/context_encoder.py) | 같은 모델의 AOSC와 FIFO, 화자 점수 계산과 캐시 갱신 | 캐시 읽기와 쓰기를 분리해 청크별로 기록 |

이 버전은 두 사전학습 모델을 관찰하기 위한 연구 기준선이다. 단일 모델로 융합하거나 화자별 파형을 복원하지 않는다. 기존 모듈을 별도 파일로 분리한 일이나 이름 변경은 새로운 모델 기여로 계산하지 않는다.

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
- [pyannote/AMI-diarization-setup](https://github.com/pyannote/AMI-diarization-setup/tree/67c2d539286e89f68952d5dcf83912bd9f01dfae), only_words/rttms/train/ES2002a.rttm. 동봉한 주석은 위 구간과 교차하는 원래 행 8개를 선택한 것이다. 원본 회의 시간과 화자 ID를 유지했다. 저장소는 Apache-2.0, AMI 원본 자료는 CC BY 4.0이다.

## PhaseCoder

- [Google DeepMind PhaseCoder](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa) · [논문](https://arxiv.org/abs/2601.21124)
- Copyright 2026 Google LLC. Software Apache License 2.0. Other materials CC BY 4.0. 원본 안내문은 [공식 README](spatial-upstream.md)에 있다.
- encoder/backbones/의 코드는 공식 phasecoder_jax에서 가져왔다. 모듈·클래스 이름과 내부 import, 설명을 변경했다. spatial_encoder.py는 원본 전처리와 PhasecoderModel 및 TransformerSelfAttentionBlock 호출 순서에 텐서 관찰을 추가했다. 모델 가중치는 Google DeepMind checkpoints/v1에 배포된 OCDBT의 95개 배열이다. 원본 Orbax 로더에서 구조 메타데이터 문제가 발생하여 TensorStore로 읽고 형식만 NPZ로 바꿨다. 모델 파라미터의 dtype과 배열 이름을 유지했다. 실습에서는 변환된 파일을 models/spatial/weights.npz에서 직접 읽는다.
- 원본 코드를 직접 읽을 때 중요한 지점은 utils.py의 get_mag_phase_features, phasecoder_model.py의 PhasecoderModel.__call__, model_transformer.py의 TransformerSelfAttentionBlock이다.

## Nemotron 3 Diarization

- [NVIDIA 모델과 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba) · 모델 카드의 OpenMDW-1.1 조건 참고. Nemotron 가중치는 ZIP에 포함하지 않았다.
- [Transformers 5.27.1 코드](https://github.com/huggingface/transformers/tree/v5.27.1/src/transformers/models/nemotron3_diarization) · [음향 전처리](https://github.com/huggingface/transformers/tree/v5.27.1/src/transformers/models/nemotron_asr_streaming). Copyright 2026 The HuggingFace Inc. team. Apache License 2.0.
- acoustic_encoder.py는 원본 NemotronAsrStreamingFeatureExtractor와 FeatureStacking의 일부를 관찰용으로 나누고 시간축을 과거 기준으로 바꾸었다. 나머지 연산은 Transformers에서 직접 로드한 레이어를 호출한다. context_encoder.py는 Nemotron3DiarizationForAudioFrameClassification.forward의 단일 청크 경로를 분리하고 실제 Nemotron3DiarizationSpeakerCache.get_embeds 및 update를 호출한다. 속성 이름과 내부 메서드는 설치 버전에 의존한다.
- Apache License 2.0 사본은 [라이선스 파일](LICENSE-Apache-2.0.txt)에 포함했다. 이 실습 자료는 각 원 저자의 공식 배포판이 아니다.
