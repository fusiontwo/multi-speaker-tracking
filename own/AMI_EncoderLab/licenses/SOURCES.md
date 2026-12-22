# 출처 및 변경 내역

## 논문에서 구분할 구현 범위

| 이 프로젝트의 모듈 | 사용한 기존 구성 | 이 프로젝트에서 바꾼 부분 |
|---|---|---|
| [공간 표현](../encoder/spatial_encoder.py) | PhaseCoder의 입력 특징, 위치 인코딩, Transformer 5개, 분류 헤드와 사전학습 파라미터 | 과거 10 ms와 현재 240 ms 연결, NPZ 로딩, 중간 출력 기록 |
| [음향 표현](../encoder/acoustic_encoder.py) | Nemotron 3 Diarization의 Mel 필터, 8프레임 묶음, Transformer 31개, 화자 분류 헤드 | 기준 채널의 현재 토큰 3개만 처리하고 최종 정규화 후 평균. 화자 캐시 비활성화 |
| [시간 문맥](../encoder/context_encoder.py) | Silero VAD 6.2.1의 16 kHz STFT, CNN, LSTM 가중치 | 240 ms 경계에서 미완성 프레임 이월, LSTM 은닉 상태 추출 |

이 버전은 세 사전학습 모델을 관찰하기 위한 연구 기준선이다. 단일 모델로 융합하거나 화자별 파형을 복원하지 않는다. 기존 모듈을 별도 파일로 분리한 일이나 이름 변경은 새로운 모델 기여로 계산하지 않는다.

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
- acoustic_encoder.py는 원본 NemotronAsrStreamingFeatureExtractor와 FeatureStacking의 일부를 관찰용으로 나누고 시간축을 과거 기준으로 바꾸었다. 나머지 연산은 Transformers에서 직접 로드한 레이어를 호출한다. 화자별 캐시와 FIFO를 사용하지 않으므로 청크 간 슬롯의 일관성이나 원본 스트리밍 모델의 성능을 가정하지 않는다. 속성 이름과 내부 메서드는 설치 버전에 의존한다.
- Apache License 2.0 사본은 [라이선스 파일](LICENSE-Apache-2.0.txt)에 포함했다. 이 실습 자료는 각 원 저자의 공식 배포판이 아니다.

## Silero VAD

- [공식 프로젝트](https://github.com/snakers4/silero-vad) · [배포 파일 6.2.1](https://pypi.org/project/silero-vad/6.2.1/) · [MIT 라이선스](LICENSE-context.txt). Copyright (c) 2020-present Silero Team.
- 출처는 silero_vad-6.2.1-py3-none-any.whl의 silero_vad/data/silero_vad.jit이다. 이 파일의 SHA-256은 `e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720`이다.
- 16 kHz 경로의 STFT 기저, 합성곱 4층, LSTMCell 파라미터만 추출해 이름을 바꾸고 models/context/weights.safetensors로 저장했다. 추가 학습은 없었다. 공식 JIT와 tinygrad_model.py의 연산 순서를 참고해 PyTorch로 구현했다. 발화 확률 분류 헤드는 사용하지 않는다.
- 각 완전한 512샘플 프레임에서 상태를 갱신한다. 마지막 은닉 상태를 시간 문맥 벡터로 사용하는 것은 이 프로젝트의 설계 선택이다. 발화 활동에 관한 표현이며 화자 ID, 전사문 또는 발화 의미를 직접 추정하지 않는다.
