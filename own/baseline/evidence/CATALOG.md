# 공식 구현과 가중치

Git 링크는 실제 실행에 사용한 커밋입니다. 논문이 학습 당시의 커밋을 기재하지 않은 경우 실행 커밋과 학습 커밋의 동일성은 미확인입니다. 전체 40자리 커밋은 [소스 목록](../locks/sources.json)에 있습니다.

| 모델 | 논문 또는 배포 근거 | 실행 코드 | 체크포인트 |
|---|---|---|---|
| pyannote Community-1 | [공식 성능표](https://huggingface.co/pyannote/speaker-diarization-community-1#benchmark) | [a1ed3bb0440d](https://github.com/pyannote/pyannote-audio/tree/a1ed3bb0440d33d18622e1cb6b138431cfaf4f7a) | [pyannote/speaker-diarization-community-1 @ 3533c8cf8e36](https://huggingface.co/pyannote/speaker-diarization-community-1/tree/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee) |
| DiariZen | [2506.18623v3](https://arxiv.org/abs/2506.18623v3) | [844f5555b0a9](https://github.com/BUTSpeechFIT/DiariZen/tree/844f5555b0a98acd0931511fc641a8c5b8ba92c7) | [BUT-FIT/diarizen-wavlm-large-s80-md @ 6285693ddd5b](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md/tree/6285693ddd5b38e8229acb93f864f3d04a82bee1) · [BUT-FIT/diarizen-wavlm-large-s80-md-v2 @ 027b3e221b9d](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2/tree/027b3e221b9d81dce2be794084f1dbd3ba2da403) |
| DiCoW v3.3 Turbo | [2601.19194v1](https://arxiv.org/abs/2601.19194v1) | [801e2130d001](https://github.com/BUTSpeechFIT/DiCoW/tree/801e2130d00142a7da5845754f87b97550053a75) | [BUT-FIT/DiCoW_v3_3 @ c34b64d9a9c5](https://huggingface.co/BUT-FIT/DiCoW_v3_3/tree/c34b64d9a9c5148c65fd355bb188d60343a6b44f) |
| NVIDIA Nemotron 3 Diarization | [2611.12246v1](https://arxiv.org/abs/2611.12246v1) | [9b3fd8024303](https://github.com/NVIDIA-NeMo/Speech/tree/9b3fd8024303b2605990f4d07b86a43c204e32bb) | [nvidia/Nemotron-3-Diarization @ 52a432672732](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba) |
| LS-EEND | [2410.06670v2](https://arxiv.org/abs/2410.06670v2) | [adcdde1327bc](https://github.com/Audio-WestlakeU/FS-EEND/tree/adcdde1327bc731cc4e718aa009b8d78317388e5) | [저자 배포 파일 및 검증값](../locks/direct.json) |
| MOSS-Transcribe-Diarize 0.9B | [2601.01554v7](https://arxiv.org/abs/2601.01554v7) | [79c675f0670c](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/tree/79c675f0670cc2f824bcbcdd98263704f40f1f7e) | [OpenMOSS-Team/MOSS-Transcribe-Diarize @ 10304d926740](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) |
| SPATEX | [2611.03119v1](https://arxiv.org/abs/2611.03119v1) | [9d0cd2d5eaff](https://github.com/Wenanzhi/SPATEX/tree/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05) | [저장소에 포함된 가중치](https://github.com/Wenanzhi/SPATEX/tree/9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05/checkpoints) |
| Dixtral (QA) | [2606.18134v1](https://arxiv.org/abs/2606.18134v1) | [5f5a57f1b99c](https://github.com/BUTSpeechFIT/Dixtral/tree/5f5a57f1b99cea3d5cb3bedd80f0efd470b0e453) | [BUT-FIT/Dixtral_QA @ 83d1ee564909](https://huggingface.co/BUT-FIT/Dixtral_QA/tree/83d1ee5649097e4b6c0bd711080aa0cabadd96db) |
| PhaseCoder v1 | [2601.21124v2](https://arxiv.org/abs/2601.21124v2) | [7db2e47c4653](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa) | [저장소에 포함된 가중치](https://github.com/google-deepmind/phasecoder/tree/7db2e47c4653041d5a526236f6f61e44debf3efa/checkpoints) |
| ArrayDPS | [2505.05657v3](https://arxiv.org/abs/2505.05657v3) | [750ac2b7c754](https://github.com/ArrayDPS/ArrayDPS/tree/750ac2b7c75458f4ca5bad203dafda528f575e55) | [저자 배포 파일 및 검증값](../locks/direct.json) |

Community-1 배포 카드는 구성 요소별 논문을 인용합니다. 2025년 9월 배포 성능표가 직접 비교 출처입니다. DiariZen은 WavLM-Large 80%, 16초 모델을 사용했고 화자 임베딩에는 검증한 WeSpeaker ResNet34-LM을 사용했습니다.

저자 저장소와 arXiv의 9개 논문 버전을 시각 기준으로 대조했습니다. [논문 제출 시각과 당시 공개 커밋](paper-versions.json) · [실제 추론 관련 소스의 Git blob 비교](inputs/paper-release-numerical-sources.json)

Hugging Face의 모델·보조 모델 배포본 8개에서 논문 제출 시점 또는 Community-1 성능표 발표 월의 리비전과 실행 리비전을 비교했습니다. 체크포인트, PLDA, 대용량 토크나이저 파일 18개의 SHA-256이 모두 일치했습니다. MOSS 모델 코드의 차이는 FlashAttention 지원을 나타내는 클래스 속성 한 줄입니다. 원음 실행에서는 공식 예제의 SDPA 설정을 지정했습니다. [리비전·파일 해시·코드 차이](inputs/hub-publication-weights.json)

## 체크포인트 SHA-256

다중 파일 모델은 각 바이너리를 따로 검증했습니다. PhaseCoder는 OCDBT 디렉터리이므로 모든 조각의 해시는 [파일별 검증표](releases.json)에 보존했습니다. Google Drive와 Box 파일은 저자 URL에서 독립적으로 두 번 전송받아 SHA-256을 대조했습니다. 해당 배포처의 별도 SHA-256 공표값은 확인되지 않았습니다.

| 모델 | 파일 | SHA-256 |
|---|---|---|
| community | embedding/pytorch_model.bin | `6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929` |
| community | plda/plda.npz | `9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255` |
| community | plda/xvec_transform.npz | `325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f` |
| community | segmentation/pytorch_model.bin | `7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e` |
| diarizen | plda/plda.npz | `9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255` |
| diarizen | plda/xvec_transform.npz | `325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f` |
| diarizen | pytorch_model.bin | `0252b5d926600ad434778a85314f3164601914d36d355cbad3e7e30be968a675` |
| diarizen-v2 | plda/plda.npz | `9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255` |
| diarizen-v2 | plda/xvec_transform.npz | `325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f` |
| diarizen-v2 | pytorch_model.bin | `689a10f0cbde6345b4bf9b1670cf3196488634b34e5b07bea0fe40d508e1196b` |
| embedding | pytorch_model.bin | `366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56` |
| dicow | model.safetensors | `73dee45746bb4a6e5e99d8553f582a70b21b6f1499dea68433d6a7178eb4183b` |
| nemotron | Nemotron-3-Diarization.nemo | `867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d` |
| moss | model-00000-of-00001.safetensors | `9a0ceb4ab7330357db3ff583dba8d83625d5b733b00e1d55d6970e11b07026c4` |
| dixtral | model-00001-of-00002.safetensors | `ed7c357a583f613b70454ba6b7e62e3fa07fb0313158f04eb98f5626d15963ca` |
| dixtral | model-00002-of-00002.safetensors | `341e1387ef0549316eefb63b42ffd421c9d0ee828d0c540041399b6b0b86ff50` |
| arraydps | model_ckpt.pt | `34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24` |
| lseend | ch.ckpt | `eab0b7183075044e665dcdbd88d82c3e49094cd87c5ac862715fe6ca880e6afd` |
| lseend | ami.ckpt | `5b1df8f050faabda0432a650567c0e4db9826e54ba7d709677bfe3e62db5a73e` |
| lseend | dih2.ckpt | `2d6de53d69d99a3ee3737425bff4aa7490b7981f527994ca552fb6b2adf25b0f` |
| lseend | dih3.ckpt | `da62f7e16f422f1c6518bd781e2e54c318b16881fc168f60a20db7870372818c` |
| lseend | simu_1-8spk.ckpt | `9cbaceeae89c0fcca6bf7e38d47f33a0bb5fd6690081bacb72a24345594c9448` |
| spatex | checkpoints/spatex_variable.pt | `99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815` |
| phasecoder | checkpoints/v1/_sharding | `74391f8b8ec1a636bcaded736277190bae7b5c22600a1e43bd4184ee9c4d76c6` |
| phasecoder | checkpoints/v1/array_metadatas/process_0 | `45f663f37605b06739236c351c313925b4c2ae2018342c5c1f935f32159ac47d` |
| phasecoder | checkpoints/v1/array_metadatas/process_1 | `45f663f37605b06739236c351c313925b4c2ae2018342c5c1f935f32159ac47d` |
| phasecoder | checkpoints/v1/d/2080a340495ebabd04797c06bb74501a | `c7922dd747831122544e79d19e5a546bdf807a8c5ef316929dcb5fc911e0e94c` |
| phasecoder | checkpoints/v1/descriptor/descriptor.pbtxt | `d81e2981b08a5c29a451cf6544a5918da51c4e6e4c7456db74314cea54fe287f` |
| phasecoder | checkpoints/v1/descriptor/uuid-f34db68f-ce7f-4a04-8360-d12507c6437e | `d81e2981b08a5c29a451cf6544a5918da51c4e6e4c7456db74314cea54fe287f` |
| phasecoder | checkpoints/v1/manifest.ocdbt | `4cd050cc773431ef2c1064a493c3747400510d30929a460fb9faf7924b32fe02` |
| phasecoder | checkpoints/v1/ocdbt.process_0/d/2611d93ff7b7e2a962b053d5189b0d13 | `d70dd6d070a7408b2a6e4c04d1e98ad17498ba8468c39611879e9ef82591e6c0` |
| phasecoder | checkpoints/v1/ocdbt.process_0/d/3a57cafc8739dbb9d61a447d6fd7e60d | `82a9824a56edf1186b57edbf45c772d882df5419f8dd3fd4f9b088ba42cd7f43` |
| phasecoder | checkpoints/v1/ocdbt.process_0/d/8911998835175c298b49e81152957064 | `5f460e8e9f9338b5c907d410ebba06bde9183bc3ed410577ce15ace372d7c85f` |
| phasecoder | checkpoints/v1/ocdbt.process_0/d/d0e2fea2f65090c944f2399ae99a22a5 | `df7dab14d9d32e412ab000bbe95ac0f00bb48b504cf4b6ebf1a647dfcc12955c` |
| phasecoder | checkpoints/v1/ocdbt.process_0/manifest.ocdbt | `5c641dbf0e078e897605ca5a389cc31dd15d861e072d85285221e962e265ac24` |
| phasecoder | checkpoints/v1/ocdbt.process_1/d/13c905070b9a19d54b6ef0566b7c802f | `140681b4fc9483450b56d848066bc1af3a1a79a1c4eedd76f68fc09250e06f2f` |
| phasecoder | checkpoints/v1/ocdbt.process_1/d/ee82985202316694a74a90a739ce43f8 | `59e4b24f3be4059597fc9f7f2253474fe16794776c7a03628b8a0409692c721a` |
| phasecoder | checkpoints/v1/ocdbt.process_1/manifest.ocdbt | `2d541f22d7446da2e88ffdbc495329711e6b36493592fa56c682effcbd23f2cb` |
