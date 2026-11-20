# 2026-11-05 1차 자료 확인 기록

이 문서는 신규성의 증명이 아니라 중복 위험 점검이다. 논문 발표와 공개 체크포인트 확인, 실제 로컬 실행을 구별한다. 검색으로 코드를 찾지 못한 경우 `없음`이라고 단정하지 않는다.

| 연구 | 확인한 연도·알고리즘 | 코드·모델 / 이번 실행 | 우리 주장이 겹치면 안 되는 부분 |
|---|---|---|---|
| [DABse](https://arxiv.org/abs/2012.00403), [저널](https://doi.org/10.1016/j.specom.2022.04.002) | 2020 preprint, 2022 Speech Communication. Target speaker extraction으로 target SNR 추정 → channel 선택 → mask-based MVDR | 논문 확인. 이번 검색에서 저자 공식 pretrained artifact 확인 못함. 미실행 | 화자별 quality 기반 channel selection 자체 |
| [PickNet](https://www.microsoft.com/en-us/research/publication/picknet-real-time-channel-selection-for-ad-hoc-microphone-arrays/) | ICASSP 2022. 짧은 spectral context에서 active talker에 가까운 장치를 frame별 선택. 동시에 한 명만 발화하는 가정 | 공식 논문 페이지 확인. 공식 weights 검증 못함. 미실행 | 실시간 동적 channel switching, 낮은 연산량 주장 자체 |
| [TS-SEP](https://arxiv.org/abs/2303.03849), [MERL 코드](https://github.com/merlresearch/tssep), [평가 recipe](https://github.com/fgnt/tssep_data) | 2023 preprint, TASLP 2024. 추정 speaker embedding에 조건화한 diarization/separation 결합 | AGPL core 코드, LibriCSS pretrained evaluation recipe 확인. Kaldi/MPI 등 전체 recipe 미구축; weights 다운로드·실행 미완료 | speaker-conditioned joint segmentation/separation 자체 |
| [GPU GSS](https://github.com/desh2608/gss), [논문](https://arxiv.org/abs/2212.05271) | 2022 preprint. Diarization-guided cACGMM masks, MVDR; WPE 옵션 | MIT 코드 commit `10fad18cae85e2e4342c77421abc70c9c5da23ed` 설치·GPU 실행. 학습 checkpoint 불필요. 이번 screen: WPE off, cACGMM 20+1 iterations, ±10 s context | diarization을 이용해 추가 분리하는 것 자체 |
| [CHiME-8 DASR](https://github.com/chimechallenge/chime-utils), [ESPnet recipe](https://github.com/espnet/espnet/blob/master/egs2/chime8_task1/README.md) | 2024. NeMo 계열 diarization, GSS, ASR를 포함한 강한 시스템 비교 | 공식 배포·pretrained ASR recipe 확인. 전체 challenge 시스템은 미실행. 로컬 조합을 공식 CHiME baseline 재현이라고 부르지 않음 | GSS + diarization + 강한 ASR 단순 조합 |
| [STCON CHiME-8](https://arxiv.org/abs/2410.13411) | 2024. Guided target speaker extraction과 GSS 병용, diarization/refinement | 논문 확인, 전체 시스템 미실행 | guided extraction을 추가하는 방법 자체 |
| [MC-LExt](https://arxiv.org/abs/2510.15437) | 2025 preprint; ICASSP 2026 accepted list에서도 제목 확인. 각 채널 앞에 enrollment를 붙여 공간·화자 단서를 함께 학습 | 논문 확인. 공식 pretrained weights 검증 못함, 미실행 | multi-channel enrollment conditioning 자체 |
| [PATSE](https://arxiv.org/abs/2606.29497) | 2026, Interspeech accepted 표기. DOA로 target stream을 추출해 diarization 의존도를 줄임 | 논문 abstract 확인. 공식 코드·모델은 미검증 | 위치로 화자를 유지하거나 sparse speaker activity를 처리한다는 주장만으로 신규성 없음 |
| [Training-Free Multi-Step Inference for TSE](https://arxiv.org/abs/2603.10921) | 2026 preprint. Frozen model로 mixture/estimate를 보간하며 반복 후보 생성·metric 기반 선택 | 논문 확인, 코드·weights 미검증 | test-time 추가 연산·반복 추출·non-intrusive metric으로 선택하는 것 자체 |
| [SIMA](https://arxiv.org/abs/2505.16168), [ISCA](https://www.isca-archive.org/interspeech_2025/xue25_interspeech.pdf) | Interspeech 2025. 입력 난도에 따라 다른 ASR 호출을 선택 | 논문 확인, 로컬 모델 미실행 | 쉬운 입력은 싸게, 어려운 입력은 강한 ASR로 보내는 일반적 cascade |
| [Rethinking Processing Distortions](https://arxiv.org/abs/2404.14860) | 2024 preprint. interference/noise/artifact 오류 분해, observation adding 및 AB-SDR | 논문 확인, 해당 학습방법 미실행 | enhancement가 ASR를 해칠 수 있다는 현상 자체 |
| [REAL-TSE 2026](https://real-tse.github.io/challenge/), [논문](https://arxiv.org/abs/2607.15198) | 실제 대화, enrollment mismatch, overlap 등에서 TSE 평가 | 공식 challenge 페이지 확인. 새 데이터 다운로드/동의 미수행 | 합성 read-speech 밖으로 옮겼다는 것만으로 신규성 없음 |

실제 실행한 모델: [Whisper large-v3-turbo CT2 변환](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo), [SpeechBrain ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb), [Silero VAD](https://github.com/snakers4/silero-vad), 위 GSS. ECAPA는 VoxCeleb speaker verification 모델이며, 이번 diarizer는 SpeechBrain spectral clustering을 사용한 로컬 baseline이다. 현대 overlap-aware diarizer의 최선 성능을 대표하지 않는다.

## 데이터 확인

- [ICSI 공식 다운로드](https://groups.inf.ed.ac.uk/ami/icsi/download/)는 signals/transcription의 CC BY 4.0 배포를 명시한다. 로컬 원본 archive와 주석을 직접 읽었다. 75회의 MRT에서 텍스트가 있는 화자 10명을 가진 회의는 Bed016, Buw001. 개인 채널이 있는 화자는 각각 6명, 8명이다. 따라서 “10명이 모두 clean isolated source를 제공”하는 조건은 만족하지 않는다. 40 GB 기존 자료 재사용, 누락 파일 1개(Bdb001/chanE)는 이번 선정 회의와 무관하다.
- [NOTSOFAR-1](https://arxiv.org/abs/2401.08887)은 4–8명 참석, 실제 여러 회의실 조건이다. [공식 데이터 안내](https://www.chimechallenge.org/challenges/chime8/task2/data)는 다운로드와 licence 항목을 제공한다. 이번에는 로컬 ICSI를 우선하여 내려받지 않았다. 10명 자연 회의 요구의 직접 대체가 아니다.
- AMI의 기존 ES2004a 다중채널 파일은 확인했으나 모든 채널을 서로 다른 10명 화자로 취급할 수 없다. 기존 `play_10_speakers.py`의 기본 “처음 10개 WAV” 설정은 speaker 원천 선택으로 사용하면 안 된다.
- 합성·물리 replay 원천은 ICSI에서 annotation상 겹침이 없는 10명 headset 발화를 고른 것이다. 원래 회의 문맥·turn-taking을 보존하지 않으며, headset leakage가 전혀 없다는 보장은 없다.

## 현재 확인으로 주장할 수 없는 것

`failure-aware enhancement`라는 정확한 이름의 검색 결과가 빈약하더라도 해당 아이디어가 새롭다는 증거는 아니다. Error prediction, ASR confidence calibration, selective inference, extraction verification, open-set diarization을 더 넓게 비교해야 한다. 각 후보는 최신 1차 자료와 실제 강한 baseline의 결합 검증 전까지 provisional이다.
