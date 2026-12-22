# OBS4 V15 구현 명세와 실험 절차

이 문서는 `~/Downloads/obs4_Implementation_Only.md`의 구현 전용 범위를 적용한다. 모든 실행 경로는 obs4 디렉터리를 기준으로 한다. 기존 V9–V14의 수치와 체크포인트는 V15 검증에 사용하지 않았다. 기존 모델·코퍼스·공유 환경과 이전 실행 스크립트는 수정하지 않았다.

## 기존 소스 대응표

표의 B는 `../../baseline/models`, N은 `B/nemotron/source/nemo/collections/asr`, P는 `B/phasecoder/source/phasecoder_jax`이다.

|실제 소스와 함수|확인한 동작과 재사용 결정|
|---|---|
|N/models/sortformer_diar_models.py의 process_signal, frontend_encoder, forward_streaming_step|streaming_mode에서 전체 파일 최대치 정규화를 생략한다. 동기식으로 spkcache, fifo, 현재와 우측 입력을 연결한 뒤 encoder 출력을 전치해 encoder_proj에 전달한다. high_resolution 출력은 라이브러리가 캐시와 우측을 제거한다.|
|N/modules/sortformer_modules.py의 init_streaming_state, upsample_hidden, streaming_update, _compress_spkcache|512→192 투영 뒤 Conv1d와 시간 재배열, 독립 sigmoid 8슬롯 및 3종 activity head를 사용한다. 현재 청크만 FIFO에 추가하고 초과 시 앞부분을 AOSC로 옮겨 압축한다. 추론에서 외부 ID로 이 상태를 수정하지 않는다.|
|models/nemo.py의 Nemotron.init/step, models/nemo.sh|기존 NeMo 3.1.0+9b3fd80 환경과 `../../baseline/.artifacts/models/nemotron/Nemotron-3-Diarization.nemo`를 사용한다. 기존 로더가 후속 실행 때 해시를 확인한다. 16 kHz, 128 mel, 8×10 ms 스태킹, 31층·8헤드가 설계 기준이다. 로딩 후 chunk=3, right=1, FIFO=AOSC=264, update=222, 슬롯 8을 다시 검사한다. 모두 80 ms 단위다.|
|P/utils.py get_mag_phase_features, P/phasecoder_model.py arbitrary_mic_geometry_embeddings 및 PhasecoderModel.__call__, P/checkpoint_utils.py eval_step|JAX 원형은 mag와 phase를 붙이고 프레임 우선으로 펼친다. 좌표는 중심 기준 m 단위 구면 좌표를 변조한다. CLS 포함 5블록 4헤드, 256 FFN이다. 출력 순서는 방위·거리·고도 softmax, 공간 벡터다.|
|models/phase.py patches, geometry, PhaseCoder.encode, models/phase_export.py|기존 변환본 `models/phaseweights.npz`를 동결해 사용한다. 공개 repeat 순서를 보존하며 로컬 수정 tile 경로는 쓰지 않는다. Hann 256, hop 128, 양끝 128과 나머지 패딩 후 129+129→256 투영이다. 로컬 colabs/localization_demo_colab.ipynb는 방위 37만 no-source로 지정한다. 거리 13·고도 18에는 별도 미검출 인덱스를 가정하지 않는다.|
|models/spatial.py UMA, spectrum, bank, directional|기존 16채널 좌표와 36방향 관측을 재사용한다. 2 m 가상 구면의 방향 격자를 사용한다. 좌석, 좌석 쌍, 개인별 정답 방향은 입력에 없다.|
|data/scenes.py manifest, render(images=True), models/nemo_score.py reference|기존 LibriSpeech 분할과 RIR 합성을 학습 및 성분 채점에 재사용한다. V15에서는 fixed_gain=True와 설정의 참조 채널을 사용한다. 전체 음원 표준편차와 V 포함 전 구간 peak 대신 각각 0.05를 사용한다. 전체 최대 성분 전력은 사후 활동 정답에만 사용한다. N01 A1의 program SHA, 스윕 시작·끝 기반 시계 매핑, 10 ms 중앙점 참조와 공통 유효 마스크는 채점에서만 사용한다.|
|B/spatex/source/src/training/network_DeFTAN2.py Net.forward, SimpleSpeakerEncoder, EcapaSpeakerEncoder|Net.forward는 gt와 enrollment를 요구하고 구간 표준편차와 중앙 STFT, oracle activity 손실을 쓴다. ECAPA 래퍼의 해당 경로는 Identity와 strict=False를 쓴다. 검증된 온라인 모델로 취급하지 않았다. S0는 직접 구현한 DAS 또는 MVDR이다.|
|`../../baseline/.artifacts/models/embedding/config.yaml`, v15/context.py voice, adapters.SpeakerEncoder|로컬 설정은 pyannote WeSpeakerResNet34, mono 16 kHz이다. 기본은 짧은 신호의 32대역 로그 스펙트럼 모양을 비교하는 휴리스틱이다. 선택 입력인 speaker_encoder는 이미 내보낸 TorchScript 파일을 요구한다. pyannote 원시 가중치 파일을 넣으면 안 된다.|
|`../../../motivation_exp/.venv`의 faster_whisper/transcribe.py WhisperModel.transcribe|v15/asr.py에서 별도 CPU 프로세스로 로컬 large-v3-turbo를 연결한다. 단독으로 판정한 연속 5블록 또는 턴이 끝날 때 남은 2~4블록을 전송한다. 해당 모델이 스트리밍 상태를 제공한다고 가정하지 않는다.|
|v14/dsp/route.c obs4_route, v15/dsp/spatial.c|기존 라우터는 사전 계산 특징과 학습 파라미터를 요구한다. 이번 C99 전처리는 독립 상태 API로 작성했다.|

### 모델 입력과 시간축

- `Engine.push(x,start,arrival_ns)`의 x는 동기 float32 [T,C], 원본 sample 기준 [start,end)다. 0부터 순서대로 호출하고 반환 iterator를 끝까지 소비한다. 보류 V=[12,15], 다른 14개 G 중 기준 0, PhaseCoder=[1,7,8,14]가 기본이다. 모든 인덱스는 0부터 시작한다. 합성 8채널은 별도 설정을 쓴다. N01 어댑터는 mic-01부터 mic-16 순으로 10 ms씩 읽고 길이·형식·동기 길이·결손·peak·clipping·0 개수를 검사한다. 동일 길이는 물리 동기 보장이 아니다. 채널별 AGC나 시차 제거는 없다.
- G와 V는 입력 복사부터 별도 저장소를 쓴다. V 링과 미사용 블록은 Verifier가 소유한다. 큐가 차면 동기적으로 앞 청크를 내보낸다. 첫 5120 이후 3840샘플씩 추가하고 [3840k,3840(k+1))만 확정한다. 종료 시 남은 유효 샘플과 ceil(n/160)개 활동 프레임만 내보낸다. 빈 flush는 무해하다. reset은 캐시·큐·합성·프로필·ASR 세대·GRU를 폐기한다. 한 Frozen 인스턴스는 동기적으로 한 세션에서만 사용한다.
- NeMo에는 왼쪽 320샘플과 최대 5120샘플을 주고 기존 330 ms 도우미가 요구하는 경계 여유는 0으로 채운다. 첫 블록도 왼쪽에 0을 붙인다. 원본 330 ms와 수치 동등성은 미검증이다. encoder_proj 입력 hook은 이전 캐시 길이를 제외한 [1,3,512]만 남긴다. activity_head 직전 [1,24,192]와 activity [1,24,3]은 기존 래퍼가 제공한다. [1,24,8] 확률에는 sigmoid를 다시 적용하지 않는다. debug에서 원시 프레임 시각, FIFO/AOSC 길이, 로짓과 PhaseCoder 결과를 기록한다. 압축 후 개별 캐시 원소의 과거 ID는 추정하지 않는다.
- PhaseCoder에는 과거 160과 현재 3840의 [1,4000,M] 및 [M,3]을 제공한다. 최초와 EOS에서 0 패딩한다. 패치 수는 `1+ceil(N/128)`개 프레임에 M을 곱해 검사한다. 한 블록 전체에 attention이 있으므로 해당 블록이 도착한 뒤에만 공유한다. 단일 CLS에서 두 방향을 확정하지 않는다. Gemma 3n이나 전사 정보는 들어 있지 않다.
- `spatial.observe`는 sqrt Hann 320, hop 160의 complex64 [161,25,G]를 쓴다. 경계용 160샘플은 5120 이내다. 현재 통계의 중복 갱신을 피하기 위해 공분산은 마지막 중복 프레임을 제외한다. 과거 단독 발화에서 RTF를 추정하며 미등록은 기하 steering으로 시작한다. 정규화된 다중 열 투영과 pinv 대체, IPD·coherence·SRP-PHAT·잔차와 방향 변화량을 사용한다. 동일 방향, 저주파, 이동·잔향에서는 신뢰도가 낮아질 수 있다. 각도는 +x에서 +y로 양의 도 단위다.
- `Context`는 종료 샘플 ≤ 현재 블록 시작, 준비 ns ≤ 결정 시각인 전사만 사용한다. 128차원 단어 해시와 질문 단서, 전환 빈도 및 경과시간으로 후보 순위만 최대 0.12 보정한다. 이름을 ID에 연결하지 않는다. 음향·공간 탐지기의 입력은 변하지 않는다. 빈 텍스트, 지연 또는 버려진 전사는 보정하지 않는다. ASR은 연속 5블록 단위로 보내고 턴 경계에서는 남은 2~4블록도 보낸다. 단일 블록은 제외한다. ASR 프로세스 실패는 오류로 알린다. 빠른 재생에서는 실제 문맥 도착률이 낮을 수 있다.
- `Bank.rank`는 후보 음색, 공간 일치도, 과거 품질 및 문맥을 비교한다. NEW는 key=null이고 확률 보정이 되지 않은 점수다. 승인 시 증가하는 ID를 부여하며 단독 발화에서 프로필을 갱신한다. 장기 트랙 수는 기본 32개다. 새 후보는 블록에 기존 활성 슬롯이 하나일 때 한 명까지 처리한다. A가 실제로 활성인 10 ms 프레임에서만 B의 순위용 음성과 발행 파형·활동을 유지한다. 슬롯을 재사용할 때는 기존 전달함수와 독립된 기하 빔으로 화자 교체를 검사한다. 복수 슬롯은 S0를 보존하고 추가 후보는 보류한다. 한 채널만 유효하면 단일 기준 출력, 기준 채널 결손이면 무출력이다.
- `spatial.choices/separate/render`의 제안은 G 내부 인덱스를 쓴다. 기록은 원래 채널로 복원한다. 기준 마이크와 각도별 구분 가능성, 간격, SNR 대리량을 이용해 후보를 제한한다. 기본 DAS와 억제 강도별 MVDR은 각각 원신호에 복소 가중치를 적용한다. 후자는 주 성분과 누적 혼합 공분산을 조합하며 특이·저에너지 bin은 DAS로 대체한다. 트랙별 마지막 프레임과 가중치를 재사용하고 연속성이 끊기면 폐기한다. 마스크 모듈은 선택적 TorchScript [1,F,T,2C]→[1,F,T] 경로다.
- `Verifier.check`는 고정된 A와 B의 V 예측에 기하 전달함수 또는 이전 단독 구간의 RTF를 사용한다. H0와 H1의 정규화 잔차 차이, 채널별 위상과 지연 정합, 복제 유사도, 음성 대역 에너지 비율을 검사한다. 같은 V에 gain을 피팅하지 않는다. 음성성은 대리량이다. V 미관측은 보류, 복제·역상은 기각한다. S0의 파형은 수정하지 않는다. 이전 합성 필터와 과거 V 전달함수는 문맥 보정 전 음향 ID로 찾는다. 수락한 B만 별도 bank 사본에서 준비하고 최종 시각을 다시 검사한 뒤 반영한다. V 보류는 통계적 독립을 뜻하지 않는다.
- `Writer`는 FLOAT WAV, 활동, tracks.rttm과 원시 슬롯용 slots.rttm, little-endian posterior [F,8], packets.jsonl을 기록한다. 미활동 구간은 무음으로 채운다. 두 번 쓰거나 순서가 틀리면 실패한다. 기준 파일 누락은 오류다. 보류 파일 누락과 보류 채널 읽기 실패는 결손으로 기록하고 검증을 보류한다. 모델·형상 오류는 임의 결과로 대체하지 않는다. 상태 변경 중 예외가 발생한 세션은 폐기 후 새 세션으로 시작한다.

## 학습과 평가

|모듈|입출력과 손실|정답·상태|
|---|---|---|
|MissNet|float32 [B,L,8,8] posterior의 평균·피크·이전 평균 차이·top2·격차·개수와 hidden [B,L,512], auxiliary [B,L,3]을 결합한다. 공간 [B,L,310]은 16개 수공 특징, 256 임베딩과 38 방위 확률이다. 각 64차원 투영과 6개 가용성·시각 값 → 단방향 GRU 96 → [B,L] logit이다. L은 80 ms 단위다.|합성 장면 단위 Hungarian 대응 후 참조 활동 중 누락이 하나라도 있는 80 ms를 양성으로 둔다. 양성 가중 BCE와 valid 마스크를 사용한다. PC 결손은 0과 결손 마스크로 처리한다. 동일 길이 장면 전체로 학습하며 온라인은 3스텝씩 hidden과 이전 평균을 넘긴다.|
|Utility|[N,23] action·공간 특징 → [N,4] 복구·A 복제 위험·오탐·필터 ms. 앞 셋은 BCE, 비용은 log1p Smooth L1이다.|합성 train/dev 동일 블록에 실제 후보 필터를 적용한다. 기존 단일 트랙이 활동하는 시간 중 대응되지 않은 프레임이 가장 많은 참조를 선택하며 동률이면 더 작은 성분을 택한다. 누락 구간의 SI-SDR과 개선이 양수이고 누설이 0.5 미만이며 레벨 오차가 20 dB 이내인 경우 유음 프레임 비율을 복구 표적으로 삼는다. 누락 없음과 A 복제에는 복구 표적 0을 준다. A 파형은 불변이므로 손상 위험에는 A의 중복 전송을 쓴다. 비용은 필터 계산만 포함하며 전체 지연은 별도로 측정한다.|
|Scheduler|남은 시간과 예산의 최솟값, harm·false 한도를 통과하는 후보 중 기대 복구 최대를 택한다.|학습 파일이 없으면 adaptive는 UNCALIBRATED와 skip을 반환한다. 고정 basic/enhanced는 별도 대조군이다. MissNet 요구 조건에서 체크포인트가 없으면 중단한다.|

각 head는 별도 학습하고 dev 손실 최저 체크포인트를 저장한다. 현재 학습된 V15 head는 없다. 학습 manifest의 원본 해시와 화자 교차를 검사한다. N01은 A1 단독 사후 평가이며 같은 program의 반복 재생은 독립 표본으로 더하지 않는다. 선택 입력 `windows222`는 녹음 기준 시작 샘플 정수 목록 JSON이고 겹친 창은 합집합으로 한 번만 채점한다. 전체 녹음에서 ID 대응을 고정하고 창 사이의 공백은 사건을 끊는다. turns에는 해당 창과 교차한 원래 턴 전체의 경계와 성공 여부를 남긴다. `words`는 세션별 `ref`와 방법명 키에 토큰 배열을 둔 JSON이다. 없으면 단어 삭제는 null이다.

|단계|비교 및 출력|
|---|---|
|E0|원본 8슬롯 posterior 판정, 동일 외부 연결기의 S0 DAS, MVDR. 320 ms 어댑터 기준이다.|
|E1|원본과 0.35 임계값. 2인 중 1명만 정답, 전체 누락, 혼동, 슬롯 수 제약, 재등장 실패, 짧은 발화와 총 활동량, 가능한 경우 수신 레벨 차이를 구분한다.|
|E2|활동 헤드, 단순 융합, 음향, 전통 공간, PhaseCoder, 잔차 포함·제거, 전체, 턴·텍스트·과거 텍스트 순환 이동. 학습 비교는 음향을 공통으로 둔다.|
|E3|고정·무작위·SNR·동적 4개, 고정 빔, 저비용, 잔차 전용과 원본 접근.|
|E4|무검증·동일 채널·완전 보류·과거 보정·6채널 분리·전체 분리. 4+2와 6은 최종 사용 채널 수만 맞춘다. 전처리 및 비용은 다를 수 있다.|
|E5|적응 예산·비용 제한 제거·고정 정책·6채널·문맥·S0. 원래 속도 파일 재생이다. 단조 시계로 고정한 입력시각에 비해 밀린 시간도 포함한다. 실기기 캡처는 수행하지 않는다.|

기준 활동은 S0이며 각 녹음에서 일대일 대응을 구한다. DER과 손상·복구는 10 ms 단위, collar 0, 중첩 포함이다. M은 놓친 참조 화자 프레임, K는 기존 정답 프레임이다. 대응 재최적화가 결과에 영향을 줄 수 있다. 누락 AP의 모집단은 공통 8슬롯이다. 10 ms 진단과 원본 시각 기준 80 ms 학습 단위 AP를 분리한다. [2차 검토](v15_review/final.md)에 기한 내 승인 트랙 지표와 임계값을 기록했다. 정확한 성분이 있는 합성에서만 240 ms 연속 구간의 SI-SDRi, 누설과 레벨을 구한다. 기한 내 복구는 S0가 놓치고 해당 방법이 활동을 주장한 연속 구간마다 다시 검사한다. ID 정답, SI-SDR과 개선 양수, 누설 0.5 미만, 동시 정답 화자 손실 1 dB 이내와 출력 기한 준수를 요구한다. 무음인 10 ms 프레임은 분모에만 남긴다. B의 참조 성분 대비 레벨 오차는 기본 20 dB 이내로 제한하며 보호할 화자 손상은 실제 중첩 구간마다 판정한다. 보호하는 기존 화자는 S0 대비 SI-SDR과 출력 레벨의 하락을 각각 검사한다. 블록 단위 변화량은 진단용이다. [모듈 연결 재검토](v15_review/connections.md)에 원본 시간축과 검산 기준을 정리했다. N01의 해당 지표, 분모가 없는 비율, 비정속 실행의 지연은 null이다. 400 ms는 목표이며 버퍼 320 ms와 주기 240 ms는 별개다. 후보 승인 후 파일 쓰기에서 생긴 지연도 commit_ns 위반에 포함한다.

### 선행연구와 판단 근거

[MCA-DCF-DS](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf)는 분리·화자 구분 결합과 적응용 시뮬레이션에 공간 정보를 쓴다. 공간 융합 자체는 새 기여로 주장하지 않는다. [Contextual Speech Extraction](https://arxiv.org/abs/2503.08798)은 과거 대화 텍스트를 추출 단서로 쓴다. 여기서는 언어 단서가 발화 존재를 결정하는 오류를 피하려고 순위 보정만 허용했다. [M2M](https://arxiv.org/abs/2402.09313)은 근접 마이크의 혼합 신호를 약한 감독에 활용한다. 본 검증 가설은 **후보를 고정한 뒤** 별도 채널의 예측 오차가 충분히 감소할 때만 추가 트랙을 발행하는 정책의 효용이다. 보류에 따른 분리 손실과 추가 비용이 오탐 감소보다 클 수 있다. 같은 지연·손상에서 6채널 분리나 무검증이 동등 이상이면 이 가설을 지지할 수 없다.

구조 참고 자료로 [Nemotron 논문](https://arxiv.org/abs/2611.12246), [모델 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization), [Transformers 설정](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/main/config.json) 및 [구현](https://github.com/huggingface/transformers/blob/main/src/transformers/models/nemotron3_diarization/modeling_nemotron3_diarization.py), [PhaseCoder 논문](https://arxiv.org/abs/2601.21124)과 [공개 코드](https://github.com/google-deepmind/phasecoder)를 구분해 기록한다. 실제 호출은 위의 로컬 NeMo와 기존 PyTorch 이식본 기준이다.
