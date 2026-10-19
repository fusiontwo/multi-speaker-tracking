# UMA16 녹음 진단과 공간 정보 분석

2026-10-19 추가: [사진 기준 마이크 부분집합 실험](#마이크-부분집합-실험사진의-번호-기준), [배치 그림](figures/array_presets.png), [QasHctl 선택을 반영하는 녹음기 사용법](../uma-16-ubuntu/README.md#qashctl에서-채널-선택-후-녹음).

2026년 10월 19일 녹음 `20261019_103004`에 대한 조사 결과와 실행 도구다. **녹음 레벨은 실제로 낮지만, 채널 분리 과정의 감쇠는 없다. 전체 채널에 같은 +25 dB를 적용한 파생 파일을 사용할 수 있으며, 증폭이 SNR을 개선하지는 않는다. 이번 파일의 화자는 사용자 설명에 따라 1명으로 고정해야 한다.**

대상은 `/home/yereum/MeetingRecordings_yereum/recordings/20261019_103004/`의 `raw/`와 `multi-array/`다. 원본은 변경하지 않았다. 실측은 파형·메타데이터 분석이며, 청취에 의한 발화 내용 판정이나 정답 annotation은 포함하지 않는다.

사용자가 확인한 조건: UMA16v2를 테이블 한쪽에 **수직**으로 고정하고 수음 면을 화자에게 향하게 했다. 동일한 한 사람이 0.3, 1, 2, 3 m로 이동하고 테이블 주위를 돌았다. 거리별 시작·종료 시각과 USB 방향은 알려지지 않았다. 이 조건은 [recording_context.json](recording_context.json)에 저장했다.

**1. 레벨 측정과 원인 판단**

| 항목 | 실측 또는 녹음 당시 기록 | 해석 |
|---|---|---|
| 길이 | 898,003 samples, 56.1251875초 | 모든 채널의 공통 시간축 |
| 파일 형식 | 16 kHz, 16채널, signed PCM32 WAV | 장치가 보고한 유효 비트 수는 24 bit; PCM32 컨테이너와 구분 |
| 장치 및 입력 | `hw:CARD=UMA16v2,DEV=0`, S32_LE | ALSA 하드웨어 직접 캡처 |
| 입력 믹서 | 캡처 전후 master·16채널 모두 0 dB/on | 기록상 입력 볼륨 감쇠는 없음 |
| 소프트웨어 이득 | 0 dB | 기록상 AGC·정규화·리샘플링 없음 |
| raw 대 mono | 16채널 전체를 다시 읽어 샘플 단위 완전 일치 | 분리 과정에서 소리가 작아지지 않음 |
| 채널별 전체 RMS | −68.34 ~ −66.19 dBFS | 무음·배경·음성을 모두 포함 |
| 16채널 합산 평균전력의 RMS | −67.50 dBFS | 채널 평균 파형을 만든 값이 아님 |
| 채널별 최대 100 ms RMS | 약 −55.11 ~ −52.48 dBFS | 발화만의 RMS라고 단정할 수 없음 |
| 전체 최대 sample peak | −28.3913 dBFS, CH11, 43.9973초 | 짧은 큰 피크가 전체 증폭 여유를 제한 |
| near clipping | 0 sample (`abs(x) >= 0.999`) | 원본에서 디지털 포화 징후 없음 |
| sample peak −3 dBFS 기준 공통 최대 이득 | +25.3913 dB | 샘플 기준이며 true peak 측정은 아님 |

캡처 로그의 `arecord_returncode=1`은 `Aborted by signal Interrupt` 및 `status=stopped`와 함께 기록되어 있다. 이 로그에는 overrun 오류가 없고, 사용자 중단과 부합한다. 다만 WAV만으로 녹음 당시의 모든 USB 전송 문제까지 부정할 수는 없다.

레벨 통계와 입력 파일별 SHA-256은 [channel_levels.csv](outputs/20261019_103004_vertical/channel_levels.csv), [summary.json](outputs/20261019_103004_vertical/summary.json)에 있다. 음성 정답 구간과 잡음 단독 구간을 구분하지 않았으므로 **실측 SNR을 확정하지 않았다.** 100 ms RMS의 p10은 채널별 약 −74.7 ~ −73.5 dBFS, p95는 −61.5 ~ −59.7 dBFS다. 이 차이는 구간 간 에너지 차이이며 SNR이 아니다.

추가 Welch PSD 점검에서 0~5초와 50~55초의 전력 중 약 89.1%, 87.5%가 300 Hz 미만에 있었다. 이는 저주파 성분이 전체 RMS에 크게 기여한다는 뜻이다. 해당 구간을 잡음 단독 구간으로 판정한 것은 아니며, 팬·진동 등 구체적인 원인도 이 측정만으로 정할 수 없다.

**UMA16의 기본 특성으로 설명 가능한가**

UMA16은 16개 원시 마이크 신호를 제공하는 개발용 어레이이며, 스마트폰처럼 완성된 음성 증폭 결과를 출력하는 제품으로 볼 수 없다. 사용된 Knowles SPH1668LM4H-1의 전형적 감도는 **94 dB SPL, 1 kHz에서 −29 dBFS**, 부품의 SNR은 특정 시험 조건에서 65.5 dB(A)다. 이 부품 SNR은 이번 회의 녹음의 SNR이 아니다. [miniDSP 제품 사양](https://www.minidsp.com/products/microphone-arrays/uma-16), [Knowles 원본 데이터시트 3쪽](https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/1187/SPH1668LM4H-1_Rev_A.pdf)

같은 기준과 선형 변환을 가정한 예시로, 마이크 위치의 음압이 60 dB SPL이라면 `−29 + (60−94) ≈ −63 dBFS` 수준이 가능하다. PDM→PCM 이득, 주파수·가중치, dBFS의 RMS 기준 차이를 포함한 실제 장치 교정값은 별도로 필요하다. **낮은 RAW 레벨 자체는 사양과 모순되지 않지만, 현재 장치가 정상 감도로 동작한다고 확정할 수는 없다.**

특히 이번에는 0.3~3 m로 거리를 바꿨다. 자유음장 점음원 모델에서는 거리가 10배가 되면 직접음 음압은 약 20 dB 감소한다. 실내 반사와 발화 크기 변화 때문에 실제 구간 차이가 반드시 20 dB인 것은 아니다. 거리별 타임스탬프가 없어 특정 구간을 30 cm 또는 3 m라고 대응시키지 않았다.

감도를 확인하려면 같은 음원·고정 거리·고정 방향으로 반복 녹음하고, 교정된 기준 마이크 또는 SPL 측정기로 해당 위치의 음압을 함께 측정한다. 수음 구멍의 가림, 고정구 진동, 책상 반사도 확인한다. 다음 녹음에는 거리·방향을 바꾸기 직전에 구간 표식을 남기면 거리별 레벨과 방향 오차를 정량 비교할 수 있다.

PCM 처리에서 주의할 점도 있다. `soundfile.read(dtype='float64')`는 이미 정규화된 실수를 돌려주므로 다시 `2**31`로 나누면 안 된다. 이 파일의 정수 최대 절댓값은 81,727,104로 24-bit signed 범위를 넘으며, 낮은 8 bit도 모두 0이 아니다. 따라서 “24 bit를 32 bit에 담았으니 무조건 8 bit 시프트”하는 보정은 근거가 없다. 유효 해상도 역시 저장 비트 패턴만으로 단정하지 않는다.

**학습과 실험에 미치는 영향**

작은 진폭과 낮은 SNR은 별개다. 부동소수점으로 정확히 읽은 신호에 상수 이득을 적용하면 시간·주파수·위상 구조를 보존한다. 반면 고정 에너지 문턱을 사용하는 VAD, 절댓값 또는 로그 에너지에 민감한 모델 입력, 학습·평가 사이의 레벨 불일치에서는 성능 문제가 생길 수 있다. 원거리 녹음의 낮은 직접음 대 잡음·잔향 비율은 증폭으로 해결되지 않는다.

실험은 동일한 정답·동일한 split에서 원본, 공통 이득 적용본, 학습 중 공통 random gain 조건을 비교한다. VAD의 miss/false alarm, diarization의 DER, 전사를 하는 경우 WER를 확인한다. 이번 파일은 1인이므로 화자 클러스터링보다 VAD 누락과 잡음 오검출을 먼저 확인한다. separation 지표를 쓰려면 깨끗한 타깃 음원이 별도로 있어야 한다.

| 처리 | 데이터셋 활용 판단 |
|---|---|
| 세션 전체·16채널 공통 상수 이득 | 권장 가능한 파생본. 이득·원본 해시·샘플 수 기록 |
| 채널별 독립 peak/RMS 정규화 | 채널 간 레벨 차이(ILD)를 바꾸므로 공간 학습용에는 피함 |
| 채널별 독립 AGC·압축·노이즈 제거 | 시간에 따른 레벨/위상/지연 관계를 바꿀 수 있어 별도 실험으로 관리 |
| 낮은 진폭을 곧바로 PCM16으로 저장 | 작은 신호의 양자화 손실 가능. FLOAT/PCM24/PCM32 유지 또는 적절한 이득 후 변환 |
| 혼합 음성과 정답 source를 서로 다르게 증폭 | supervised separation의 혼합 관계·타깃 스케일을 훼손할 수 있음 |
| 같은 녹음의 채널·증폭본을 train/test에 나눔 | 데이터 누출. 세션·화자 기준 분리 필요 |

공통 양의 상수 `g`에 대해 `y_m(t)=g*x_m(t)`이므로 신호와 잡음의 비율, 채널 간 지연, IPD, ILD는 유지되고 공분산은 `g²`배가 된다. 클리핑 또는 비선형 처리가 들어가면 이 보존 관계가 깨진다.

현재 파일 전체에 +25 dB를 적용하면 배율은 17.7827941, 최대 sample peak는 **−3.3913 dBFS**, 전체 RMS는 약 −42.50 dBFS다. +30/+35/+40 dB를 무조건 적용하면 각각 **10/116/527개**의 채널 샘플이 full scale을 넘는다. 조용한 구간만 보고 큰 이득을 정하면 안 된다. 향후 녹음에도 +25 dB가 항상 안전하다는 의미는 아니다.

다음 두 파생본을 생성하고 저장 후 재검증했다. FLOAT WAV이며 샘플 수·시작 시각·샘플레이트는 원본과 같다. 이 파생본을 추가로 AGC 처리하지 않았다.

- [청취 및 annotation용 CH01 +25 dB](outputs/20261019_103004_vertical/listening_ch01.wav)
- [공간 실험용 16채널 공통 +25 dB](outputs/20261019_103004_vertical/listening_16ch.wav)

CH01은 편리한 고정 참조 채널로 선택했으며 최상의 SNR 채널이라고 판정한 것은 아니다. 증폭본도 충분히 크게 들리지 않으면 청취 볼륨이나 구간별 검수용 사본을 사용하되, 학습용 원본과 처리 이력을 구분한다.

**2. 화자분리 annotation 방법**

먼저 작업을 구분해야 한다. Diarization annotation은 “누가 언제 말했는가”를 표시하는 것이고, source separation은 동시에 섞인 음성에서 화자별 파형을 복원하는 것이다. **마이크 채널 16개는 화자별 정답 음원 16개가 아니다.** Diarization 라벨만으로 supervised separation에 필요한 깨끗한 화자별 타깃을 얻을 수는 없다.

**이번 56초 파일은 `SPEAKER_00` 한 명으로 고정하고 발화 구간을 검수하는 방법이 가장 직접적이다.** 거리와 방향이 바뀌어 음색·레벨이 달라져도 같은 ID를 유지한다. 이동 소리·장비 접촉음·반사음은 별도 화자가 아니다. 녹음 전체를 연속 발화로 채우지 말고 실제 말한 구간만 표시한다.

1. `listening_ch01.wav`를 ELAN에 열고 `SPEAKER_00` 시간 정렬 tier를 만든다. 원본과 파생본은 0초 기준으로 일치한다. 필요하면 다른 채널도 함께 확인한다.
2. 56초 전체를 반복 청취하면서 발화 시작·끝을 표시한다. 조용한 원거리 구간, 이동 중 발화, 짧은 대답·호흡·웃음의 포함 기준을 먼저 정한다. 단어 전사는 별도 tier로 둔다.
3. 자동 초안이 필요하면 VAD 결과를 사용하거나 pyannote에 `num_speakers=1`을 지정한다. 이 옵션은 ID 수에 대한 제약이지 잡음·무음의 자동 정답 보장이 아니다.
4. 파형·스펙트로그램을 보며 경계를 확대 검수한다. 소리가 들리는데 의미를 모르면 전사에 `unintelligible`을 기록하고, 음성이 존재하는 구간을 임의로 삭제하지 않는다.
5. 다른 검수자가 전 구간을 독립 검토하고 불일치를 합의한다. 경계 허용 오차는 프로젝트에서 명시한다. 예를 들어 20~50 ms를 작업 목표로 둘 수 있지만 이것이 정답 정확도의 보장은 아니다.
6. EAF 원본과 함께 RTTM 또는 `recording_id,start,end,speaker_id,event,review_status` 형태를 내보낸다. 좌표·거리 라벨은 실제 구간 정보가 확보된 곳에만 추가한다.

ELAN은 시간 정렬된 여러 tier를 다루며, 서로 다른 tier의 중첩 구간을 검사할 수 있다. 향후 여러 명의 동시 발화를 녹음하면 화자별 독립 tier에 같은 시간 구간을 중첩해서 표시한다. [ELAN 공식 안내](https://archive.mpi.nl/tla/elan), [공식 overlap 기능 설명](https://www.mpi.nl/corpus/html/elan/ch02s14.html)

여러 화자 녹음의 자동 초안으로는 공개된 `pyannote/speaker-diarization-community-1`을 검토할 수 있다. 16 kHz mono를 입력으로 사용하며 다채널 파일은 내부에서 평균 downmix한다. 따라서 UMA16 원본 16채널을 무심코 넣기보다 검수용 단일 채널이나 검증된 beamforming 결과를 넣는 편이 적절하다. 지연을 맞추지 않은 채널 평균은 주파수별 상쇄를 일으킬 수 있다. 모델의 공식 AMI SDM DER는 19.9%이며, 이는 이번 녹음의 예상 오류율이 아니다. [공식 모델 카드](https://huggingface.co/pyannote/speaker-diarization-community-1)

아래는 로컬 실행 예시다. 이번 작업에서는 pyannote 추론이나 자동 RTTM 생성은 하지 않았다. 모델 파일 접근에는 Hugging Face의 모델 이용 조건 수락과 토큰이 필요하고, pyannote 환경은 공간 분석 환경과 별도로 구성할 수 있다.

```python
import os
from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1", token=os.environ["HF_TOKEN"]
)
output = pipeline(
    "outputs/20261019_103004_vertical/listening_ch01.wav", num_speakers=1
)
annotation = output.speaker_diarization
annotation.uri = "20261019_103004"
with open("draft.rttm", "w") as f:
    annotation.write_rttm(f)
```

향후 다화자·중첩 발화의 정답에는 `exclusive_speaker_diarization`을 사용하지 않는다. 그것은 전사와 결합하기 편한 단일 화자 시간축으로, 중첩 발화의 정답 보존 목적과 다르다. 일반 `speaker_diarization` 결과를 검수한다. [pyannote의 exclusive diarization 설명](https://www.pyannote.ai/blog/community-1)

파일 형식 검증과 내용 검증은 별개로 수행한다. `0 <= start < end <= 56.1251875`, 유한한 시간값, 알려진 speaker ID, 동일 ID의 중복 라벨, 세션 ID와 타임베이스 일치를 확인한다. 다화자에서는 서로 다른 ID의 겹침을 오류로 삭제하면 안 된다. RTTM 형식 예시는 아래와 같으며 **실제 정답 라벨이 아니다.** 네 번째 값은 시작 시각, 다섯 번째는 종료 시각이 아니라 길이다.

```text
SPEAKER 20261019_103004 1 7.200 1.350 <NA> <NA> SPEAKER_00 <NA> <NA>
```

정답과 자동 결과의 평가는 [dscore](https://github.com/nryant/dscore) 또는 [pyannote.metrics](https://pyannote.github.io/pyannote-metrics/reference.html)를 이용한다. DER의 miss/false alarm/confusion을 각각 확인하고, 평가 구간 UEM, overlap 포함 여부, collar를 함께 기록한다. 기본 보고는 `collar=0`, overlap 포함으로 두고, 허용 경계를 둔 부가 결과는 따로 제시할 수 있다.

자동화와 이중 검수를 하더라도 의미·신원·경계까지 **오류 0이라고 보장하는 방법은 없다.** 애매한 구간은 강제로 확정하지 않고 review 상태를 남긴다. 이번에는 화자 수를 사용자가 알고 있으므로, 모델의 ID 분할보다 그 사실을 우선한다. 다음 다화자 녹음에는 동기화한 개인 마이크·영상·좌석 기록을 추가하면 검수 근거를 강화할 수 있다. 개인 마이크에도 누설과 지연이 있으므로 자동으로 깨끗한 separation 타깃이 되는 것은 아니다.

**3. 공개 구현을 확인한 뒤 작성한 공간 분석 스크립트**

[uma_spatial.py](uma_spatial.py)는 **pyroomacoustics 0.10.1의 `pra.doa.SRP`를 직접 호출**한다. 임의의 DOA 구현으로 대체하지 않았다. GCC-PHAT 도달시간 차이와 coherence는 교차 스펙트럼으로 계산하는 보조 진단이며, 독립적인 합성 신호로 부호와 물리적 범위를 검증했다. [SRP 공개 소스](https://github.com/LCAV/pyroomacoustics/blob/master/pyroomacoustics/doa/srp.py), [공식 API](https://pyroomacoustics.readthedocs.io/en/pypi-release/pyroomacoustics.doa.srp.html)

좌표는 Acoular의 수정된 [minidsp_uma-16.xml](https://github.com/acoular/acoular/blob/master/acoular/xml/minidsp_uma-16.xml)을 사용한다. 마이크 간 인접 간격은 42 mm이고 채널 번호는 단순 행 우선 4×4 순서가 아니다. 이 저장소에는 과거 x좌표 반전 수정 이력이 있으므로 예전 XML을 혼용하면 좌우가 바뀔 수 있다. [좌표 관련 issue 63](https://github.com/acoular/acoular/issues/63)

검토한 소스 스냅샷과 라이선스는 `references/`에 보관했다. Acoular commit은 `57b67c0c5b593a1138feae4e1a294568624b6c72`, pyroomacoustics 검토 commit은 `ff7d61f219e4eb41489963c4bb5f57bea5bc2c69`다. 검토한 `srp.py`는 설치된 0.10.1 모듈과 byte 단위로 일치한다. 확인값은 [installed-source.json](references/installed-source.json)에 있다. 원래 프로젝트는 각각 해당 폴더에 보관한 라이선스를 따른다.

설치는 다음과 같다. Python 3.10 이상을 사용한다. 현재 작업 환경에는 `.venv/bin/python`이 준비되어 있으며, 기존 `spatialnet` 환경의 과학계산 패키지를 읽는 venv에 pyroomacoustics를 추가했다. 기존 conda 환경 자체에는 설치하지 않았다. 다른 시스템에서는 아래처럼 독립 환경을 만들면 된다.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

재실행은 아래 명령으로 한다. 결과 폴더는 새 이름 또는 빈 폴더여야 한다.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python uma_spatial.py \
  /home/yereum/MeetingRecordings_yereum/recordings/20261019_103004/multi-array \
  --verify-raw /home/yereum/MeetingRecordings_yereum/recordings/20261019_103004/raw/20261019_103004_raw_16ch_16000Hz_PCM32.wav \
  --context-json recording_context.json \
  --output outputs/reanalysis \
  --export-gain-db 25
```

입력 디렉터리 대신 16채널 WAV 경로를 직접 넣어도 된다. `--start 5 --duration 10`으로 일부만 분석할 수 있다. 이때 CSV 시간은 원본 녹음의 절대 시각이며, 청취본 증폭 출력은 전체 녹음에서만 허용한다. 채널 누락·중복·길이·샘플레이트 불일치나 클리핑 이득을 발견하면 중단한다. 길이가 다르다고 임의로 자르거나 리샘플링하지 않는다.

| 출력 | 내용 |
|---|---|
| [spatial_overview.png](outputs/20261019_103004_vertical/spatial_overview.png) | 채널 배치, RMS, 시간-방위각/고도 SRP, 주요 쌍 TDOA |
| [directions.csv](outputs/20261019_103004_vertical/directions.csv) | 구간, 방향 후보, 보드 정면축과의 각도, 에너지·prominence 조건 |
| [pair_features.csv](outputs/20261019_103004_vertical/pair_features.csv) | 120쌍 각각의 GCC-PHAT 지연, 물리적 상한, coherence |
| [spatial_features.npz](outputs/20261019_103004_vertical/spatial_features.npz) | 전체 방향 격자 SRP, TDOA, coherence, 좌표·시간·frequency bins |
| [channel_levels.csv](outputs/20261019_103004_vertical/channel_levels.csv) | 채널별 레벨, clipping, RMS 분위수 |
| [summary.json](outputs/20261019_103004_vertical/summary.json) | 설정, 패키지 버전, 입력 해시, 검증·증폭 이력, 녹음 조건 |

기본 분석은 0.5초 창/0.25초 간격, FFT 512, 300~3500 Hz, 방위각 5°/고도 15° 격자, 음속 343 m/s다. 이 각도 간격은 **탐색 격자 간격이며 정확도 보장이 아니다.** 42 mm 인접 간격의 `c/(2d)`는 약 4.08 kHz라 상한을 그보다 낮게 택했다. 긴 마이크 쌍은 더 낮은 주파수에서도 개별 지연 모호성이 있고, 잔향과 공간 aliasing을 완전히 제거하는 설정은 아니다.

에너지가 큰 구간에서 방향 후보를 제시하되, 음성인지 판단하지는 않는다. 사용한 gate는 300~3500 Hz RMS의 p20 + 6 dB로 이번 녹음에서는 −75.978 dBFS다. 224개 분석 창 중 85개가 통과했다. 창은 서로 겹치므로 `85×0.5초`를 음성 길이로 계산하면 안 된다. 방향 score와 prominence는 확률이나 교정된 confidence가 아니다.

GCC 지연은 `t_i - t_j`다. 양수이면 채널 i에 더 늦게 도착한다. 8배 보간 격자는 16 kHz에서 7.8125 μs지만 추정 정확도가 그 값이라는 뜻은 아니다. 모든 지연은 `||r_i-r_j||/c` 안에서 탐색한다. 경계 안의 최대값이 항상 직접음 지연인 것도 아니다.

**이번 수직 설치에서 그래프를 읽는 방법**

보드 평면을 XY, 보드 법선축을 Z로 둔다. 그래프의 azimuth는 XY 평면에서 +X를 기준으로 한 각도이므로 **방의 좌우 수평 방위각이 아니다.** 보드의 회전과 USB 방향이 확인되지 않아 +X/+Y를 방의 오른쪽/위쪽으로 확정하지 않았다.

`abs_elevation_candidate_deg`는 보드 평면에서 떨어진 각도다. 90°이면 보드 정면 또는 뒷면의 법선축이고 0°이면 보드와 나란한 방향이다. CSV의 `off_axis_from_array_normal_deg = 90 - abs_elevation`는 법선축에서 벗어난 정도를 나타낸다. 완전 정면에서는 azimuth가 정의되지 않고, 정면에 가까울수록 작은 잡음에도 azimuth가 크게 바뀔 수 있다. 코드에서는 고도 80° 이상 후보를 방위각 점으로 표시하지 않지만, 75° 근처도 주의해서 해석한다.

| 시간대 | 에너지 gate를 통과한 창의 결과 | 가능한 해석과 한계 |
|---|---|---|
| 5~15초 | 22개 창, 보드 기준 azimuth 45~50°, 고도 절댓값 약 30° | 법선축에서 약 60° 떨어진 방향 후보. 해당 거리나 방의 좌우 위치는 미확정 |
| 15~25초 | 22개 창, azimuth 305~320°, 고도 60~75° | 법선축에서 15~30°. 앞 구간과 방향 구조가 다름 |
| 25~35초 | 20개 창, azimuth 215~315°, 고도 75° | 법선축 근처의 azimuth 변동. 이동·반사·추정 불확실성을 함께 고려 |
| 35~55초 | 간헐적인 유효 창, 주로 azimuth 285~320° | 단일 화자의 이동·발화 강도 변화 조건에서 해석; 추가 화자로 세지 않음 |

이 표는 위 설정의 공간 추정치다. 실제 동선·거리와 일치하는지 검증한 결과가 아니다. 30 cm는 어레이 지름 약 17.8 cm에 비해 가깝다. 3.5 kHz에서 `2D²/λ`로 계산한 원거리 경계의 대략값은 0.65 m이므로 **30 cm 구간에는 far-field 근사 오차가 특히 가능**하다. 방향만을 표시하고, 거리 0.3/1/2/3 m를 자동 복원했다고 주장하지 않는다.

또한 모든 마이크가 같은 평면에 있으므로 동일한 XY에 대해 +Z/-Z 위치의 지연이 같다. 테이블을 돌아 보드 뒤로 이동한 구간은 앞면 방향처럼 보일 수 있다. 절댓값 고도 표시로 이 모호성을 남겼다. 물리적 채널 매핑은 보드의 MIC 번호와 실제 USB 채널을 알려진 위치의 음원으로 확인해야 하며, 합성 테스트가 그 하드웨어 확인을 대신하지는 않는다.

검증 명령:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest -v test_uma_spatial.py
```

[test_uma_spatial.py](test_uma_spatial.py)의 6개 테스트가 통과했다. 알려진 세 방향의 시간영역 합성 신호 복원, 공통 이득 불변성, TDOA 부호·물리 범위, 평면 앞뒤 모호성, 0 신호, 파일 순서·길이 오류, 증폭 저장·클리핑 거부를 확인한다. 별도로 실제 56.125초·16채널 전체 실행과 raw/mono 일치를 확인했다. 실제 녹음의 DOA 정답 정확도나 diarization 성능 측정은 포함하지 않는다.

**4. 참고할 GitHub 저장소**

| 저장소 | 확인된 용도와 선택 판단 |
|---|---|
| [LCAV/pyroomacoustics](https://github.com/LCAV/pyroomacoustics) | DOA·SRP-PHAT·MUSIC·음향 시뮬레이션. 이번 스크립트의 분석 엔진 |
| [acoular/acoular](https://github.com/acoular/acoular) | beamforming·음원 지도와 UMA16 좌표 XML. 이번 좌표의 출처 |
| [acoular/spectacoular](https://github.com/acoular/spectacoular) | Acoular 기반 브라우저 GUI. 음향 카메라 확장 시 검토 |
| [rabeaifeanyi/acoustic-camera](https://github.com/rabeaifeanyi/acoustic-camera) | miniDSP 공식 응용 문서가 소개한 UMA16 사례. 현재 README는 유지보수하지 않는 시험 구현이라고 명시하고 Spectacoular를 안내하므로 그대로 주력 도구로 선택하지 않음 |
| [kev-m/minidsp-uma16-camera](https://github.com/kev-m/minidsp-uma16-camera) | UMA16v2의 live/batched Acoular 음향 카메라 예제. 기능 참고용; 이번 환경에서 실행 검증한 저장소는 아님 |
| [introlab/odas](https://github.com/introlab/odas) | 범용 음원 위치·추적·분리 시스템. UMA16용 채널 순서와 장치 설정을 별도로 검증해야 함 |
| [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio) | 화자 diarization 초안 생성. 공간 추적과 화자 ID를 구분해서 사용 |
| [nryant/dscore](https://github.com/nryant/dscore) | RTTM 및 diarization 평가 도구 |

miniDSP의 [UMA16 + Acoular 응용 문서](https://www.minidsp.com/applications/usb-mic-array/acoustic-camera-uma16)는 공개 예제의 beamforming 모드를 설명하고, 해당 예제의 딥러닝 모드에는 누락 코드가 있다고 명시한다. 공개 저장소가 존재한다는 사실과 현재 재현 가능성·유지보수 상태를 구분해 선정했다.

## 마이크 부분집합 실험—사진의 번호 기준

사용자가 제공한 2026-10-19 13:30 사진의 번호를 그대로 사용한다. 좌우나 상하를 바꿔 읽지 않는다.

```text
사진 위쪽
  8    7   10    9
  6    5   12   11
  4    3   14   13
  2    1   16   15
사진 아래쪽 (검은 받침 방향)
```

번호는 물리 마이크/녹음 채널의 **1부터 시작하는 번호**다. QasHctl에서는 `Mic Capture Switch`의 **0번 열**에서 `Ch. (번호−1)`을 조절한다. 예를 들어 사진의 15번은 `Ch. 14`다. **1번 열은 마스터**이고 채널 번호가 아니다. 공간 실험을 시작하기 전 한 번은 각 위치 가까이에서 소리를 내어 PCB 번호와 녹음 채널 대응을 확인하는 것이 좋다. 이번 소프트웨어 시험은 ON/OFF와 파일 번호의 대응을 확인했으며, 센서마다 근접 음원을 놓는 물리적 매핑 시험은 수행하지 않았다.

배치의 기본 간격 42 mm는 [miniDSP 매뉴얼 7쪽](https://www.minidsp.com/images/documents/UMA16%20User%20Manual.pdf)을 따른다. 아래 추천은 이 기하 구조와 배열 신호처리 원리에서 도출한 **실험 설계 제안**이며, 현재 녹음으로 측정한 성능 순위나 제조사 권장 프리셋은 아니다.

[전체 배치 그림 PNG](figures/array_presets.png) · [PDF](figures/array_presets.pdf) · [번호·좌표·프리셋 JSON](array_presets.json) · [그림 생성 코드](plot_array_presets.py)

그림에서 파란색만 켠다. 그림은 사진의 오른쪽을 +x, 위쪽을 +y로 삼는다. 기존 `uma_spatial.py`의 Acoular 좌표와는 **x축 부호가 반대**다. 이전 SRP 결과의 각도를 이 그림의 좌우 방향으로 그대로 읽으면 안 된다. 어레이를 방에 설치한 회전과 위치도 따로 정해야 한다. 비교 대상 좌표는 [Acoular의 공개 UMA-16 좌표](https://github.com/acoular/acoular/blob/master/acoular/xml/minidsp_uma-16.xml)다.

| 프리셋 | 켤 번호 | 구조 및 유의미한 비교 |
|---|---|---|
| 중앙 정사각형 4개 | **3, 5, 12, 14** | 한 변 42 mm, 최대 간격 59.4 mm. 가까운 마이크들의 짧은 지연과 작은 배열 크기를 시험. 바깥 모서리 4개와 비교하면 개수는 같고 간격만 3배가 된다. |
| 바깥 네 모서리 4개 | **2, 8, 9, 15** | 한 변 126 mm, 최대 간격 178.2 mm. 마이크 4개로 넓은 배열을 만들었을 때의 방향 분해능과 공간적 모호성을 동시에 시험. 항상 최선이라는 뜻은 아니다. |
| 가로 일렬 4개 | **3, 4, 13, 14** | 사진 순서로 4→3→14→13, 간격 42 mm, 길이 126 mm. 한 축의 지연 정보만 있는 배열과 2차원 배치를 비교. 수직 설치라면 좌우로 움직이는 음원에 대한 정보가 생긴다. |
| 세로 일렬 4개 | **1, 3, 5, 7** | 간격 42 mm, 길이 126 mm. 수직 설치 시 주로 높이 방향 변화에 민감. 같은 높이의 좌우 화자를 구분할 때 가로 배열과 차이가 나는지 시험하는 대조군. 수평 설치에서는 책상 평면의 다른 축이 된다. |
| 모서리 + 중앙 8개 | **2, 3, 5, 8, 9, 12, 14, 15** | 바깥 모서리 4개에 중앙 4개 추가. 최대 간격을 178.2 mm로 유지하면서 짧은 간격·중간 간격의 정보를 추가하는 효과를 비교. |
| 원주형 8개 | **1, 4, 6, 7, 10, 11, 13, 16** | 중심에서 모두 약 66.4 mm 떨어진 점들. 각도 간격은 균일하지 않으므로 균일 원형 배열(UCA)은 아니다. 여러 방위에서의 편향과 8채널 처리 비용을 비교할 후보. |
| 위·아래 두 줄 8개 | **1, 2, 7, 8, 9, 10, 15, 16** | 가로 간격 42 mm, 두 행 간격 126 mm. 가로와 세로의 공간 샘플링 밀도가 다른 2×4 배열. 특정 축의 성능이 달라지는지 시험. |
| 바깥 테두리 12개 | **1, 2, 4, 6, 7, 8, 9, 10, 11, 13, 15, 16** | 중앙 3,5,12,14만 제외. 전체 16개와 같은 최대 간격을 유지하며 중앙 마이크들의 추가 기여를 평가. |
| 전체 16개 | **1~16 전체** | 기본 성능·정보량·계산량의 기준. 다른 모든 프리셋을 같은 녹음에서 잘라 비교할 수 있다. |

추가로 **3번 단독**을 단일 마이크 기준으로, **3·14번(42 mm)**과 **4·13번(126 mm)**을 2개 마이크 간격 비교로 사용할 수 있다. 두 마이크 쌍은 사진의 같은 가로줄에 있고 중심도 같다. 단일 마이크에는 채널 간 시간차가 없고, 두 마이크의 지연 하나만으로 일반적인 3차원 방향을 유일하게 결정할 수는 없다. 일렬 배열도 같은 축 방향 성분을 가진 여러 방향을 구분하기 어렵다.

**먼저 실행할 비교 세 가지**

1. **중앙 4개 ↔ 모서리 4개:** 같은 개수·정사각형 형태, 서로 다른 간격. 배열 크기가 주는 이점과 긴 간격이 만드는 모호성의 균형을 본다.
2. **모서리 4개 → 모서리+중앙 8개 → 전체 16개:** 같은 최대 간격을 유지하는 포함 관계. 센서와 공간 샘플링 위치를 추가했을 때 성능이 얼마나 좋아지는지, 처리 비용은 얼마나 늘어나는지 본다. 순수하게 개수만 바뀌는 비교라고 해석하면 안 된다.
3. **가로 4개 ↔ 중앙 4개 ↔ 세로 4개:** 선형/평면 배치와 축 방향 차이를 본다. 선형 배열은 길이도 달라지므로 1번의 간격 비교와 함께 해석한다. 수직 설치·같은 높이의 좌우 화자 조건에서는 세로 일렬을 대조군으로 쓰기 좋다.

**마이크 간격이 넓을수록 무조건 좋은 것은 아니다**

원거리 음원의 채널 간 지연은 대략 `τᵢⱼ = −(rᵢ−rⱼ)·u / c`다. `u`는 어레이에서 음원 쪽으로 향하는 단위 벡터이며, 지연의 부호는 이 정의와 도착 시각 차이 `tᵢ−tⱼ`에 따른다. 긴 간격은 같은 방향 변화에 대해 더 큰 지연 차이를 만들어 유리할 수 있지만, 협대역 위상은 주기적이므로 서로 다른 방향이 비슷한 위상 패턴을 만들 수 있다.

평면파·균일 간격·전체 방향 탐색의 보수적 기준 `d ≤ λ/2`, 즉 `f ≤ c/(2d)`에 `c=343 m/s`를 대입하면 다음과 같다.

- 42 mm: 약 **4.08 kHz**.
- 126 mm: 약 **1.36 kHz**.

따라서 바깥 네 모서리만 쓰는 126 mm 간격 배열에서는 음성의 높은 주파수에서 거짓 방향 봉우리(grating lobe)가 생기기 쉬워진다. 이 수치는 **녹음 가능한 최고 주파수**가 아니며, 그 이상에서 광대역 DOA나 음성 분리가 항상 실패한다는 경계도 아니다. 여러 주파수·불균일 간격·짧은 간격의 추가 관측이 모호성 해소에 도움을 줄 수 있다. 전체 배열의 42 mm 기준도 모든 긴 마이크 쌍의 위상이 개별적으로 모호하지 않다는 뜻은 아니다. 공간적 샘플링과 grating lobe 근거: [MathWorks 공식 설명](https://www.mathworks.com/help/phased/ref/plotgratinglobediagram.html).

모든 프리셋은 같은 평면 위에 있으므로, 이상적인 동일 무지향성 마이크와 직접음 모델에서는 **평면 앞뒤의 대칭 방향 모호성**을 공유한다. 마이크를 16개로 늘리는 것만으로 이 모호성이 사라지지는 않는다. 테이블 주변 회의라면 가운데에 수평으로 두고 수음 구멍이 위를 향하게 하여 음원이 주로 윗반공간에 있다는 조건을 활용하는 것이 출발점이다. 사진처럼 수직으로 설치할 때는 주로 전면에 있는 화자를 대상으로 한다.

**공정한 실험 절차**

- 가장 먼저 **16개를 모두 켜고 한 번 녹음한 뒤**, 위 번호의 채널만 입력으로 선택하여 비교한다. 사람에게 매번 다시 말하게 하면 목소리 크기·타이밍·위치가 달라져 배열 차이와 섞인다. 하드웨어 음소거 상태의 실제 운용 시험은 별도로 수행할 수 있다.
- 한 명이 정해진 위치에서 발화하는 조건으로 DOA 오차·방향 추정 흔들림·미검출 비율을 본다. 1,2,3 m, 여러 각도를 라벨로 남기고 한 번에 한 조건만 바꾼다. 30 cm 조건은 근거리 별도 실험으로 분리한다.
- 분리 실험에는 **서로 다른 위치의 두 명 또는 두 스피커**가 필요하다. 한 스피커에서 이미 섞인 두 음성을 틀면 두 음원의 공간 경로가 같아서 이 목적의 검증이 되지 않는다. 각도 차이 15°,30°,60°,90° 등은 시험 조건의 예이며 성능 보장 수치가 아니다.
- 분리 성능을 수치화하려면 정답 신호와 시간 정렬·참조 채널·잔향 포함 여부를 먼저 정의한다. 분리 결과의 크기가 커졌다는 것만으로 개선이라고 판단하지 않는다. 정답이 있을 때 SI-SDR 개선량 등의 품질 지표와 실행 시간을 함께 비교한다.
- 입력 마이크의 좌표는 실제 선택 번호의 열만 사용하고, raw의 음소거 채널은 알고리즘에서 제외한다. 입력 채널별로 서로 다른 정규화·AGC를 적용하지 않는다. 미리 학습된 모델은 요구하는 채널 수와 기하 구조를 확인한다.

현재 `uma_spatial.py`는 **16개 전체를 전제로 한 진단 도구**다. 이번 수정은 `uma-16-ubuntu` 녹음기의 부분 채널 저장·검증을 구현한 것이며, 기존 공간 분석기를 임의 채널 수로 일반화한 것은 아니다. 일부만 켠 세션을 그대로 넣어 공간 성능을 판단하면 안 된다. 부분집합 분석에는 선택 신호와 같은 순서의 좌표를 사용하는 처리가 필요하다. 공개 API에서도 위치 행렬과 다채널 STFT 입력을 함께 전달한다. [pyroomacoustics DOA API](https://pyroomacoustics.readthedocs.io/en/stable/pyroomacoustics.doa.doa.html)

**녹음기 변경과 실제 확인**

기존 `uma-16-ubuntu`는 하나라도 음소거되면 녹음을 거부했고, 파일 분리와 검증도 모노 16개를 강제했다. 이제 시작 시 ALSA 스위치를 읽어 `active_channels`를 고정하고, raw 16채널은 그대로 저장하면서 켜진 채널만 원래 번호의 모노 파일로 저장한다. 마스터 ON, 활성 입력·마스터 0 dB 조건은 유지한다. `arrstart`, `arrstatus`, `arrstop` 출력과 `verify`, 기본 재생 채널도 함께 수정했다.

실제 QasHctl에서 CH02·CH04만 켜진 상태를 변경하지 않고 2.1259375초 녹음했다. raw 1개 + 모노 2개가 생성됐고, 34,015개 프레임의 해당 샘플이 모두 일치했다. 음소거된 raw 14채널은 전 구간 0이었다. 자동 테스트 35개가 통과했다. 시험 결과: [검증 JSON](../uma-16-ubuntu/.uma16/validation_20261019/validation_result.json). 사용법과 설정 변경 감지의 범위: [녹음기 README](../uma-16-ubuntu/README.md).
