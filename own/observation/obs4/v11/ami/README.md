# AMI Array1 평가 전 자료 동결

녹음 단위, AMI 전역 화자 ID, 경로, SHA-256을 OBS4의 data/splits, stress, ali, v9/configs의 train·dev·test와 대조했다. 충돌은 없었고 두 회의 간 전역 ID도 겹치지 않았다. 이 단계에서 모델 채점은 수행하지 않았다.

|회의|AMI 분할|PCM 샘플/채널|초|화자 수|단어 기준 구간|중첩 초|
|---|---|---:|---:|---:|---:|---:|
|ES2004a|test|16,789,675|1049.3546875|4|260|124.32|
|ES2008a|train|16,693,760|1043.36|4|168|28.93|

**해석 한계**. OBS4 학습 외부 자료로 비교 가능하다. ES2004a는 기존 SDM과 동일 회의이며 서버에 기존 평가 이력도 있다. 예로 ~/speech-official-XyMSS1/outputs/nemo-ami-headset-event-audit/ES2004a.Array1-01.npz가 있다. ES2008a는 [AMI-diarization-setup](https://github.com/BUTSpeechFIT/AMI-diarization-setup)의 공식 train 쪽에 속해 백본 사전 노출을 배제할 수 없다. 두 회의가 같은 Edinburgh 방을 공유한다. 두 회의를 나누어 보고하고 전체 미관측 검증이나 독립 방 2개로 주장하지 않는다. 데이터셋 간 사람의 동일성은 문자열만으로 검증할 수 없다.

**주석**. ami.json의 annot는 로컬 AMI-diarization-setup only_words RTTM이다. meetings.xml의 A–D 전역 ID와 수동 전사 1.6.2의 시간이 있는 단어를 대조했다. training.features.annotation과 같은 10 ms 중앙점 마스크에서 불일치 0개다. ES2008a의 시간 미지정 단어 2개는 복원하지 않았다. 단어 외 소리와 내부 침묵을 포함할 수 있는 segments.xml 사용 시 중첩률이 달라진다. 전체 UEM과 오디오 간 차이는 1샘플 미만이다. 메타데이터의 명목 duration 대신 실제 길이를 쓴다. 권장 기준은 회의별 일대일 ID 대응, collar 0, 전체 UEM, 중첩 포함이다. 개별 음량과 방향 GT는 제공하지 않는다.

**배열**. [AMI 공식 문서](https://groups.inf.ed.ac.uk/ami/corpus/meetingrooms.shtml)는 Edinburgh의 반경 10 cm 원형 배열을 설명한다. Array1-01부터 08까지 파일명 순서로 사용하고 반지름 0.10 m, 각도 45도 간격을 가정한다. 절대 방위, 물리적 순번과 위상 교정은 확인하지 않았다. 전 채널 16 kHz mono의 전체 디코딩 길이, RMS, 해시를 검증했다. 길이 일치만으로 시계 동기화를 보증할 수 없다. manifest의 frames는 채널당 PCM 샘플 수다.

obs4에서 아래 명령을 실행하면 기존 동결값과 일치해야 한다. integrity.json에 수치가 기록된다.

```bash
export THREADS=1
source env.sh
python v11/ami/prepare.py
sha256sum --check --quiet v11/ami/SHA256SUMS
```
