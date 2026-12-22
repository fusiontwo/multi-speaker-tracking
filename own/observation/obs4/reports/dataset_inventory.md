# OBS4 로컬 데이터 감사

`~/miniconda3/envs/own/bin/python data/inventory.py` 로 obs4에서 재현한다. [상세 JSON](../data/inventory.json)은 경로, 확장자별 개수, 녹음 단위 길이·주석 ID·오류·누락을 보존한다. 아래 표는 스캔 당시 스냅숏이다. 분석 루트 내 일반 파일 수에는 메타데이터·복제본이 포함되며 외부 보충 파일은 각 원래 루트에만 귀속된다. 사용 시간은 대표 신호 또는 명시한 동기 채널 묶음의 길이 합이다. 평가 포함 시간은 별도 split 기준이다.

- 모든 표본 WAV/FLAC은 헤더와 중간 최대 320 sample을 디코딩했다. 동일 sample rate와 길이를 개별 마이크 묶음에서 확인했다. 단일 파일의 동시 기록 또는 동일한 길이만으로 장비 간 clock 동기와 위상 일치는 보장하지 않는다. 전체 파일의 오디오 무결성 검사를 대신하지 않는다. SPH·WV 검증 범위는 아래 별도 표시했다.
- 중첩률은 동일 ID의 겹치는 구간을 합친 뒤 서로 다른 ID가 둘 이상인 시간을 전체 길이로 나눈 백분율이다. 주석 단위가 달라 데이터셋 간 우열 비교에 부적합하다. ID는 표에 사용한 주석의 서로 다른 문자열 수다. 재사용 alias, 로컬 슬롯, 동일 팀의 연속 세션은 독립 인원·표본으로 해석하지 않는다. N/A는 미측정 또는 해당 없음이다.
- 노출 이력은 `own/proposal/reports/overnight/20261203T233924KST/DATASET_AND_PROTOCOL.md`, `own/proposal/figures/overnight/20261204_systems_revision/code/transport_capacity.py`, obs3 manifest, baseline ledger 및 기존 모델 outputs를 확인했다. AMI·AliMeeting·AISHELL-4·ICSI·NOTSOFAR·LOCATA는 과거 분석 이력이 있다. OBS4 학습에서 제외해도 완전 미관측을 뜻하지 않는다. 백본 사전학습도 별도로 고려한다.

|데이터|전체 파일|녹음 또는 항목|시간 h|Hz|ch|주석 ID|중첩 %|경고 수|절대경로|
|---|---:|---:|---:|---|---|---:|---:|---:|---|
|LS train-clean-100|29124|28539|100.5909|16000|1|251|N/A|0|`/home/yereum/speech-official-XyMSS1/data/librispeech-spatex-train/LibriSpeech/train-clean-100`|
|LS dev-clean|2800|2703|5.3878|16000|1|40|N/A|0|`/home/yereum/speech-official-XyMSS1/data/librispeech-spatex-train/LibriSpeech/dev-clean`|
|LS test-clean|2707|2620|5.4035|16000|1|40|N/A|0|`/home/yereum/speech-official-XyMSS1/data/libri-verified/LibriSpeech/test-clean`|
|ICSI|2063|75|71.6865|16000|1|60|19.08|4|`/home/yereum/proj/multi-speaker/ICSI`|
|AliMeeting|20|20|10.7765|16000|8|60|13.35|0|`/home/yereum/speech-official-XyMSS1/data/alimeeting-far-8ch`|
|AISHELL4|60|20|12.7253|16000|8|12|4.48|0|`/home/yereum/speech-official-XyMSS1/data/aishell4/test`|
|AMI SDM|33|16|9.0623|16000|1|16|16.19|0|`/home/yereum/speech-official-XyMSS1/data/ami`|
|AMI ES2004a|20|1|0.2915|16000|16|4|17.5|0|`/home/yereum/proj/multi-speaker/ami-test-data/amicorpus/ES2004a`|
|AMI ES2008a|20|1|0.2898|16000|16|4|5.73|0|`/home/yereum/proj/multi-speaker/practice/datasets/ami_meeting_corpus/amicorpus/ES2008a`|
|LibriCSS|6756|60|10.0974|16000|7|40|9.65|0|`/home/yereum/proj/multi-speaker/practice/datasets/libri_css/exp/data-orig/for_release`|
|NOTSOFAR train_set|153|19|1.9606|16000|7|9|19.89|0|`/home/yereum/proj/multi-speaker/own/proposal/data/supplement/train_set`|
|NOTSOFAR dev_set|72|4|0.4051|16000|7|10|7.9|0|`/home/yereum/proj/multi-speaker/own/proposal/data/supplement/dev_set`|
|NOTSOFAR eval_set|4509|129|13.3366|16000|7|12|28.12|0|`/home/yereum/proj/multi-speaker/own/data/notsofar/raw/benchmark-datasets/eval_set`|
|RealMAN val|11985|363|0.2854|48000|32|2|N/A|0|`/home/yereum/proj/multi-speaker/own/acoustic-spatial-linguistic​/data/RealMAN/val`|
|RealMAN test|10764|326|0.5944|48000|32|2|N/A|0|`/home/yereum/proj/multi-speaker/own/acoustic-spatial-linguistic​/data/RealMAN/test`|
|LOCATA dev|60|5|0.0076|48000|12|N/A|22.82|0|`/home/yereum/speech-official-XyMSS1/data/locata/dev`|
|LOCATA eval|364|26|0.0469|48000|12|N/A|27.91|0|`/home/yereum/speech-official-XyMSS1/data/locata/eval`|
|WOLF|334|14|8.7671|48000|8|N/A|N/A|0|`/home/yereum/proj/multi-speaker/wolf-dataset`|
|RSL2019|80|80|2.4377|48000|6|N/A|N/A|0|`/home/yereum/speech-official-XyMSS1/data/public-audio-cache/rsl2019`|
|SPATEX|14021|3500|1.9444|8000|2, 3, 4, 5, 6, 7, 8, 9, 10|N/A|N/A|0|`/home/yereum/speech-official-XyMSS1/data/spatex-official-testsets-e644e84`|
|VoxConverse|232|232|43.5361|16000|1|N/A|N/A|0|`/home/yereum/speech-official-XyMSS1/data/public-audio-cache/voxconverse`|
|AVA-AVD|383|0|0.0|N/A|N/A|N/A|N/A|108|`/home/yereum/speech-official-XyMSS1/data/ava-avd`|
|MSDWild|493|490|9.8524|16000|1|N/A|N/A|0|`/home/yereum/baseline-backup-20261125-zHoBz4/snapshot/data_external/msdwild_few_val`|
|RAMC|488|43|20.644|16000|1|N/A|N/A|0|`/home/yereum/baseline-backup-20261125-zHoBz4/snapshot/data_external/magicdata_ramc`|
|ArrayDPS|2187|18|0.0264|8000|8|N/A|N/A|0|`/home/yereum/speech-official-XyMSS1/data/arraydps`|
|MIRD|81|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/speech-official-XyMSS1/data/mird`|
|CHiME6|47|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/proj/multi-speaker/practice/datasets/chime-6`|
|N01_2026-11-25|217|8|6.0|16000|16|9|15.15|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N01_2026-11-25`|
|N02_2026-12-02|9|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N02_2026-12-02`|
|N02_2026-12-03|5|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N02_2026-12-03`|
|N03_2026-12-04|5|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N03_2026-12-04`|
|N04_2026-12-05|5|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N04_2026-12-05`|
|N05_2026-12-06|5|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N05_2026-12-06`|
|N06_2026-12-07|5|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N06_2026-12-07`|
|N07_2026-12-08|225|2|1.0|16000|16|10|31.13|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N07_2026-12-08`|
|N08_2026-12-09|201|8|6.0|16000|16|8|13.64|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N08_2026-12-09`|
|N09_2026-12-10|117|4|3.0|16000|16|8|24.85|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N09_2026-12-10`|
|N10_2026-12-11|57|2|1.5|16000|16|9|17.42|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N10_2026-12-11`|
|N11_2026-12-12|189|2|1.0|16000|16|10|40.1|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N11_2026-12-12`|
|N12_2026-12-13|200|8|6.0|16000|16|8|13.42|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N12_2026-12-13`|
|N13_2026-12-14|16|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N13_2026-12-14`|
|N14_2026-12-15|16|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/proj/multi-speaker/uma16-data-gen/data/N14_2026-12-15`|
|AVA excerpts|109|54|4.5|16000|1|N/A|N/A|0|`/home/yereum/speech-official-XyMSS1/data/ava-avd/benchmark-excerpts`|
|LibriMix recipes|85|0|0.0|N/A|N/A|N/A|N/A|0|`/home/yereum/speech-official-XyMSS1/data/manifests-diar`|

## 활용 조건

- **LibriSpeech / LibriMix / LibriCSS**. 3개 clean split의 전사 행 수가 각각 파일 수와 일치한다. 개별 음성 파일은 합성용이다. 원래 위치·RIR·RTTM은 없다. LibriMix clean 2/3인 recipe는 각 3,000개에서 원본 경로가 모두 존재한다. both 조건은 WHAM 참조가 끊겨 그대로 재현 불가하다. LibriCSS는 10개 session × 6개 조건이고 60개 독립 회의가 아니다. meeting_info.txt의 원 발화 ID 2,195개가 모두 test-clean에 존재한다. 중복 평가 표본으로 합치지 않는다. session 0 dev, 나머지 test는 프로젝트 설정이다. raw_recording과 clean/each_spk가 있으며 clean을 마이크별 source image로 취급하지 않는다. 기존 own/data/libricss/raw 대신 표의 원본 사용.
- **ICSI**. 75개 대화의 interaction WAV, 대응 MRT Segment의 참가자 표기 전체를 사용했다. 비언어 구간 포함 가능하다. `annotations/ICSI_original_transcripts.zip`의 채널 ID 대응을 사용해야 한다. 922개 별도 SPH(회의당 9–15)의 헤더를 확인하고 Bmr031 chan0 일부를 sph2pipe로 디코딩했다. 기존 audio_verification_report.json은 922개 체크섬 성공을 기록한다. Bed002·Bed013·Bmr002·Bsr001은 채널 수와 MRT 선언이 다르고 Bmr001·Bmr002는 채널별 헤더 길이가 달라 다채널 투입 전 정합이 필요하다. 근접 마이크에 누화가 있어 분리 GT로 제한적이다. 좌석·마이크 종류가 절대 방향 정답은 아니다. 공식 분할 미적용. Bmr031 및 재생본 학습 제외.
- **AMI**. SDM·IHM mix test 세션 16개와 2×8 array 및 개별 headset을 갖춘 두 세션이 있다. ES2004a는 중복이다. `ami-test-data/amicorpus/ami_public_manual_1.6.2`의 segments와 corpusResources/meetings.xml을 사용했다. ID·발화 평가 가능하다. 정밀 방향 GT는 쓰지 않는다.
- **AliMeeting / AISHELL-4**. test WAV/FLAC 8채널과 RTTM을 연결했다. AliMeeting TextGrid와 near/far는 `/home/yereum/speech-official-XyMSS1/data/alimeeting`, RTTM은 `/home/yereum/baseline-backup-20261125-zHoBz4/snapshot/data_external/alimeeting_test/alignment`에 있다. AISHELL4는 test/TextGrid 안에 두 형식 모두 있다. 각각 2–4명, 5–7명이다. 앞선 기본 모델 실행 이력이 있어 OBS4 내부 holdout만 가능하다. 8채널 interleaved 입력, 절대 DOA·무누화 image·RIR 검증 없음.
- **NOTSOFAR**. 별칭별 gt_transcription.json 사용. mc_plaza_0만 각 회의당 1회 집계했다. 보충 파일은 `/home/yereum/proj/multi-speaker/own/observation/obs3/assets/notsofar/benchmark-datasets`에 train 10개 회의, 70 WAV다. train 72개 중 53개, dev 36개 중 32개는 해당 배열 미확인이다. eval_full 129개는 모두 있다. 여러 기기·청취 방식과 28개 다운로드 잔여 .incomplete를 별도 회의로 집계하지 않는다. 중앙+반경 42.5 mm 원형 6개는 기존 proposal/data/README.md의 잠정 좌표다. 방향 GT는 없다. 주석 alias만으로 분할 독립성 보장 불가하다.
- **LOCATA / RealMAN / RSL2019**. LOCATA dev/eval task1·2 benchmark2에 위치·소스별 VAD·독립 소스가 있다. 실제 array VAD 길이를 확인했다. task3 일부, dicit 및 `practice/datasets/locata/dev.zip`은 중복 가능해 제외했다. RealMAN은 val Gym/OfficeRoom3 및 test Classroom2/LivingRoom2의 selected_manifest.json, geometry.json, 각 32채널과 dp_speech 참조가 있는 부분집합이다. 정지·이동 단일 소스 방향과 거리를 평가할 수 있다. RSL test 파일명에서 거리·각도·장애물 조건을 얻는다. 80개 조건은 독립 화자가 아니다. 모두 장기 ID 복구 단독 근거로 부적합하다.
- **UMA-16**. QC pass를 통과한 episode에서 모든 WV 헤더의 길이 합과 qc.json capture_frames를 대조하고 episode 첫 WV 일부를 ffmpeg로 디코딩했다. N01 A1의 추출본 16개 WAV는 모두 43,632,013 sample이다. N01은 같은 Bmr031 [180,2880)초를 8회 재생했다. 단일 대화의 1,091개 lexical segment에서 409.012초가 중첩된다. B 조건의 gains 역시 비어 있다. 프로그램 파일은 `/home/yereum/proj/multi-speaker/uma16-data-gen/data/programs/<source>/program.json`이다. qc의 sweep 방향·시작·drift는 사후 정합에 쓴다. playback FLAC은 마이크별 source image가 아니다. N07 wolf_1 및 N11 wolf_2는 에너지 VAD 의사 정답이며 각 2개만 pass, 유효 A/B 쌍 0이다. N08 Buw001, N09 Bmr028, N10 Bmr019, N12 Bmr007은 모두 N01과 참가자가 일부 겹친다. 재생 회차끼리 학습·평가 분할 불가. WOLF 원본은 14개 게임별 array1–8 묶음과 개인 마이크가 있으며 직접 주석 미검증이다.
- **기타**. SPATEX 공식 test 7조건에 혼합음, target 참조, 기하·각도 JSON이 있어 조건부 추출 진단에 적합하다. MIRD에 78 MAT가 있고 표본 impulse_response는 480000×8이다. ArrayDPS는 mix.wav 예시만 집계했다. VoxConverse·MSDWild·RAMC는 단일채널 보조 자료이며 독립성, RTTM 정합, 공간 GT는 미검증이다. AVA-AVD는 /dev/shm의 FLAC 링크가 끊겼으나 별도 benchmark-excerpts WAV는 재생된다. CHiME-6은 코드만, VoxCeleb는 recipe만 확인됐다. 이 표에 명시하지 않은 동기 검증·RIR·좌표·공식 분할·화자별 분리 정답은 모두 N/A로 둔다.

[독립 분할 검증](split_verification.md)에서 7개 분할의 원본 18,536개를 전체 디코딩했다. 특히 [AISHELL-4 논문 Table 1](https://sprateam-ustc.github.io/Publications/fu21b_interspeech.pdf)은 공식 평가 참가자 25명과 방 5개를 보고한다. 표의 12개 RTTM 문자열은 전역 화자 수로 사용할 수 없다.
