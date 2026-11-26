# 평가 원음의 배포 경로

NOTSOFAR-1은 DiariZen·DiCoW·Nemotron·Dixtral이 함께 사용하는 원음입니다. Microsoft 배포 커밋에서 Small과 Full의 파일 식별자를 각각 조회하고, 이 작업에 사용한 Small 파일과 현 장비의 Full 파일을 직접 읽었습니다. 겹치는 80개 회의의 단일 마이크 WAV 160개, 헤드셋 WAV 379개, 정답 전사 80개, 회의 메타데이터 80개가 각각 두 배포본에서 바이트 단위로 일치했습니다. 장치 목록 80개에는 Full에서 416개 항목이 추가되었으며, Small의 장치 설명 699개가 모두 그대로 있었습니다. DiCoW 평가에 사용한 Small의 회의·장치 조합은 160개입니다. [파일별 SHA-256과 장치 목록 대조](inputs/nsf-small-full-release.json) · [Microsoft 공식 배포본](https://huggingface.co/datasets/microsoft/NOTSOFAR/tree/ba8fd0f034ce185fe4d24f47e53b4b8194795f07/benchmark-datasets/eval_set)

| 조건 | 필요한 원본과 확인한 경로 |
|---|---|
| DIHARD III eval | 조직위는 대회 평가 라이선스로 제공하던 배포를 종료했습니다. LDC의 평가 배포본은 LDC2022S14입니다. 현재 작업 환경에서 이 배포본의 전체 평가 녹음과 접근 권한을 확인하지 못했습니다. [조직위 안내](https://dihardchallenge.github.io/dihard3/faq.html) · [LDC2022S14](https://catalog.ldc.upenn.edu/LDC2022S14) |
| DIHARD II eval | LS-EEND의 단일 채널 시험 194건에는 11개 출처 배포본 LDC2022S06과 SEEDLingS 배포본 LDC2022S07이 모두 필요합니다. Sheffield의 CHiME-5 음원은 별도 다채널 트랙에 해당합니다. [SEEDLingS 배포본](https://catalog.ldc.upenn.edu/LDC2022S07) [LDC2022S06](https://catalog.ldc.upenn.edu/LDC2022S06) |
| CALLHOME Part 2 | 다국어 전화 녹음은 2000 NIST Speaker Recognition Evaluation의 LDC2001S97을 사용합니다. 공개된 분할과 모델만으로 원음 추론을 실행할 수 없습니다. [LDC2001S97](https://catalog.ldc.upenn.edu/LDC2001S97) |
| REPERE phase 2 | ELRA는 녹음·영상·전사가 들어 있는 평가 패키지를 라이선스로 배포합니다. 현재 작업 환경에서 전체 phase 2 원음을 확인하지 못했습니다. [ELRA-E0044](https://catalogue.elra.info/en-us/repository/browse/ELRA-E0044/) |
| Ego4D dev | 원음 취득에는 Ego4D 데이터 이용 신청으로 제공되는 다운로드 자격 증명이 필요합니다. 이 환경에서 Ego4D용 AWS 프로필과 평가 원음을 확인하지 못했습니다. [공식 취득 절차](https://ego4d-data.org/docs/start-here/) |
| Dixtral Table 3 Mixer 6 CH4 | 저자의 설정은 `mixer6_ch4_cutset_eval.jsonl.gz`를 지정합니다. 분할에 대응하는 채널 4 원음·주석과 저자 manifest를 이 장비에서 확인하지 못했습니다. CHiME-8의 공개 평가 세션 목록과 배포 경로를 기록했습니다. [Dixtral 검증](inputs/dixtral-asr-protocol.json) · [LDC2025S07](https://catalog.ldc.upenn.edu/LDC2025S07) · [CHiME-8 취득 절차](https://www.chimechallenge.org/challenges/chime8/task1/data) |
| ArrayDPS SMS-WSJ | 공식 메타데이터의 평가 혼합음 1,332개는 WSJ0 `si_et_20` 발화 333개를 사용합니다. 원음, 관측 혼합음과 early/tail 대응 참조를 확인한 배포 경로별 결과를 별도 기록했습니다. [ArrayDPS 원음 조사](ARRAYDPS.md) |

AVA-AVD는 저자가 지정한 S3에서 시험 영상 18개를 모두 열어, 원음으로부터 54개 평가 클립을 생성했습니다. [데이터셋 배포자](https://github.com/zcxu-eric/AVA-AVD/tree/8e89732abf101a324b4e02bafbba33095a248335/dataset) · [실행 입력 및 해시](execution.tar.gz)

CALLHOME Part 2는 BUT 저자가 배포한 250개 ID를 Kaldi가 지정한 OpenSLR의 공식 SRE 정답과 결합했습니다. 14,965개 발화 구간에서 얻은 녹음별 화자 수가 공개 목록 250개 전부와 일치했습니다. 2·3·4·5·6화자 녹음 수는 각각 148·74·20·5·3입니다. TalkBank가 공개한 CALLHOME은 중국어·영어·독일어·일본어·스페인어의 별도 전화 코퍼스이며, 해당 목록만으로는 NIST 발췌 음원 250개의 동일성을 증명할 수 없습니다. [평가 ID·RTTM 및 SHA-256](inputs/callhome/origin.json) · [Kaldi 데이터 준비](https://github.com/kaldi-asr/kaldi/blob/master/egs/callhome_diarization/v1/local/make_callhome.sh) · [TalkBank 데이터 설명](https://talkbank.org/ca/access/CallHome/)

LS-EEND 논문 IV-A의 합성 시험은 화자 수별로 500개씩 총 4,000개입니다. 저자의 저장소에서 참조하는 EEND 생성기는 Switchboard-2, Switchboard Cellular, NIST SRE 배포 디렉터리를 입력으로 요구합니다. 연구진은 대학에서 구매했거나 회원으로 접근한 LDC 데이터를 사용했다고 밝혔습니다. 이 환경에 해당 발화와 저자 시험 혼합 목록이 없어 공식 예제 한 건만 확인했습니다. [논문 IV-A](https://arxiv.org/abs/2410.06670v2) · [원저자 데이터 준비 스크립트](https://github.com/hitachi-speech/EEND/blob/master/egs/callhome/v1/run_prepare_shared.sh) · [데이터 접근에 관한 저자 답변](https://github.com/Audio-WestlakeU/FS-EEND/issues/19#issuecomment-2676682849)

REPERE의 공식 pyannote 데이터 플러그인에서 Phase 2 시험 UEM과 화자별 MDTM 62건을 확보했습니다. 이전 pyannote 3.1 공개 점수표에는 61건이 있고 `BFMTV_BFMStory_2012-11-08_175800`이 빠져 있습니다. 61건의 평가 영역은 36,012.033초입니다. 한 방송에 같은 화자의 9.55초 구간이 두 번 기재돼 있습니다. 중복 한 건을 합친 뒤 녹음별 참조 시간 차이는 최대 0.015초였습니다. 최적 화자 대응으로 얻은 이전 모델 DER은 7.83808%로 공개 7.84%까지 반올림되지만 녹음별 차이는 최대 0.679%p입니다. Community-1의 전체 방송 원음과 최종 주석 버전은 여전히 필요합니다. [플러그인의 원본 주석](https://github.com/pyannote/pyannote-db-repere/tree/1db35fa124d05161e973760e70332bd55c0a5f24/REPERE/data/speaker) · [녹음별 검산](inputs/community-repere-ego4d-protocols.json)

Ego4D 공식 오디오 챌린지의 v1 validation 클립 50개 ID와 순서는 pyannote 논문 저자의 개발 점수표와 전부 일치했습니다. 필요한 입력은 이 50개 클립과 화자 정답 `v1/annotations/av_val.json`입니다. 데이터셋 배포자가 지정한 취득 명령은 `--datasets clips annotations`와 `--video_uid_file data_preparation/clips_val.txt`를 사용합니다. [공식 레시피와 분할](https://github.com/EGO4D/audio-visual/blob/da19e63569758186bacfca4f53d92b211f6e373a/diarization/audio-only/README.md) · [클립별 검증 기록](inputs/community-repere-ego4d-protocols.json)

DIHARD III의 정식 시험 259건 중 LDC가 예제로 배포한 DH_EVAL_0002의 49.31919초 원음, RTTM 31구간, SAD 13구간을 받았습니다. 정답 화자 시간 57.094초는 pyannote 3.1의 해당 녹음 공표값 57.09초와 반올림까지 같습니다. 남은 258개 원음·주석과 공식 full UEM은 미확보입니다. [LDC의 공개 예제](https://catalog.ldc.upenn.edu/LDC2022S14) · [입력 검증](inputs/dihard-public-recording.json) · [모델별 예제 실측](inputs/dihard-catalog-run-scores.json)
