# 공식 성능 재현 및 불일치 감사

비교 기준은 2026-11-27 10:33 KST의 20개 PASS다. 해당 시각 직전의 평가표가 들어 있는 커밋은 `c4eab7192`다. 원 논문 PDF의 SHA-256, 공식 모델 카드의 Git blob, 저자가 공개한 그림의 수치 자료로 394개 지표 셀을 다시 읽었다. 등록값과 다른 숫자는 없었다. 149개 조건에는 논문에 없는 공식 릴리스 표의 값도 포함된다. MOSS Movies의 두 정답 버전은 같은 800개 녹음과 같은 논문 셀을 사용한다. SPATEX의 14개 지표에는 사전 오차 한도가 없다. 조건 ID와 이력을 유지했다. [지표 원본 대조](evidence/inputs/published-cell-audit.json) · [전체 지표](master_evaluation.csv) · [사전 기준](PROTOCOL.md)

10:33의 20개 PASS 각각에 대해 원음 및 두 환경의 독립 출력·실행 명령·점수와 SHA-256을 다시 대조했다. DiCoW는 16개 회의의 hypothesis와 단어 오류를 추가 검산했다. 기존 통과를 철회할 새 증거는 발견하지 않았다. [20개 조건별 원음 실행 감사](evidence/inputs/accepted-1033-raw-executions.json)

## Nemotron 3

NOTSOFAR 0.32초에서 같은 회의를 받는 마이크 두 개씩을 배포 manifest와 대조했다. 독립 실행을 마친 단일 마이크 80쌍은 모두 파형·posterior·RTTM이 달랐고, 그중 35쌍에서는 추정 화자 수도 달랐다. 헤드셋 혼합 80쌍은 파형부터 posterior, RTTM 구간 및 화자 수까지 80쌍 모두 같았다. 따라서 단일 마이크의 실측 91/160과 헤드셋의 124/160은 서로 다른 입력의 결과다. 헤드셋 실험은 아직 논문의 입력 구성과 일치한다고 판정할 수 없다. [원음·출력 해시와 80개 회의의 대응](evidence/inputs/nemo-nsf-paired-microphones-0.32.json)

AMI SDM 0.32초에서 화자 수가 어긋난 세 회의에 대해 에든버러 배포처에서 회의별 Array1-01 녹음 한 개씩과 개인 헤드셋 녹음 11개의 첫 64초를 확보했다. 배열 세 파일의 PCM이 실추론 입력과 샘플 단위로 일치했고, 배포한 `meetings.xml`로 헤드셋과 참가자를 연결했다. 세 회의 모두 추가 트랙의 첫 구간에 B의 단어나 발성 주석이 겹쳤다. 그 구간의 AC RMS가 가장 큰 헤드셋은 EN2002c에서는 B(−43.09 dBFS), ES2004a와 ES2004b에서는 D(−46.06, −35.67 dBFS)였다. 두 ES 녹음에서 D와 B의 차이는 각각 15.08, 47.00 dB였다. 정답상 한 사람만 발화한 대조 구간에서도 다른 사람의 헤드셋이 더 큰 경우가 있어, 이 신호로 추가 슬롯의 화자 귀속을 확정할 수 없다. 공식 화자 수 정확도와 채점 기준을 유지했다. [회의별 원음·헤드셋·대조 구간](evidence/inputs/nemo-ami-sdm-headset-events.json) · [AMI 녹음과 주석](https://groups.inf.ed.ac.uk/ami/corpus/)

부가 채점기가 manifest 구간에 걸치지 않는 화자까지 세었다. 공식 NeMo는 화자 구간과 평가 구간의 교집합 길이가 양수일 때만 센다. 경계에 닿는 발화 두 건과 구간 안에서 겹치는 두 화자를 넣은 회귀시험에서 기존 SCA 0%, MAE 2가 각각 100%, 0이 됐다. 동일한 RTTM 전체를 평가한 대조군의 결과와 DER은 유지됐다. 공식 함수에 같은 reference와 hypothesis annotation을 넘기도록 수정했다. [수정 코드](recipes/nemo_score.py) · [수정 전후 테스트](evidence/inputs/nemo-count-export-regression.json) · [NeMo 원본](https://github.com/NVIDIA-NeMo/Speech/blob/9b3fd8024303b2605990f4d07b86a43c204e32bb/nemo/collections/asr/metrics/der.py)

6개 입력 구성 × 4개 latency에서 확보한 48개 실행을 검산했다. 각 실행의 WAV, reference, 출력 RTTM, 공식 실행 로그 및 cache 설정을 대조했다. 3,136개 실행별 녹음 항목에서 수정으로 달라진 화자 수는 0개였다. AMI SDM 0.32초는 회의별 정답 여부를 단순 평균해 13/16을 얻는다. 오검출은 ES2004a(4→5), ES2004b(4→5), EN2002c(3→4)다. 같은 데이터의 0.64초에서 이 셋 중 ES2004a만 정답으로 바뀐다. NVIDIA는 0.32초에서 14/16에 해당하는 총점을 공개했다. 저자 측 회의별 결과가 없어 차이를 만든 회의를 하나로 확정할 수 없다. [24개 조건 및 전체 회의별 화자 수](evidence/inputs/nemo-count-region-matrix.json) · [추가 트랙 길이](evidence/inputs/nemo-ami-unmatched-tracks.json)

AMI SDM 0.32초의 추가 트랙을 정답 활동 구간과 교차시켰다. ES2004b의 추가 트랙 13.930초 중 10.222초는 정답에서 무음이었다. EN2002c의 추가 트랙 23.480초 중 12.069초는 한 명이 발화했고, 그중 11.223초가 참가자 B였다. ES2004a의 7.980초는 무음 3.640초, 한 명 발화 1.979초, 중첩 2.361초로 나뉘었다. AMI의 8개 입력·latency 조합에서 두 실행의 구간 분해 결과가 일치했다. 이 분석은 추가 트랙에 포함된 활동을 설명한다. 저자 측 회의별 출력의 차이는 여전히 미확인이다. [화자별 원본 해시와 시간 교집합](evidence/inputs/nemo-ami-extra-track-attribution.json)

AMI 원배포 1.6.2의 단어와 비언어 발성 XML을 사용해 SDM 네 지연의 추가 트랙을 대조했다. 0.32초에서 ES2004a의 첫 추가 구간 44.88–45.07초는 B의 웃음 주석에 전부 포함됐다. ES2004b의 첫 구간 2.09–2.16초는 B의 단어 “Help” 주석 안에 있고, EN2002c의 첫 구간 20.64–20.88초 중 0.22초는 B의 “Oops”와 겹쳤다. 두 단어의 수동 주석 자체는 각각 4.63초와 2.40초 길이여서 개별 프레임의 음성을 확정할 수 없다. ES2004b의 추가 트랙 13.93초 중 9.342초는 별도로 실행한 DiariZen의 미대응 트랙과 겹쳤다. 강제 정렬 정답에서 발화가 없는 10.222초 중 9.950초에는 수동 단어·발성 표식도 없었다. 이 비교로 세 오검출의 시점과 주석 종류를 특정했다. 저자 측 SCA 87.50%와의 차이를 만든 회의는 아직 미확인이다. [수동 XML·RTTM 및 교집합](evidence/inputs/nemo-ami-sdm-manual-event-overlap.json) · [AMI 원 주석](https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip)

논문 발표일 소스와 공식 BF16 설정으로 세 오검출 회의의 첫 64초씩을 원음에서 다시 처리했다. 전체 실행의 추가 화자가 최초로 등장한 구간은 ES2004b 2.09–2.16초, EN2002c 20.64–20.88초, ES2004a 44.88–45.07초였다. GPU 구간 추론에서 세 시작·끝 시각이 모두 재현됐고 각 구간의 최고 확률은 0.597656, 0.777344, 0.625000이었다. CPU FP32에서도 세 구간의 모든 프레임이 0.5를 넘었다. ES2004a에서는 CPU가 같은 추가 화자를 44.02초에 먼저 검출했다. 세 추가 트랙은 출력 확률에서 이미 관측된다. 저자 측 회의별 출력이 없어 어느 한 회의가 공개 SCA와의 차이를 만들었는지는 확정할 수 없다. [입력·확률·RTTM 대조](evidence/inputs/nemo-ami-first-extra-tracks-publication.json)

같은 AMI 원음 네 구간을 RTX 5080에서 논문 발표일과 현재 소스로 다시 추론했다. BF16의 다섯 관측 단계, 확률 204,800개와 RTTM 네 개가 모두 일치했다. 현재 소스의 첫 speaker cache 전송은 21.12–21.36초, 첫 압축은 38.88–39.12초였다. ES2004b와 EN2002c는 cache가 비어 있을 때 이미 추가 화자를 생성했다. ES2004a에서는 첫 압축 이후에 추가 화자가 나타났다. 세 구간 모두 그 시점에 화자 순열을 적용하지 않았다. 이 기록으로 cache 압축이 세 회의에 공통으로 과대 계수를 일으켰다는 가설을 배제했다. [두 소스의 GPU 추론](evidence/inputs/nemo-paper-source-control-cuda.json) · [공식 구현에서 읽은 구간별 cache 상태](evidence/inputs/nemo-ami-first-extra-tracks-release.json)

후처리 검산 도구에 오류가 있었다. 실제 추론은 세션 로그에 `Binarization`을 기록했지만 검산 코드는 NeMo의 필터를 항상 켰다. 실제 실행 로그에서 분기를 읽도록 수정했다. 합성 대조에서는 20 ms 발화가 bypass 모드에서는 유지되고 최소 발화 길이 100 ms를 적용하면 사라졌다. 원음 추론 48회에 보존된 posterior에서 실제 분기로 다시 생성한 3,136개 RTTM은 기존 파일과 바이트 단위로 일치했다. 기존 분기와 수정 분기 사이 달라진 화자 스트림은 0개였다. 검산한 총 발화 구간은 1,395,416개다. AMI SDM 0.32초의 전체 DER 재채점은 12.894616%로 동일하다. [코드 수정](tools/verify_nemo_native_scores.py) · [합성·실제 단일 녹음 시험](evidence/inputs/nemo-timestamp-mode-pilot.json) · [두 환경 전체 검산](evidence/inputs/nemo-timestamp-mode-full.json) · [공식 평가 경로](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/diarization_evaluation.md)

NOTSOFAR 단일 마이크는 160개의 서로 다른 파형을 사용한다. 헤드셋 혼합은 두 장치 ID가 같은 회의별 원음을 가리켜 160개 행에 서로 다른 WAV가 80개다. 네 latency에 같은 제약이 걸린다. AliMeeting Near는 실제 실행 manifest에서 20개 서로 다른 혼합을 읽었다. 두 코퍼스 모두 저자의 headset 혼합 설정 확인이 남았다. 이전 NOTSOFAR headset PASS 철회는 10:33 기준 집계에 이미 반영됐다. [헤드셋 입력](evidence/inputs/nemo-nsf-headset-pair-counts.json) · [AliMeeting PCM](evidence/inputs/nemo-ali-headset-pcm.json)

공식 Hub 리비전 38개의 파일 트리를 읽고 성능표가 있는 21개 리비전에서 32조건·140개 지표와 당시 배포된 체크포인트를 대조했다. 최초 표가 실린 9월 18일 리비전과 현재 파일의 SHA-256은 `867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d`다. 초기 두 배포본의 공통 텐서 359개는 현재와 바이트가 일치했고, 현재 배포본에는 별도로 `activity_head` 텐서 4개가 있었다. [최초 공식 점수표](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/f9b0717c21ca5e0e18dfe3c573da4a37f3e8f1fa/README.md) · [배포본별 텐서 검산](evidence/inputs/nemo-weight-publication-history.json)

논문 발표일의 NeMo 소스 `079e487`과 현재 고정 소스 `9b3fd80`에서 AMI SDM 원음 4개의 첫 64초씩을 같은 CPU FP32 설정으로 추론했다. 녹음은 화자 수가 어긋난 EN2002c·ES2004a·ES2004b와 대조군 EN2002b다. Mel 한 호출, subsampling·첫/끝 encoder layer·encoder 출력 각각 267호출, 최종 화자 확률 204,800개 및 4개 RTTM이 모두 비트 단위로 같았다. 소스별 Python 모듈 400개와 422개를 해당 upstream Git blob으로 검산했다. 이 시험은 네 구간의 소스 차이를 점검한 것이며 AMI 16개 회의의 SCA 차이는 여전히 −6.25%p다. [단계별 검산](evidence/inputs/nemo-paper-source-control-cpu.json)

최초 성능표가 게시된 2026년 9월 18일 14:31:58 UTC 직전의 공개 NeMo commit `058046ec`도 별도로 시험했다. 당시 공식 lock을 사용해 Lightning 2.4.0, PyTorch Lightning 2.6.1 및 OneLogger 2.3.1 패키지를 격리 설치하고 wheel의 코드·메타데이터 파일 585개를 검산했다. 가져온 upstream 모듈은 당시 394개, 현재 422개였고, 추가·삭제·변경 파일은 130개였다. 동일 원음 4구간에서 5개 관측 단계, 확률 204,800개, RTTM 4개가 모두 일치했다. 저자가 실제로 실행한 commit과 GPU 환경은 공개 시각만으로 특정할 수 없다. [공개 당시 소스](https://github.com/NVIDIA-NeMo/Speech/tree/058046ecdbf9b6e5a1589b5e429328988520413f) · [의존성 검산](evidence/inputs/nemo-first-score-card-dependencies.json) · [원음 재실행 결과](evidence/inputs/nemo-release-source-control-cpu.json)

NOTSOFAR1 SC 0.32초의 환경 B가 서로 다른 160개 원음의 전체 추론을 완료했다. 두 환경의 화자 확률 49,219,584개와 RTTM 160개가 모두 일치했다. DER은 14.557134%로 공개 14.53% 대비 +0.027134%p다. 화자 수는 91개가 정답, 한 명 과대가 64개, 두 명 과대가 3개, 한 명 과소가 2개였다. SCA 56.875%는 공개 55.0%보다 1.875%p 높고 MAE 0.45는 공개 0.4625보다 0.0125 낮아 양쪽 모두 허용 오차를 넘는다. 3–4화자 DER 10.369373%, 5–7화자 DER 17.595589%는 각각 +0.089373, −0.014411%p다. 세부 집계는 RTX 5080에서 얻은 이 두 실행을 설명한다. 저자가 어떤 세션에서 다른 화자 수를 냈는지는 공개되지 않았다. [프레임별 양쪽 해시](evidence/inputs/nemo-nsf-sc-0.32-repeat-frames.json) · [환경 B 원음 추론과 공식 채점](evidence/inputs/nemo-independent-nsf-sc-0.32-native-score.json)

## pyannote Community-1

AliMeeting의 충돌 회의 `R8004_M8006_MS805`를 원본 TextGrid 화자 이름으로 원음부터 다시 추론했다. 사전에 예측한 1,474개 구간과 RTTM SHA-256이 모두 일치했다. 이 회의의 메모리 내 DER는 44.034737%였고 파일 재채점은 44.036468%였다. 같은 회의에서 숫자 ID가 합쳐졌을 때의 파일 재채점은 33.528643%였다. 두 전체 원음 실행의 공식 DER 21.146653%와 논문 20.3% 사이의 차이는 여전히 남는다. [원음 재추론과 사전 예측 대조](evidence/inputs/community-alimeeting-tier-raw-comparison.json)

AliMeeting의 두 독립 설치가 20개 원음을 모두 처리했다. 녹음별 반올림 전 화자 구간·DER 성분·RTTM이 모두 일치했다. 누락 4,565.138초, 오검출 1,957.129초, 화자 혼동 2,960.057초를 정답 화자 시간 44,840.780초로 나누면 DER는 21.146653%다. 공개 20.3%까지 남는 차이는 +0.846653%p다. [두 환경의 녹음별 추론·채점 검산](evidence/inputs/community-alimeeting-independent-full-native.json)

원배포 TextGrid 화자 이름을 사용해 숫자 RTTM이 공개값과 근접했던 원인을 확인했다. `R8004_M8006_MS805`의 원음 추론은 화자 5명을 출력한다. 숫자 정답의 문자열 `"3"`과 매칭되지 않은 다섯 번째 화자의 정수 ID `3`은 메모리에서 구분되지만 RTTM에서는 같은 ID가 된다. 선행 연구자의 Far 변환기로 원래 이름 `N_SPK8031`–`N_SPK8034`를 보존하고 같은 추론 구간에 공식 매핑을 적용하면 다섯 ID가 파일에도 보존된다. 영향 회의에서 RTTM DER는 33.528643→44.036468%, 메모리 내 DER는 두 조건 모두 44.034737%였다. 전체 20개에서 RTTM 재채점은 20.285081→21.147670%, 공식 메모리 내 채점은 21.146653→21.146653%였다. 최초 평가표를 게시한 시점의 공개 코드와 고정 릴리스 코드 모두 직렬화 전 객체를 채점한다. 원저자의 비공개 실행 파일·출력은 확보되지 않았다. [최소 사례](evidence/inputs/community-alimeeting-tier-effect-pilot.json) · [두 구현과 20개 회의의 차이](evidence/inputs/community-alimeeting-tier-effect.json)

pyannote 조직의 데이터 준비 코드 `df76b39`에서 MSDWild OriginalFew의 UEM 생성기를 실행했다. 이 코드는 0초부터 마지막 정답 발화까지 평가하며 오디오 끝을 넘는 구간은 자른다. 첫 녹음에서 확인한 다음 전체 490개에 적용하니 기존 전체 WAV 구간보다 347개가 짧고 총 123.99235초가 제외됐다. 이전 3.1 릴리스의 공개 RTTM과 녹음별 평가표를 고정했을 때 FA가 0.02초 이상 달랐던 사례는 165개에서 0개로 줄었다. 화자 혼동은 같은 greedy scorer에서 여전히 98개가 0.02초를 넘었다. Community-1 환경 B의 반올림 전 예측을 고정하면 DER은 23.416193%에서 23.331004%로 바뀐다. Community-1 카드의 22.8%와는 +0.531004%p 차이가 남는다. 이 검산은 이전 릴리스의 FA 차이를 설명한다. Community-1 발표 당시 UEM의 동일성은 별개로 미확인이다. [조직 fork와 UEM 설정](https://github.com/pyannote/datasets-pyannote/blob/df76b39ea5e15ac60f781eafa9e66feb0a7061b8/msdwild/generate_uems.py) · [종전 전체 추론과 녹음별 평가표 대조](evidence/inputs/community-msdwild-fork-uem-full.json)

공식 Hub의 현 고정 버전까지 17개 커밋의 파일 트리와 모델 카드를 대조했다. 현재 12개 DER 값 전체가 처음 등장한 커밋은 2025-08-14의 `669dc5739`로, 당시 열 이름은 v4.0이었다. 이 버전부터 현재까지 열두 카드 모두 12개 점수와 pipeline YAML·segmentation·embedding·PLDA 두 파일의 식별자가 일치한다. 그 이전 OSS 표에는 RAMC 22.2%와 다른 평가 구성이 있어 그 표의 값을 혼용하면 안 된다. 17개 트리에는 녹음별 RTTM·UEM·점수 파일이 없었다. [최초 동일 표](https://huggingface.co/pyannote/speaker-diarization-community-1/blob/669dc5739c4ed51d6474e4c8c16252f369084d44/README.md) · [17개 커밋별 가중치·점수](evidence/inputs/community-checkpoint-publication-history.json)

공식 채점 의존성 버전이 전체 DER 차이를 만드는지 MSDWild 01226에서 먼저 검사했다. 문자열과 정수가 섞인 원래 화자 ID 및 반올림 전 구간을 보존하자 두 버전 모두 DER 46.816487%가 나왔다. 이어 MSDWild 490개, AVA 54개, AliMeeting 20개, AISHELL-4 20개, VoxConverse 232개의 원래 annotation과 UEM을 고정하고 현재 `pyannote.metrics 4.2.0`과 2025년 9월 호환 스택의 `4.0.0`으로 평가했다. 816개 녹음의 정답 시간, 정분류, 누락, 오검출, 화자 혼동 및 DER이 모두 일치했다. 전체 DER은 순서대로 23.416193%, 45.262535%, 21.146653%, 11.691139%, 11.142851%였다. 이들 출력에서는 scorer 버전 변경이 설명하는 차이가 0%p다. 추론 환경 수 집계는 그대로 유지했다. [버전·파일·녹음별 비교 결과](evidence/inputs/community-der-version-comparison.json)

AliMeeting에서는 배포 원본 TextGrid와 선행 powerset 연구 저자의 변환기를 써서 20개 회의의 16,358개 발화 구간을 다시 생성했다. 모든 화자의 시작·끝이 밀리초 단위로 기존 평가 RTTM과 일치했다. 원음에서 얻은 Community-1 출력을 고정하면 두 정답 모두 DER 21.146653%로 공개값 20.3%보다 0.846653%p 높았다. 이전 3.1의 공개 예측으로 검사한 greedy DER도 두 정답 모두 24.379844%였다. 따라서 이 데이터에서 두 변환 방식의 차이로 설명되는 전체 DER 차이는 0%p다. [연구자의 변환 스크립트](https://github.com/FrenchKrab/datasets-pyannote/blob/5f1b1b33216d05afb121d629c58e418fc96e77bf/alimeeting/setup.sh) · [20개 회의별 원음·정답·채점 기록](evidence/inputs/community-alimeeting-plaquet-textgrid-full.json)

12:50 KST에 Community-1의 환경 B가 RAMC 43개 모든 원음에서 A와 동일한 DER 20.633203%를 냈다. 공개값 20.8%와의 차이는 −0.166797%p이고 사전 허용치는 0.1%p다. 환경 B의 반올림 전 예측과 평가 구간을 고정하고 미식별·비언어 표식에 쓰인 공통 ID `G00000000`을 정답에서 제외하면 20.848735%였다. 이 처리의 저자 근거는 아직 없다.

같은 43개 전 구간을 같은 채점기로 고정한 진단에서 이 표식을 제외하면 두 시스템 모두 정답 화자 시간 분모가 2,045.140초 줄었다. Community-1은 총 오류 시간이 289.645초 줄어 DER이 +0.215532%p 변했다. DiariZen은 오류 시간이 528.486초 줄어 −0.477156%p 변했다. 이 계산에는 녹음별 원음·정답·예측 해시와 누락·오검출·혼동 기여도를 보존했다. DiariZen 논문과의 비교값은 아래의 원래 dscore 결과다. [최소 녹음 대조](evidence/inputs/ramc-shared-reference-components-first.json) · [43개 녹음별 성분](evidence/inputs/ramc-shared-reference-components-full.json)

GitHub에도 2025년 8월 14일 평가표를 갱신한 커밋이 있다. MSDWild 01226의 원본 656,846샘플을 같은 CPU 환경에서 각각 당시 소스 `365704d33`과 배포 소스 `a1ed3bb04`로 추론했다. 입력, segmentation, 순간 화자 수, embedding, 최종 프레임, RTTM이 모두 비트 단위로 같았다. 두 실행의 RTTM은 전체 평가에 보존된 같은 원음의 자동 화자 이름 출력과도 일치한다. 당시 소스에는 화자 수를 강제할 때의 K-means 분기가 없었다. 이 자동 화자 수 사례에서 소스 변경이 만든 차이는 0이었다. [두 소스의 해시와 단계별 결과](evidence/inputs/community-first-score-source-msdwild-01226.json) · [공식 평가표 갱신 커밋](https://github.com/pyannote/pyannote-audio/commit/3dfb2e5473792018e1a4ab35b6a111dc55b0c2af)

점수 발표일과 4.0.0 정식 배포 Git의 `uv.lock`은 SHA-256까지 일치했다. 여기서 `pyannote.metrics 4.0.0rc1`의 실행 의존성 15종을 복원하니 `metrics.types`의 미선언 import가 실패했다. 동일 lock의 `typing-extensions 4.12.2`를 추가해 총 16개 wheel을 검증했다. 01226을 먼저 통과한 뒤 5개 전체 분할 816개를 채점한 결과, 현재 채점기 대비 모든 녹음의 DER 구성요소 차이가 0이었다. [16개 wheel과 해시](evidence/inputs/community-first-score-metrics-lock.json) · [5개 분할 대조](evidence/inputs/community-first-score-metrics-comparison.json)

## DiariZen

AISHELL-4의 `L_R004S02C01`에서 2화자 중첩 모델과 v2 모두 같은 CPU로 독립 생성한 SoX 모노 파형 두 개를 처리했다. v2는 A 파형으로 A 원음 추론의 RTTM을, B 파형으로 B 원음 추론의 RTTM을 각각 바이트 단위로 복원했다. 두 파형의 segmentation과 화자 임베딩을 따로 보존하고 같은 공식 VBx와 dscore에 교차 입력한 결과다.

| 체크포인트 | 발화 마스크 | A 파형에서 얻은 임베딩 · 화자 수 / DER | B 파형에서 얻은 임베딩 · 화자 수 / DER |
|---|---|---|---|
| 2화자 중첩 | A | 6 / 9.17654% | 5 / 12.03774% |
| 2화자 중첩 | B | 6 / 9.17350% | 5 / 12.03769% |
| v2 | A | 5 / 12.45340% | 6 / 9.56001% |
| v2 | B | 5 / 12.42692% | 6 / 9.51896% |

한 회의의 같은 마스크에서 임베딩만 교체해도 두 모델 모두 최종 화자 수가 바뀌었다. 원음 순서상 필터를 거친 마스크가 처음 달라지는 16초와 완전히 같은 마스크가 처음 나오는 16초도 조사했다. 같은 PCM에 마스크만 바꾸면 두 구간 모두 임베딩이 같았다. 마스크를 고정하고 PCM만 바꾸면 두 모델·두 구간 각각 유한한 임베딩 값 1,024개가 모두 달라졌다. 이 시험은 구간별 임베딩과 한 회의의 점수 차이를 설명한다. 논문 전체 분할을 만든 저자의 구체적인 모노 파형은 확인되지 않았다. [2화자 중첩 모델 교차 채점](evidence/inputs/diarizen-vbx-render-control.json) · [v2 교차 채점](evidence/inputs/diarizen-v2-vbx-render-control.json) · [2화자 중첩 임베딩](evidence/inputs/diarizen-embedding-render-control.json) · [v2 임베딩](evidence/inputs/diarizen-v2-embedding-render-control.json)

MSDWild few.val에서 길이가 24–27초인 녹음 중 파일명 순 첫 녹음 `00066`(25.1937초)을 두 공식 체크포인트로 다시 추론했다. 릴리스 TOML의 배치 32를 그대로 쓴 CPU와 배치 4를 쓴 기존 환경 A·B 사이에 RTTM 차이는 0바이트였다. 이 대조로 배치 크기가 해당 녹음의 차이를 만들지 않았음을 확인했다. 전체 분할에 대한 기본 배치 동등성은 미검증이다. [두 체크포인트, 원음 및 6개 출력의 SHA-256](evidence/inputs/diarizen-native-minibatch-msdwild.json)

RAMC의 `G00000000` 처리에 대해 powerset 논문 저자가 공개한 변환기를 원래 43개 전사에 실행했다. 변환기는 특수 표식 중 `[+]` 628개를 두 참가자의 동시 발화로 확장하고 다른 특수 표식을 제외한다. 동일한 전체 WAV UEM과 pyannote scorer에서 변환 전후 DER은 Community-1 20.633203→19.487529%, DiariZen 11.516037→11.196760%, DiariZen v2 11.474323→11.137069%였다. 같은 저장소의 YAML은 `rttm/`을 읽고 변환기는 `rttm_new/`에 쓴다. pyannote 조직 fork의 기본 버전에는 RAMC가 없다. 저자 두 팀이 실제로 채점한 RTTM을 확인할 근거가 추가로 필요하다. [변환기](https://github.com/FrenchKrab/datasets-pyannote/blob/5f1b1b33216d05afb121d629c58e418fc96e77bf/ramc/prepare_uri_rttm.py) · [43개 전사·표식·화자별 재채점](evidence/inputs/ramc-plaquet-overlap-recipe-full.json)

Table VIII의 두 행에 대응하는 Hub 저장소의 리비전 31개와 5개를 검사했다. 모델 파일, TOML, PLDA 및 x-vector 변환 파일과 8개 DER을 함께 대조했다. 2025년 11월 19일 원래 모델 경로의 `6eed7743`에는 이미 4화자용 가중치가 올라갔지만 카드는 2화자 점수를 담고 있었다. 후속 `7030f2c7`에서 점수표가 바뀌었고 12월에는 기존 경로에 2화자 모델이 복원됐다. 현재 두 고정 리비전은 각각 논문의 행과 일치한다. 공식 모델 생성자의 기본값은 청크당 4명·프레임당 2명이고, v2 TOML은 둘 다 4명으로 지정한다. 아래 원음 시험에서도 분류기 차원이 각각 11과 16이었다. [공식 배포 이력과 파일별 해시](evidence/inputs/diarizen-checkpoint-publication-history.json) · [논문 Table VIII](https://arxiv.org/abs/2506.18623v3) · [공식 모델 생성자](https://github.com/BUTSpeechFIT/DiariZen/blob/844f5555b0a98acd0931511fc641a8c5b8ba92c7/diarizen/models/eend/model_wavlm_conformer.py)

AISHELL-4에서 두 설치가 같은 원본 20개를 저자의 SoX 명령으로 모노 변환했다. dither 때문에 녹음 20개 모두 두 변환본이 달랐고 샘플별 진폭 차이는 최대 PCM16의 두 단위였다. `L_R004S02C01`에서 같은 CPU 모델에 두 입력을 넣으면 2화자 모델은 첫 16초 청크의 프레임 178에서, v2는 프레임 353에서 최초 powerset 결정이 바뀌었다. v2에서는 799프레임 중 하나가 바뀌었고 두 클래스의 logit 차이가 +0.038958에서 −0.007757로 역전됐다. [저자가 명시한 SoX 명령](https://github.com/BUTSpeechFIT/DiariZen/blob/6e2234d2a6f889a3de27197556320b8d1e1441f4/README.md) · [PCM 대조](evidence/inputs/diarizen-v2-sox-dither.json) · [기본 모델의 전체 회의 교차 추론](evidence/inputs/diarizen-sox-crossover-cpu.json) · [v2 첫 청크의 두 원본 분류기 출력](evidence/inputs/diarizen-v2-sox-powerset-first-chunk.json)

공식 dscore에서 20개 회의별 오류 시간을 검산했다. 두 체크포인트 각각의 A·B 실측 DER 40개와 전체 DER 두 개를 복원했다. 기본 모델의 총 혼동 시간은 B에서 68.333초 늘었고 그중 62.911초가 위 회의에서 발생했다. 전체 DER은 9.824087%에서 9.984116%로 바뀌었다(공개 9.8%). v2에서는 같은 회의의 혼동 시간이 64.085초 줄었고 다른 회의가 일부 상쇄해 전체 혼동 시간이 41.052초 줄었다. v2 전체 DER은 10.011367%와 9.906003%였다(공개 10.1%). 두 경우 모두 독립 실행 B가 사전 오차 0.10%p를 넘었다. 이 대조로 두 실측의 차이가 생긴 곳을 확인했다. 논문 평가에 사용된 모노 파일이나 그 해시는 두 모델 저장소의 조사 대상 리비전에서 찾지 못했다. [공식 채점기의 회의별 분자·분모](evidence/inputs/diarizen-aishell-error-components-full.json) · [기본 체크포인트의 녹음별 대조](evidence/inputs/diarizen-aishell-independent.json) · [v2의 녹음별 대조](evidence/inputs/diarizen-v2-aishell-independent.json)

13:45 KST에 v2 독립 환경이 RAMC 원음 43개에서 측정을 마쳤다. 배포처 RTTM에서 두 환경 모두 DER 11.474359%이며 공개 11.0%보다 0.474359%p 높다. UEM을 고정하고 대화 참가자만 포함한 진단에서는 두 환경 모두 10.996017%였다. 저자가 미식별 표식을 어떻게 처리했는지 확인할 자료가 없어 기존 기준을 유지했다. [환경 A의 양쪽 reference 채점](evidence/inputs/diarizen-v2-ramc-label-control-full.json) · [환경 B의 양쪽 reference 채점](evidence/inputs/diarizen-v2-independent-ramc-label-control-full.json)

## MOSS-Transcribe-Diarize

Podcast 25편에서 같은 정규화와 정답을 고정하면 정답은 838,978자, 환경 A 전사는 640,597자다. 녹음별 글자 수 차이의 절댓값만 더해도 최소 201,829자 오류(CER 24.0565%)다. 화자별 글자 수를 최적으로 짝지어도 cpCER 하한은 24.8561%다. 원래 전사의 실측은 각각 31.7346%, 32.5815%이고 공개값은 5.97%, 7.37%다. 마지막 세 단어가 정답에서 유일하게 일치하고 뒤에 60초 넘게 남은 17편에서, 같은 전사를 유지하고 해당 지점까지만 정답을 자르는 대조 실험을 했다. 정답 199,040자를 제외했을 때 CER 오류가 196,885자, cpCER 오류가 196,708자 줄었다. 이 대조값은 전체 분할의 공식 점수 집계에서 제외했다. [녹음별 길이 하한·편집 오류·종료 시각](evidence/inputs/moss-podcast-error-bounds-full.json)

원음 네 발화에 같은 가중치를 적용해 마지막 토큰을 선택하기 직전의 모델 점수를 기록했다. 상한 한 토큰에서는 일반 토큰이 최댓값이었고 자연 종료한 72토큰 실행에서는 EOS가 최댓값이었다(확률 0.999947). 관측을 추가하기 전후의 자연 종료 실행에서 전체 토큰과 화자별 전사가 일치했다. 25편 전체에서 조기 종료가 발생한 이유나 저자가 사용한 장시간 디코딩 설정은 아직 확정할 수 없다. [원음 대조 실행 두 건](evidence/inputs/moss-terminal-forward-pilot.json)

Movies의 시간 표시 정답을 배포한 두 revision에서 원음 800개가 모두 같은 SHA-256을 가졌다. 7월 5일판과 6일판의 정답은 67개가 달랐고, 논문 부록 A.2를 적용한 뒤에도 44개에서 내용이 달랐다. 두 환경의 원음 전사를 고정하고 원장과 같은 CER 집계를 쓰면 정답 교체로 CER는 8.46630→8.18927%, cpCER는 16.15543→15.85579%로 바뀐다. cpCER 집계 가능 문항은 796→784개였다. 공개 협력자 reducer의 빈 정답 제외 규칙까지 쓰면 현행 CER는 8.16544%다. 논문에서 사용한 정확한 주석 revision은 확인되지 않았다. [양쪽 배포 트리와 800개 원음·전사·채점 기록](evidence/inputs/moss-evaluation-label-history.json) · [Movies 정답 변경](https://huggingface.co/datasets/zhaochenyang20/movies800time/commit/382168daa4e9d764318a20c1365fd0af0d00d785)

정규화 결과가 달라진 첫 녹음 `val_000035`의 구버전에는 닫히지 않은 화자 태그가 있었다. 논문의 대괄호 제거식이 이 태그부터 뒤쪽 시각 표식까지 삭제했다. 같은 전사에서 구버전의 CER·cpCER 오류는 각각 50/85자였다. 닫는 괄호 한 글자만 삽입한 대조에서는 CER 0/135자, cpCER 86/135자였다. 배포자가 문구와 화자 귀속도 바꾼 6일판에서는 각각 7/128자였다. 이 사례의 정답 오류가 어휘 점수와 화자별 점수에 미치는 영향을 분리했으며, 인위적으로 괄호를 삽입한 정답은 연구 점수에 사용하지 않았다. [최소 대조 세 조건과 고정된 전사 해시](evidence/inputs/moss-evaluation-label-history-pilot.json)

Podcast도 두 배포 revision에서 원음 25편의 SHA-256이 같았다. 화자 표기 형식은 25편 모두 바뀌었고 정규화한 어휘와 순열을 허용한 화자별 문자열은 모두 같았다. 고정된 환경 A 전사의 CER와 cpCER는 두 revision 모두 31.73456%와 32.58155%였다. 이 주석 변경이 설명하는 차이는 두 지표 모두 0%p다. [25편의 분자·분모와 revision](evidence/inputs/moss-evaluation-label-history.json) · [Podcast 화자 표기 수정](https://huggingface.co/datasets/zhaochenyang20/googletime/commit/d40e47cd9b8eff129a97982c47ec5cd777856f26)

공개 순서의 AliMeeting 10/20과 AISHELL-4 10/20을 두 환경의 원음 추론과 대조했다. 동일하게 생성한 토큰 수는 환경당 각각 262,123개와 133,781개다. 해당 10개 회의에서 양쪽의 원배포 scorer CER/cpCER는 각각 27.40898%/21.79148%와 12.25594%/13.58096%였다. 두 전체 분할의 공식 점수는 아직 없다. [AliMeeting 검산](evidence/inputs/moss-alimeeting-first-10-pair.json) · [AISHELL-4 검산](evidence/inputs/moss-aishell-original-first-10-pair.json)

Podcast 배포본 25편 중 22편에서 예측의 마지막 세 단어가 정답에 정확히 한 번 등장했다. 그 가운데 17편은 해당 정답 발화 뒤에 60초 이상이 남아 있었다. 여섯 단어로 검사하면 각각 20편과 15편이다. 첫 녹음의 마지막 예측 시각은 2,063.77초였고 고유한 마지막 세 단어가 나온 정답 발화는 2,063.949초에 끝났다. 마지막 정답 시각은 2,957.94초였다. A와 B의 원문은 같았고 B는 65,536토큰 한도에서 16,347토큰째 EOS를 냈다. 동일한 checkpoint로 그 경계 직전·직후 원음에서 정답 네 발화씩을 잘라 실제 추론한 결과, 정답과 연속으로 일치한 가장 긴 구간은 21단어와 12단어였다. 첫 녹음에서는 후속 발화가 남은 상태에서 장시간 추론이 종료돼 전사가 누락됐다. 발화 단위 재추론은 원인 확인에만 사용했다. 25편 전체 A의 CER 31.7346%, cpCER 32.5816%는 그대로다. [25편 종결 단어와 두 원음 대조](evidence/inputs/moss-podcast-stop-control.json)

같은 체크포인트를 사용하는 협력자 서빙 코드에서 원음 두 개에 요청 필드를 하나씩 바꿨다. 7.407초인 `val_000145`의 원래 시간 주석에는 정규화 후 42글자가 있다. 논문 프롬프트에서 5,120토큰을 명시하면 CER·cpCER 오류가 각각 1,703개였다. 이 필드를 생략해 서빙 기본값 512를 적용하면 167·167개, 같은 한도에서 CI의 timestamp 프롬프트로 바꾸면 35·54개였다. 대조 녹음 `val_000001`은 세 요청 모두 2·2개였다. 생성 한도와 프롬프트가 해당 녹음의 전사 및 화자 귀속 오류를 바꾸는 효과를 각각 확인했다. [원음 요청·응답 해시와 정답별 차이](evidence/inputs/moss-native-movies-ci-request-effects.json) · [공개 서빙 코드](https://github.com/sgl-project/sglang-omni/blob/3ee3a11f6ae735a82476896c9ab7764020f998b7/sglang_omni/models/moss_transcribe_diarize/request_builders.py)

800개 원음과 두 환경의 출력 해시를 검산했다. 환경 B의 생성 토큰 기록에서 799개는 최대 241토큰 안에 EOS로 종료했고 한도를 넘긴 입력은 위의 한 건뿐이었다. 나머지 799개의 출력을 고정하고 이 한 건의 실측 예산 대조만 대입했을 때 계산되는 CER은 5.7487%, cpCER은 13.4152%다. 공개값은 6.36%, 12.76%다. 이 계산은 단일 원인의 설명 범위를 보여 준다. 논문 서빙 설정을 검증한 전체 재실행 수치는 아직 없다. 기존 두 전체 실측 8.1893%, 15.8558%를 유지한다. [전체 토큰 이력·분자·분모](evidence/inputs/moss-movies-budget-exposure.json)

논문 Appendix A.2 정규화를 적용한 뒤 빈 정답을 집계하는 방식을 비교했다. 이전 구현은 빈 정답에 생성한 글자를 CER 분자에 포함했다. 공개 협력자 scorer는 해당 문항을 제외한다. 합성 8건으로 화자 순열, 화자 병합, 단어의 화자 경계 이동, 정규화와 삽입 오류를 검증했다. 두 환경의 Movies 전사 800건씩에 양쪽 reducer를 적용했다. 시간 표시 정답의 빈 문항 16건 중 두 문항에서 생성된 15글자가 CER 차이 전부를 설명한다. 기존값·새 진단값을 함께 보존했다. 공개 협력자 구현의 ΔCER는 cpCER 계산 가능 문항의 CER을 빼며, 논문의 Δcp 정의와 모집단이 달라질 수 있다. [코드](recipes/moss_text_scoring.py) · [합성 검증](evidence/inputs/moss-normalized-release-controls.json) · [원본별 결과 및 정답 버전 비교](evidence/inputs/moss-normalized-release-movies.json)

| Movies 시간 표시 정답 | 논문 | 기존 | 공개 reducer + Appendix | 수정 후 논문 차이 |
|---|---:|---:|---:|---:|
| CER (%) | 6.36 | 8.18927 | 8.16544 | +1.80544%p |
| cpCER (%) | 12.76 | 15.85579 | 15.85579 | +3.09579%p |
| Δcp (%p) | 6.40 | 7.66652 | 7.69035 | +1.29035%p |

어휘 오류와 화자 귀속 오류가 모두 남았다. 빈 정답 처리는 cpCER 격차를 설명하지 않는다. 생성 backend의 중단, 원 논문의 Movies 주석 및 corpus reducer 전체의 일치 여부는 미해결이다. 새 열은 저장된 전사에 대한 채점 실험이다.

같은 8초 원음 `val_000145`에 논문 Appendix A.1의 Movies prompt, 공개 가중치, greedy 요청 및 5,120토큰 한도를 고정했다. 협력자가 검증한 SGLang-Omni 소스에서 전체 요청을 실행한 결과, 189.18초 뒤 받은 5,973글자가 Transformers의 두 독립 원음 실행과 마지막 글자까지 일치했다. 두 reference 모두 이 녹음의 정답은 42자이고 CER·cpCER 오류 수는 각각 1,703개였다. 공개 서버의 응답에는 원음 길이와 텍스트가 있어 종료 토큰 자체는 확인할 수 없다. 이 녹음에서 오직 backend만 교체하면 오류 수 변화는 0이다. 나머지 799개를 고정하면 이 녹음이 완전히 맞더라도 전체 cpCER 하한은 13.1499%로 논문의 12.76%를 초과한다. [전체 원음 요청과 오류 수](evidence/inputs/moss-native-full-movie-comparison.json) · [나머지 799개의 오류 수와 하한](evidence/inputs/moss-movies-error-counts.json)

AliMeeting과 AISHELL-4에서 각 20건 중 처음 8건을 두 환경에서 원음부터 처리했다. 32회의 종료 토큰을 확인했고, 두 데이터셋 각각에서 가장 일찍 끝난 예측 시각은 마지막 정답 시각보다 0.03초, 0.64초 빨랐다. 두 설치에서 AliMeeting의 부분 CER/cpCER는 29.274225/23.156081%, AISHELL-4는 11.667929/12.092906%였다. [AliMeeting 8건](evidence/inputs/moss-alimeeting-first-8-pair.json) · [AISHELL-4 8건](evidence/inputs/moss-aishell-original-first-8-pair.json) · [녹음별 종료 시각](evidence/inputs/moss-long-meeting-endpoints.json)

AISHELL-4의 `S_R004S02C01` 원음은 2,319.371초이고 TextGrid와 공개 평가 정답의 364개 구간은 모두 일치했다. 두 환경의 전사가 마지막 주석 종료(2,268.89초) 뒤에 2개 구간을 더 생성했다. 원본 8채널에서 해당 파형만 무손실 추출해 같은 가중치로 CPU에서 추론했을 때 전체 회의 전사에 있던 14글자가 연속해서 다시 나왔다. 마지막 주석 구간 대조는 24글자가 일치했다. 주석 뒤 두 구간만 가려 원인을 분리하면 이 회의의 8,662글자에서 CER 오류가 469→455, cpCER 오류가 656→643으로 변한다. 정식 평가는 전체 출력을 유지한다. 이 시험은 해당 어휘를 전체 회의 문맥 없이도 생성할 수 있음을 보여준다. 최종 정답의 수정이나 다른 녹음으로의 일반화에는 별도의 독립 전사가 필요하다. [원음 구간·양쪽 전사·공식 채점 대조](evidence/inputs/moss-aishell-tail-control.json)

## PhaseCoder와 SPATEX

PhaseCoder가 비교 대상으로 인용한 GI-DOAEnet의 공개 예제 18개에서 원배포 화자별 샘플 마스크를 읽고, 공식 STFT의 512샘플 창·128샘플 간격·활성 비율 0.6666을 검산했다. 두 화자가 있는 아홉 예제 모두에서 화자별 마스크 전환 위치의 10 ms 격자 오프셋이 서로 달랐다. 녹음 시작에 정렬한 10 ms 이진 마스크로 각 화자의 전환을 가장 가깝게 표현해도 27개 활성 트랙에서 최소 9,666샘플이 달랐다. 이를 원배포 프레임으로 바꾸면 화자별 활성 판정 13,419개 중 70개가 달랐다. 4채널·2화자 예제의 같은 250 ms 원음과 공개 PM 가중치를 사용한 대조에서는 예측 텐서가 일치하고 마스크에 따른 정답 스펙트럼 267개 값이 달랐다. 이는 비교 모델의 예제에서 정답 구성 단계를 고립시킨 결과다. PhaseCoder Table 1의 실제 발화 마스크는 계속 미확인이다. [공개 원음·가중치 최소 대조](evidence/inputs/phase-comparator-source-masks-pilot.json) · [18개 예제의 전환 위치·마스크](evidence/inputs/phase-comparator-source-masks.json) · [비교 모델의 소스](https://github.com/BaekMS/GI-DOAEnet/tree/af865978c783f309fc929f0f2499769a1c5499d5)

RSL2019 원배포 아카이브 전체를 두 환경에서 읽고 각각 MD5·SHA-256을 대조했다. 2개 거리, 72개 방위각, 6명, 30문장의 모든 조합에 해당하는 원음 25,920개를 확인했다. 같은 25,919개에서 각각 원음 추론을 완료했고 250 ms 프레임 208,721개의 확률 7,931,398개와 네 종류의 진단용 발화 마스크가 두 환경에서 일치했다. 나머지 `RSL_100_210_F001_30.wav`는 두 번 모두 같은 44.1 kHz 스테레오 파일이었다. 공식 압축 안에는 별도 NOISE 144개와 TSP 144개가 있다. 논문에 명시된 학습 녹음 26,199개와의 차이는 배포 발화만 세면 −279개, 보정 신호까지 세면 +9개다. 이 학습 수치에서 Table 1의 평가 대상이나 프레임을 역산할 수 없다. [배포 파일 전수 대조](evidence/inputs/phase-rsl-complete-corpus-inventory.json) · [원음부터 독립 검산](evidence/inputs/phase-rsl-dev-independent.json) · [데이터 저자 설명](https://bidishasharma.github.io/RSL2019/) · [PhaseCoder 논문](https://proceedings.mlr.press/v306/dementyev26a.html)

같은 양쪽 원음 추론에서 발화를 외부 마스크로 정하고 37개 방위각 중 하나를 채점했을 때 WebRTC 모드 0–3의 MAE는 4.65369°, 4.65143°, 4.44953°, 3.86456°이고 Acc@10은 97.63943%, 97.65282%, 98.38162%, 99.49068%다. 논문 값은 4.33°와 95.54%다. 네 모드의 포함 프레임 수는 각각 160,131, 156,784, 119,626, 34,163개라서 공식 발화 마스크 없이는 지표 차이를 해석하는 데 한계가 있다. 모든 값을 진단표에 보존했다. [마스크·위치별 분모와 실측값](evidence/inputs/phase-rsl-dev-appendix-directions.json)

SPATEX matched 500장면에서 복원한 시드와 공식 테이블 실행기의 기본 배치 8을 사용한 두 원음 평가가 끝났다. CUDA와 CPU의 참조 채널 SI-SNRi는 각각 14.231036 dB와 14.241945 dB로 논문 14.23 dB보다 0.001036 dB와 0.011945 dB 높았다. 저자가 배포한 500행의 개별 점수와 비교한 평균 절대 차이는 각각 0.027818 dB와 0.034836 dB였다. 두 환경 모두 500개의 마이크 수가 저자 목록과 일치한다. 원래 2초 WAV의 동일성을 입증할 자료는 여전히 없다. 같은 조건의 방향 평가기는 기본 정밀도가 달라 테이블 추론 파형을 대신 읽히면 CUDA 두 장면에서 파형 검증이 실패한다. 아래 일곱 지표를 독립적으로 기록했고 기존 방향 지표와 결합해 PASS를 판정하지 않았다. [실행별 영수증·일곱 지표](evidence/inputs/spatex-recovered-table-comparison.json) · [두 평가기의 정밀도 대조](evidence/inputs/spatex-entry-precision-3_var_match.json)

| matched 500장면 | 논문 | CUDA | CPU |
|---|---:|---:|---:|
| 참조 채널 SI-SNRi (dB) | 14.23 | 14.231036 | 14.241945 |
| 참조 채널 SNRi (dB) | 14.81 | 14.814364 | 14.825026 |
| PESQ-NB | 3.41 | 3.411646 | 3.411571 |
| STOI | 0.891 | 0.891003 | 0.892912 |
| ΔIPD | 0.615 | 0.614508 | 0.611200 |
| ΔITD | 6.00 | 6.263691 | 6.370834 |
| ΔILD | 0.165 | 0.165056 | 0.165085 |

LOCATA 주최 측 MATLAB `angdiff`를 Octave에서 호출해 9개 경계 대조와 실제 31개 녹음의 프레임을 검증했다. 분석 창 771개 중 무음 230개, 중첩 214개, 단일 화자 327개였다. 이 중 무음 출력 클래스까지 허용한 디코더가 방향을 반환한 창은 35개였다. 외부 활동 마스크를 쓴 327개와 합친 362개 각도 오차에서 최대 차이는 4.27×10⁻¹⁴° 미만이었고 10° 경계 판정은 모두 일치했다. 방위각 wrap 연산의 오류 가설을 이 자료에서 배제했다. 논문이 사용한 Task 2 녹음 14개 및 평가 프레임은 여전히 특정할 수 없다. [입력·함수 해시와 프레임 수](evidence/inputs/phase-organizer-window-errors.json) · [공식 평가 toolkit](https://github.com/cevers/sap_locata_eval/tree/2787cdabf21bc96453c0d4f3c66db9c9c9f40434)

SPATEX의 같은 복원 장면 500개에서 SI-SNRi는 CUDA 배치 2일 때 14.242165 dB, 공개 실행기의 기본 배치 8일 때 14.231036 dB였다. 배치 8의 논문 표 14.23 dB 대비 차이는 +0.001036 dB다. 저자가 공개한 장면별 CSV와 대조하면 평균 절대 차이는 0.027818 dB, 최대는 1.473587 dB다. 저자의 초기 릴리스는 논문의 2초 음원 생성 이후 생성 절차가 바뀌었다고 명시한다. 논문 WAV와 복원 WAV의 동일성은 미확인으로 남아 있다. [500개 장면과 7개 지표](evidence/inputs/spatex-recovered-table-comparison.json) · [초기 릴리스의 저자 설명](https://github.com/Wenanzhi/SPATEX/blob/9f9f2b5fe55ddbe15522a45d574526f368a05c48/docs/REPRODUCIBILITY.md) · [데모 원음 대조](evidence/inputs/spatex-recovered-demo-decodes.json)

PhaseCoder가 인용한 GI-DOAEnet의 원 논문 Table IV는 LOCATA NAO 12채널과 1–2화자를 명시한다. Table V의 PM 행에서 PhaseCoder가 전재한 6개 수치를 확인했다. GI는 VAD로 활성 화자 수를 제공하고 각 추정 방향과 정답의 순열을 평가한다. PhaseCoder 릴리스의 예제는 8채널에서 한 방위각을 꺼낸다. 주최 측 시각에 맞춘 31개 녹음에서 중첩 창 214개가 543개 활성 방향을 담고 있었다. 한 출력 방향을 여러 화자에 중복 배정해도 177개 창에서 모든 방향을 ±10° 이내에 담을 수 없었고 최소 246개 방향이 남는다. 두 논문의 다화자 평가가 동일하다는 전제는 이 비교로 지지되지 않는다. 저자의 중첩 프레임 처리 확인이 필요하다. [원 논문의 4.4절·표 IV–V](https://israelcohen.com/wp-content/uploads/2025/06/DNN-Based_Geometry-Invariant_DOA_Estimation_With_Microphone_Positional_Encoding_and_Complexity_Gradual_Training-1.pdf) · [녹음별 방향 수와 합성 경계 검증](evidence/inputs/phase-locata-overlap-targets.json)

GI 논문 식 (27)은 프레임 내 화자 평균 각도오차가 10° 이내인 프레임을 센다. 단일 연속 방향을 최적으로 선택해 모든 화자에 재사용해도 중첩 214창 중 157창은 이 기준을 충족할 수 없었다. 동일한 주최 측 마스크의 단일 활성 327창에서도 집계 법이 영향을 주었다. dev와 eval을 같은 비중으로 두고 각 분할 안에서 프레임을 합산하면 MAE 7.9437°·Acc@10 84.7687%, 각 녹음에 같은 비중을 주면 8.5588°·81.1801%였다. 두 수치는 같은 고정 출력을 사용한 진단이다. [각도 범위·집계별 분모와 결과](evidence/inputs/phase-locata-overlap-targets.json)

SPATEX의 초기 저자 배포에 보존된 학습 구성 두 개는 활동 손실 계수에서 0.1과 0.0으로 다르다. 현재 배포의 가중치(epoch 85), 저자가 공개한 6초 고정 배열 원음과 정답을 고정해 평가 forward를 실행했다. 4채널 × 48,000샘플의 분리 출력은 전부 동일했다. 총 손실 차이 0.044100169는 가중 활동 BCE 0.044100168로 설명됐다. 이 시험은 공개 가중치를 쓸 때의 추론 효과만 측정한다. 과거 학습이 달랐을 경우의 결과나 500장면의 동일성은 확인할 수 없다. [두 구성·가중치·원음·분리파형 해시](evidence/inputs/spatex-activity-objective-control.json)

## LS-EEND와 나머지 모델

LS-EEND 논문 Table VII의 같은 행에서 일반 DER과 정답 발화 구간(oracle SAD) 적용 DER을 읽어 두 지표의 변화량을 검산했다. 개발 18회와 평가 16회의 원음 SHA-256, 각 환경의 posterior와 마스크 해시를 대조했다. 공식 함수의 두 동작을 나누어 동일한 화자 확률에 적용했다. 무음의 예측 제거만으로 dev/test DER은 1.8958/1.3938%p, 놓친 발화 프레임의 최상위 화자 복구만으로 1.7504/2.2214%p 개선됐다. 두 동작을 함께 적용한 개선 폭은 3.6461/3.6152%p로 논문의 4.23/4.10%p보다 0.5839/0.4848%p 작았다. 별도의 SoX 입력에서도 개선 폭은 3.6660/3.6110%p로 차이가 남았다. 두 환경의 전체 원시 추론에 대한 일반·oracle 채점 구성요소를 모두 재현했다. 저자의 중간 출력과 원래 8 kHz 변환본을 확보하지 못해 남은 차이가 발생한 첫 단계는 확정할 수 없다. [최소 샘플](evidence/inputs/lseend-oracle-effect-pilot.json) · [34회 원음·환경별 해시와 오류 분해](evidence/inputs/lseend-oracle-effect.json)

진단 코드 검증 과정에서 같은 구간을 두 화자가 공유할 때 좌표를 Python 정수로 바꾸면 pyannote의 기본 track 하나가 덮어써지는 사례를 확인했다. 저자의 torch scalar 좌표를 쓰면 두 track이 유지된다. EN2002a에서 원래 진단이 누락한 100 ms 화자 프레임 5개를 바로잡자, 독립적으로 집계한 confusion·false alarm·miss와 정답 시간이 기존 공식 채점과 일치했다. 저자가 배포한 CPython 3.9 bytecode의 오프라인 데이터셋 초기화와 전체 레이블 생성 함수도 최초 배포와 고정 버전 소스 양쪽에 일치했다. 기존 A/B DER과 PASS 판정에는 변동이 없다. [동일 구간 대조 실험](tools/verify_lseend_sad_effect.py) · [배포 bytecode 대조](evidence/inputs/lseend-official-compiled-evaluation.json)

DiCoW AMI IHM에서 환경 A가 교정된 추정 화자 입력으로 16개 회의 전체를 마쳤다. EMMA scorer와 공식 디코더 양쪽에서 tcpWER 15.255633%, 오류 13,711개, 정답 89,875단어로 공개 15.2%와 +0.055633%p 차이다. 이전 매핑으로 완료한 회의는 EN2002a·b 두 개다. 이 두 원음에서 `-1`에 매핑됐던 추정 화자에서 복원된 단어는 21개·19개다. 두 회의 총삽입은 505→545, 치환은 982→981, 삭제는 1,412개로 같았다. 교정 전 두 회의의 결과와 교정 후 전체 16회의 결과를 서로 다른 모집단으로 표시했다. [교정 전후 동일 두 회의](evidence/inputs/dicow-direct-ihm-primary-prefix-2.json) · [공식 전체 EMMA 채점](evidence/inputs/dicow-ami-ihm-diar-direct-ctc-native-all-emma-score.json)

DiCoW의 원본 혼합음 19,860개에서 공개 EMMA 정답의 세션 순서와 동결한 입력 순서를 각각 공식 두 화자 배치에 적용했다. LibriSpeechMix 2인 2,620개와 Libri2Mix clean·noisy 각 3,000개의 정답 화자 조건에서는 항상 한 혼합음의 두 화자가 유일한 배치다. 세 조건 모두 네이티브 dataset의 실제 인덱싱 결과 8,620배치까지 일치했다. 이 세 조건에는 저자 파일의 원래 *세션 간* 순서를 모르더라도 배치 구성의 모호성이 없다. 추정 화자는 녹음마다 수가 바뀐다. Libri2Mix noisy·clean의 경우 두 순서 사이에 배치 구성이 다른 사례가 1,703개와 919개였다. 공개 정답의 행 순서만으로는 원래 디코딩 순서를 확정할 수 없다. [일곱 분할과 두 화자 조건의 배치 검산](evidence/inputs/dicow-mixture-pair-membership.json)

DiCoW AMI SDM에서 정답에 매핑한 화자 이름을 직접 예측한 이름으로 복원한 뒤 환경 A가 원음 16개 회의 전체를 완료했다. 공개값 18.6%에 대해 tcpWER이 18.191933%에서 18.581363%로 변했다. 정답은 두 실행 모두 89,875단어다. 삽입은 3,310→3,660개, 삭제는 7,201→7,198개, 치환은 5,839→5,842개였다. 순증한 350개 오류 중 349개가 이전에 매핑되지 않은 화자가 있던 여섯 회의에서 발생했다. 공개 EMMA scorer와 공식 코드의 오류 수가 16,700개로 일치했다. [16개 회의의 수정 전후 집계](evidence/inputs/dicow-direct-sdm-primary-full.json) · [EMMA 원본 채점](evidence/inputs/dicow-ami-sdm-diar-direct-ctc-native-all-emma-score.json)

ArrayDPS Table 7의 무처리 혼합음 대조에서 PESQ가 값을 반환하지 않은 두 사례를 설치된 PESQ 0.0.4 바이너리 내부까지 추적했다. 인덱스 2123의 세 번째 정답은 자기 자신과 비교해도 검출된 발화가 80 ms로 최소 200 ms에 못 미쳤다. 인덱스 2237의 첫 번째 정답은 자기 비교에서 4.548638점이었지만, 혼합음과 비교하면 지연 추정이 −1.144초였다. 최소 길이를 충족하는 340 ms 구간이 정렬 경계 밖에 있었고 남은 두 구간은 72 ms와 196 ms였다. 두 환경에서 여섯 대조의 내부 구간·판정·점수가 일치했다. 예측 분리음은 정렬 결과가 달라질 수 있다. 해당 혼합음 기준의 전체 PESQ와 논문에서 사용한 오류 처리 정책은 미확정이다. [두 원음 쌍의 C 함수 추적](evidence/inputs/arraydps-pesq-vad-trace.json) · [독립 설치에서 재검산](evidence/inputs/arraydps-pesq-vad-trace-independent.json) · [배포 버전의 발화 검출 코드](https://github.com/ludlows/PESQ/blob/12e50a123643960795e4f6ee08b9dbcb53601b51/pesq/pesqmod.c)

DiCoW의 EN2002c 265.933초부터 30초 동안은 입력 파형·로그멜·첫 화자 조건층(FDDT) 직전까지가 같았다. 수정 전후 차이는 이 층의 50프레임, 64,000개 값에서 처음 발생했다. 32개 인코더 층을 지나 1,500프레임 전체가 달라졌다. 기존 CTC 최빈값은 375프레임 모두 공백이었고 교정 후 한 프레임에서 토큰 19650이 나왔다. 첫 디코더 단계의 logit 51,866개도 달라졌다. EN2002a의 대조 구간은 같은 여섯 관찰 지점에서 비트 단위로 일치했다. 같은 대조 회의의 공식 GPU 전체 디코딩에서는 물리적 화자를 대응시킨 609개 시간표시 전사가 수정 전후 모두 같았고 단어 오류는 각각 2,112/7,864였다. 전체 16회 점수는 별도로 집계한다. [공식 소스·가중치·원음·단계별 해시 및 전체 회의 결과](evidence/inputs/dicow-direct-encoder-control.json)

LS-EEND의 공식 AMI 입력은 8 kHz다. SoX 조건에서 test와 dev의 DER 차이는 각각 +0.3701, +0.3166%p다. 개발 녹음의 대조에서 기본 dither가 바꾼 화자 결정 900개 중 889개가 dither를 끄면 원래 결정으로 돌아갔다. 저자 변환본과 필터는 확인되지 않았다. 오차가 작은 설정을 채택하지 않았다. [208개 커밋 조사](evidence/inputs/lseend-ami-release-history.json) · [개발 녹음 대조](evidence/inputs/lseend-ami-dither-decisions.json) · [공식 test step 채점](evidence/inputs/lseend-ami-upstream-sox-test.json)

개발 녹음 TS3004a의 원음과 공식 feature 함수를 고정하고 SoX dither 유무만 바꾸었다. 3,094,190개 log-mel 값에서 하한을 넘나든 값은 하나였고, 가장 큰 차이(1.111389)는 하한보다 높은 3,281–3,969 Hz 대역에서 발생했다. 달라진 화자별 판정 892개 중 874개는 정답에 발화가 있는 프레임에서 발생했다. 이 결과로 이 녹음에서의 변환 민감도를 확인했다. 저자의 원음과 직접 대조하기 전에는 전체 DER 격차 중 dither의 기여도를 산출할 수 없다. [waveform·feature·모델 입력 검산](evidence/inputs/lseend-ami-dither-front-end-stages.json)

DiCoW AMI IHM은 공개 dataset의 녹음·화자 순서를 복원하고, 평가 로더와 동일하게 두 화자씩 배치하며 회의 경계에서도 다음 회의의 첫 화자를 이어 붙였다. 두 환경에서 89,875단어 중 오류 9,871개로 tcpWER 10.98303%였다. 이 PASS는 10:33 기준에 포함된다. [배치 구성](evidence/inputs/dicow-native-batch-order.json) · [16개 회의의 독립 결과](evidence/inputs/dicow-ami-ihm-oracle-native-paired.json)

DiCoW AMI SDM 추정 화자 조건에서 원음과 DiariZen RTTM 다음 단계의 오류를 확인했다. 로컬 변환기는 예측 화자를 정답에 매핑한 별도 cutset을 디코더에 전달했다. 저자의 EMMA 제출 코드는 10개 평가 split 모두에서 직접 변환한 RTTM cutset을 읽는다. 혼합음 7개에서 함께 만드는 정렬본은 별도 파일에 저장된다. 이 차이는 정답 화자 구간 조건에 영향을 주지 않는다. [공식 diarize.sh](https://github.com/BUTSpeechFIT/TS-ASR-Whisper/blob/4f100c039dd14e4a329afb9e5159eba70bd634aa/scripts/diarize.sh#L61-L106) · [공식 EMMA 실행](https://github.com/BUTSpeechFIT/TS-ASR-Whisper/blob/4f100c039dd14e4a329afb9e5159eba70bd634aa/scripts/create_emma_submission_dicow.sh#L75-L85)

수정 전 두 환경에서 16개 전사가 동일했고, native와 EMMA 모두 89,875단어에서 삽입 3,310개, 삭제 7,201개, 치환 5,839개를 셌다. tcpWER 18.191933%와 공개값 18.6%의 차이 −0.408067%p는 진단값으로 보존했다. 수정 후에는 각 환경이 원음에서 독립 생성한 RTTM을 공식 변환기에 넘겼다. 8,323개 구간의 시각·길이·화자 ID가 각 RTTM과 일치했다. 16개 회의 모두 물리적 화자의 처리 순서 또는 수가 바뀌었고 6개 회의에 기존 코드가 `-1`로 치환한 화자가 있었다. EN2002c의 265.933초부터 30초 동안 이 화자의 활성 프레임은 0에서 50개가 됐다. 대조 회의 EN2002a에서는 대응하는 화자의 활성 프레임이 두 방식 모두 684개이고 마스크가 완전히 같았다. EN2002b 전체의 경우 DiariZen 기본 배치 32와 배치 4의 두 설치에서 입력 및 RTTM 해시가 같았다. [회의별 대응과 마스크 검증](evidence/inputs/dicow-direct-predicted-ids.json) · [기존 양쪽 원음 실행](evidence/inputs/dicow-ami-sdm-diar-native-paired.json)

논문 제출 전날 저자가 게시한 스크립트 두 개와 현재 고정한 버전의 바이트가 일치했다. 공식 변환기를 기존 원음 추론의 예측 RTTM에 적용해 10개 전체 분할 20,052건의 cutset을 복구했다. 기존 방식과 비교하면 녹음 8,949건에서 물리적 화자의 순서 또는 수가 다르고, 72건에서 정답에 매핑되지 않은 예측 화자가 있었다. AMI SDM의 디코더 입력은 68개에서 69개 화자 예제로 바뀌었다. 별도 Hydra 예시에는 잡음 혼합 2종에 정렬·외부 등록 파일명이 남아 있다. 여기서는 공개 EMMA 제출 스크립트가 지정한 파일명을 따르며 저자의 비공개 실행 manifest는 확인되지 않았다. 같은 원음의 화자 조건을 고친 것이며 완료된 ASR 평가 수에는 추가하지 않았다. [전체 분할 비교](evidence/inputs/dicow-direct-predicted-roster.json) · [제출 시점 소스 해시](evidence/inputs/dicow-diar-scripts-at-submission.json)

DiCoW AMI SDM 정답 화자 구간 조건이 두 환경의 원음 16회에서 모두 tcpWER 14.430042%로 PASS했다. 공개값 14.5%와의 차이는 −0.069958%p로 사전 허용 오차 ±0.1%p 이내다. 독립 설치 B는 32배치를 모두 직접 추론했고 A와 전사 16개가 바이트 단위로 일치했다. 양쪽 모두 89,875단어에서 삽입 2,095개, 삭제 4,586개, 치환 6,288개로 총 오류 12,969개다. 같은 원음·정답에서 DiariZen 구간을 사용하면 오류가 3,381개 증가했다. 삽입 +1,215개, 삭제 +2,615개, 치환 −449개다. 공식 매핑 코드는 대응하지 않는 화자 라벨을 `-1`로 합친다. 실제 6회의 해당 구간에서 원본 로더를 호출하니 `-1`의 target 및 overlap 채널은 모두 0이었다. `-1` 화자 앞으로 출력된 단어는 EN2002c의 4개였고 나머지 5회에는 없었다. 화자별 배치 수도 32개에서 34개로 달라진다. 이는 로컬의 두 공식 평가 조건 간 관측이며, DiariZen 조건의 논문 대비 −0.408067%p 중 어느 부분이 저자 실행과 다른지는 미확인이다. [16개 원음·회의별 오류·실제 mask](evidence/inputs/dicow-ami-sdm-conditioning-full.json) · [정답 구간 양쪽 전사·공식 EMMA 검산](evidence/inputs/dicow-ami-sdm-oracle-native-paired.json)

EMMA의 공개 이력 49개를 논문 제출 시각과 대조했다. AMI 정답을 24회에서 16회로 바꾼 변경은 2025년 7월에 이미 적용됐다. 논문 제출 당시 커밋 `9c945478d`와 현재 고정 커밋 `8a0516cc6`에서 AMI의 두 마이크·두 화자 구간 조건의 정답, 채점 코드와 정규화 코드가 바이트 단위로 같았다. TS-ASR은 MeetEval 0.4.2를 고정했고, EMMA는 버전을 지정하지 않았다. 논문 제출 당시 PyPI 최신 0.4.3을 별도 설치해 EN2002a와 세 전체 조건을 재채점했다. SDM 정답 구간 12,969개, SDM DiariZen 구간 16,350개, IHM 정답 구간 9,871개의 오류 수와 삽입·삭제·치환이 0.4.2와 모두 일치했다. 따라서 이 버전 차이로 SDM DiariZen의 불일치를 설명할 수 없다. 이력 49개와 공개 순위표에서 DiCoW v3.3의 회의별 제출 전사는 확보하지 못했다. [발표 시점 코드·정답 이력](evidence/inputs/dicow-emma-publication-history.json) · [검산한 0.4.3 빌드](evidence/inputs/meeteval-043-build.json) · [전체 SDM DiariZen 재채점](evidence/inputs/dicow-ami-sdm-diar-ctc-native-all-emma-meeteval-043.json)

Dixtral은 원본 19,512개 장치·문항 입력과 공식 4문항 배치를 확정했다. Summary가 속한 배치 1,516개는 동반 문항을 포함해 6,064개 입력이다. 개별 문항 기준 ROUGE-L 38.2755는 진단값이다. ArrayDPS는 MERL 2·3화자 각각 3,000개에 대한 400-step 분리와 5회 시행이 필요하다. 완료한 시험 파형과 비용은 별도 표에 기록했다. DiariZen·Community-1의 기간별 불일치·실행 근거는 아래 조건 ID로 조회할 수 있다. [Dixtral manifest](evidence/inputs/dixtral-native-qa-full-protocol.json) · [연산 비용](compute_profile.md) · [149개 조건별 근거](official_protocol_manifest.json)

두 환경은 공식 4문항 배치 97개에서 총 388문항을 각각 추론했다. 배치마다 입력 cut, 설정과 답변을 대조했고 다른 답변은 0개였다. 두 환경에서 같은 배치의 생성 토큰을 검산한 뒤, 기본 배치가 GPU 메모리를 초과하는 환경 A의 복구 경로에 음향 인코더만 CPU에 대기시키는 방식을 추가했다. 전체 19,512문항 공식 점수는 아직 없다. [두 환경의 배치별 로그와 해시](evidence/inputs/dixtral-native-qa-paired-388.json) · [메모리 배치별 생성 토큰 대조](evidence/inputs/dixtral-audio-blocks-608.json)

Dixtral 환경 A가 그룹 01216의 두 번째 배치에서 GPU 메모리 356 MiB를 요청했을 때 가용량은 313.88 MiB였다. 환경 B는 음향 인코더 블록만 순서대로 올리는 방식으로 같은 그룹의 64문항을 149.01초에 완료했다. 앞서 검산한 두 설치의 원본 토큰·답변 대조를 근거로 전용 GPU에서는 두 환경 모두 이 배치 방식을 처음부터 사용하도록 고쳤다. 환경 A와 B의 완료 문항은 각각 388개와 452개였다. [실패 로그와 성공 배치](evidence/inputs/dixtral-resident-capacity-1216.json) · [완료 문항별 집계](evidence/inputs/dixtral-native-qa-progress-388-452.json)

14:07 KST에 환경 A도 같은 64문항을 완료했다. 디코더까지 이동한 A는 1,101.95초, 음향 인코더 블록만 이동한 B는 149.01초였다. 답변 64개와 prompt·padding을 포함한 토큰 366,960개, label 367,816개가 전부 일치했다. 전체 확인 범위는 환경당 452/19,512문항이며 요약 문항은 283개다. 두 배치 방식의 실측 시간 차이는 약 7.39배다. 전체 요약 점수는 아직 산출할 수 없다. [원음 기반 452문항 대조](evidence/inputs/dixtral-native-qa-paired-452.json) · [같은 16배치의 토큰·label과 실행 시간](evidence/inputs/dixtral-resident-capacity-1216.json)

Dixtral의 두 환경에서 같은 배치로 생성한 580문항 중 다섯 참조가 모두 있는 요약 프롬프트는 72개였다. 이 중 18개는 같은 화자·같은 프롬프트가 속한 배치에 따라 다른 답변을 냈다. 같은 배치 안의 반복 350쌍은 전부 일치했다. 원음에서 공식 collator로 다시 만든 첫 사례에서 0번과 4번 문항은 동일한 4,936개 입력 토큰, 음향 특징, 화자 mask를 받았다. 동반 3문항의 프롬프트가 달랐고 두 환경 모두 두 답변을 구분했다. 한 정답 문구만 바꾼 대조에서는 labels만 달라졌다. 채점 검증기를 수정해 원본 배치의 생성 텍스트와 정답 다섯 개에서 각 ROUGE-L을 다시 계산한다. 독립 구현의 360개 점수가 일치했고, 점수와 최댓값을 함께 바꿔 기존 검사를 통과하던 대조 건은 새 검사에서 거부됐다. 저자가 서로 다른 반복 답변 중 무엇을 평가했는지와 전체 분할 점수는 아직 확인되지 않았다. [배치 입력 해시와 문항별 검산](evidence/inputs/dixtral-native-summary-repetitions.json)

14:58 KST에 Dixtral 공식 네 문항 배치에서 A 580문항, B 644문항을 확인했다. 같은 배치의 580답변이 모두 일치했고 이 중 요약 문항은 363개다. 전체 19,512문항의 점수는 보류했다. [배치별 양쪽 출력 SHA-256](evidence/inputs/dixtral-native-qa-paired-580.json) · [종류별 완료 수](evidence/inputs/dixtral-native-qa-progress-580-644.json)

ArrayDPS 재시작 검사가 파형 해시와 seed는 확인하면서 어느 설치에서 추론했는지는 검증하지 않았다. 기존 원음 시행에 다른 설치의 실행 경로만 대입한 대조에서 이전 검사가 이를 수용했다. 실행기·채널 수와 부록의 diffusion 설정까지 대조하도록 수정했다. 완료 파형 196건에는 다른 설치나 진단 설정이 섞인 사례가 없었다. 두 환경의 수치나 PASS 집계는 바뀌지 않았다. [재시작 검증 코드](recipes/arraydps_spatial_benchmark.py) · [대조 조건과 196개 기록](evidence/inputs/arraydps-resume-environment-audit.json)

## Nemotron 독립 미통과 15개 조건

차이는 환경 A 실측에서 공개값을 뺀 값이다. 화자 수 SCA와 MAE는 두 환경의 공식 로그에 대조했다. 전체 정밀도, 각 회의 ID와 두 환경의 점수는 지표 원장과 RTTM 감사 파일에 있다.

| 입력 | Latency | DER 차이 (%p) | 공개 SCA → 실측 (%) | 공개 MAE → 실측 | 상태 |
|---|---:|---:|---:|---:|---|
| AliMeeting Test Near | 30.4 s | +0.0079 | 90.00 → 95.00 | 0.1000 → 0.0500 | PROTOCOL_UNVERIFIED |
| AliMeeting Test Near | 1.04 s | +0.0075 | 85.00 → 85.00 | 0.1500 → 0.1500 | PROTOCOL_UNVERIFIED |
| AliMeeting Test Near | 0.64 s | +0.0049 | 85.00 → 85.00 | 0.1500 → 0.1500 | PROTOCOL_UNVERIFIED |
| AliMeeting Test Near | 0.32 s | -0.0035 | 80.00 → 80.00 | 0.2000 → 0.2000 | PROTOCOL_UNVERIFIED |
| AMI Test SDM | 30.4 s | +0.2860 | 87.50 → 81.25 | 0.1250 → 0.1875 | MISMATCH |
| AMI Test SDM | 1.04 s | +0.0630 | 87.50 → 81.25 | 0.1250 → 0.2500 | MISMATCH |
| AMI Test SDM | 0.64 s | -0.3620 | 87.50 → 87.50 | 0.1250 → 0.1250 | MISMATCH |
| AMI Test SDM | 0.32 s | -0.0554 | 87.50 → 81.25 | 0.1250 → 0.1875 | MISMATCH |
| NOTSOFAR1 MHM | 30.4 s | +0.0718 | 93.75 → 93.75 | 0.0625 → 0.0625 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM | 1.04 s | -0.0767 | 79.37 → 78.75 | 0.2062 → 0.2125 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM | 0.64 s | +0.1073 | 79.37 → 80.00 | 0.2062 → 0.2000 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 MHM | 0.32 s | +0.0498 | 74.38 → 77.50 | 0.2687 → 0.2375 | PROTOCOL_UNVERIFIED |
| NOTSOFAR1 SC | 30.4 s | -0.0303 | 78.12 → 78.75 | 0.2188 → 0.2125 | MISMATCH |
| NOTSOFAR1 SC | 1.04 s | +0.1269 | 60.62 → 58.75 | 0.4062 → 0.4250 | MISMATCH |
| NOTSOFAR1 SC | 0.64 s | -0.0385 | 55.00 → 54.38 | 0.4625 → 0.4688 | MISMATCH |

## 독립 미통과 조건의 추적 ID

10:33에 두 환경의 지표가 있었던 미통과 조건 27개에는 Community-1 두 조건, Nemotron 15개, LS-EEND 네 개, DiariZen 두 개, SPATEX 두 개, MOSS Movies의 두 정답 조건이 포함된다. Movies는 원음 800개가 같고 정답 버전이 다르다. LS-EEND의 AMI 네 조건은 저자의 8 kHz 음원 또는 변환 절차를 확인해야 한다. MOSS Podcast는 이 27개 집계 밖에서 독립 원음 추론을 진행 중이다. [10:33 기준과 현재 조건별 측정치](master_evaluation.csv)

| 모델 | 데이터 | 조건 | 상태 | Condition ID |
|---|---|---|---|---|
| community | MSDWild few.val | collar 0, overlap included | MISMATCH | community-f71bf35e7f4007f1 |
| community | AVA-AVD test | collar 0, overlap included | MISMATCH | community-27fdb75882f746ef |
| nemotron | AliMeeting Test Near | 30.4 s | PROTOCOL_UNVERIFIED | nemotron-c20512e00ac555e4 |
| nemotron | AliMeeting Test Near | 1.04 s | PROTOCOL_UNVERIFIED | nemotron-173c46a5062ec608 |
| nemotron | AliMeeting Test Near | 0.64 s | PROTOCOL_UNVERIFIED | nemotron-b92ce2c82b19ad00 |
| nemotron | AliMeeting Test Near | 0.32 s | PROTOCOL_UNVERIFIED | nemotron-980e9de5afcfed42 |
| nemotron | AMI Test SDM | 30.4 s | MISMATCH | nemotron-0c2450f046c0805b |
| nemotron | AMI Test SDM | 1.04 s | MISMATCH | nemotron-a04ce34f7f1bab65 |
| nemotron | AMI Test SDM | 0.64 s | MISMATCH | nemotron-12d8d3e1c2ce1b05 |
| nemotron | AMI Test SDM | 0.32 s | MISMATCH | nemotron-302d0ae782bd5f43 |
| nemotron | NOTSOFAR1 MHM | 30.4 s | PROTOCOL_UNVERIFIED | nemotron-bd48ac285fbbaa18 |
| nemotron | NOTSOFAR1 MHM | 1.04 s | PROTOCOL_UNVERIFIED | nemotron-c09a3916d672345b |
| nemotron | NOTSOFAR1 MHM | 0.64 s | PROTOCOL_UNVERIFIED | nemotron-50177f91435ef301 |
| nemotron | NOTSOFAR1 MHM | 0.32 s | PROTOCOL_UNVERIFIED | nemotron-2aa52bfe374f2a1e |
| nemotron | NOTSOFAR1 SC | 30.4 s | MISMATCH | nemotron-d1267eb6cffa7388 |
| nemotron | NOTSOFAR1 SC | 1.04 s | MISMATCH | nemotron-d0df10fa4fc7e939 |
| nemotron | NOTSOFAR1 SC | 0.64 s | MISMATCH | nemotron-bb18921def635343 |
| lseend | AMI eval | mixed headsets, 8 kHz, no median filter | PROTOCOL_UNVERIFIED | lseend-ebca33e78dc8f386 |
| lseend | AMI dev | mixed headsets, 8 kHz, no median filter | PROTOCOL_UNVERIFIED | lseend-49fd1eb4f46c6c8c |
| lseend | AMI test | mixed headsets, 8 kHz, oracle SAD | PROTOCOL_UNVERIFIED | lseend-2f8fb340db162cd2 |
| lseend | AMI dev | mixed headsets, 8 kHz, oracle SAD | PROTOCOL_UNVERIFIED | lseend-352bdabdae57e8f5 |
| diarizen | AISHELL-4 test | WavLM Large 80%, 16 s, 2-speaker overlap | MISMATCH | diarizen-c7cfeb8de7c67844 |
| diarizen | AISHELL-4 test | WavLM Large 80%, 16 s, 4-speaker overlap | MISMATCH | diarizen-813b06cb41dc1837 |
| spatex | LibriSpeech test-clean, 500 generated mixtures | 4ch fixed | BLOCKED_ASSET | spatex-17bb419231e73579 |
| spatex | LibriSpeech test-clean, 500 generated mixtures | 2–8 matched | BLOCKED_ASSET | spatex-6d9b1c1a7c521169 |
| moss | Movies | Table 2, Movies prompt | PROTOCOL_UNVERIFIED | moss-dca7381e275bdefa |
| moss | Movies | Table 2, Movies prompt, untimed annotation | PROTOCOL_UNVERIFIED | moss-79e14296f17e27bd |

## RSL2019 개발 분할의 스테레오 녹음 한 건

공개 파일의 실제 길이(44,100 Hz에서 98,247샘플)는 겹치지 않는 250 ms 프레임 최대 8개다. 나머지 25,919개 녹음의 추론 및 네 WebRTC 발화 마스크를 각각 고정했다. 이 8개를 모두 추가 오답으로 처리해도 조건부 방향 추정 Acc@10의 하한은 모드별 97.6346%, 97.6478%, 98.3750%, 99.4674%다. 공개값 95.54%의 사전 허용 범위에 도달하려면 각각 오답 프레임이 최소 3,348개, 3,300개, 3,430개, 1,376개 더 필요하다. 공개 파일과 길이가 같은 한 건의 누락만으로는 이 진단 차이를 설명할 수 없다. 저자의 원래 4채널 녹음 길이와 실제 평가 마스크는 미확인이다. [공개 원음·양쪽 결과에서 계산한 범위](evidence/inputs/phase-rsl-stereo-coverage-bounds.json)

## DiCoW AMI IHM 추정 화자 독립 재현

11월 27일 20:58 KST에 독립 환경 B가 마지막 회의까지 디코딩과 채점을 마쳤다. 두 환경에서 원음으로 따로 추정한 DiariZen 구간 14,283개의 원래 화자 ID를 그대로 사용하는 입력 경로를 검증했다. 16개 회의 전사 파일이 두 설치에서 각각 생성됐고 전부 바이트 단위로 일치했다. 양쪽의 공식 EMMA 채점과 디코더 채점은 모두 정답 89,875단어, 삽입 3,056개, 삭제 6,307개, 치환 4,348개였다. tcpWER 15.255633%는 논문 15.2%와 +0.055633%p 차이로 사전 허용치 ±0.1%p를 충족한다. [입력 생성 근거](evidence/inputs/dicow-ihm-direct-diarization-pair.json) · [16개 회의별 두 환경 단어 오류](evidence/inputs/dicow-ami-ihm-diar-direct-native-paired.json)

## DiCoW AMI SDM 추정 화자 독립 재현

AMI IHM-mix 추정 화자 조건에서도 A와 B가 별도 설치에서 원음 16개를 각각 처리했다. 두 RTTM의 모든 14,283개 발화 구간에 대해 화자·시작·길이·채널을 공식 변환기의 출력과 비교했다. 압축을 푼 두 manifest가 바이트 단위로 같았고, 디코더에 입력되는 두 화자씩 37개 배치의 순서도 같았다. 이 검사는 전사 전 단계까지의 검증이다. [원음·RTTM·디코더 입력 해시](evidence/inputs/dicow-ihm-direct-diarization-pair.json)

18:52 KST에 환경 B가 교정된 화자 구간으로 16개 회의를 모두 마쳤다. A와 B가 각각 원음에서 생성한 전사 16개가 바이트 단위로 일치했다. 양쪽 모두 89,875단어에서 삽입 3,660개, 삭제 7,198개, 치환 5,842개로 오류가 16,700개였다. 양쪽의 공식 EMMA 채점과 TS-ASR 채점이 일치한다. tcpWER 18.581363%는 공개 18.6%와 −0.018637%p 차이로 사전 허용 오차 ±0.1%p 안에 들었다. 교정 전 18.191933%였으며, 화자 재매핑을 제거하자 두 환경 모두 순증한 단어 오류가 350개였다. 정답 화자 조건 두 개의 기존 판정도 유지됐다. [두 원음 실행의 회의별 전사·오류·모델 해시](evidence/inputs/dicow-ami-sdm-diar-direct-native-paired.json) · [독립 환경 수정 전후](evidence/inputs/dicow-direct-sdm-independent-full.json) · [공식 EMMA 교차 채점](evidence/inputs/dicow-independent-ami-sdm-diar-direct-native-all-emma-score.json)

## PhaseCoder의 무음 출력과 RSL2019 채점 분모

공식 예제에서처럼 방위각 헤드 38개 클래스 전체의 최댓값을 구한 뒤 마지막 무음 클래스가 나온 창을 제외했다. 같은 프레임과 클래스를 논문 부록 B의 각도 식으로 변환했다. 개발은 208,721개 창 중 183,210개에서 방향이 나와 MAE 4.62458°, Acc@10 97.79270%였다. 시험은 80개 녹음의 35,064개 창 중 11,841개에서 10.92518°, 82.74639%였다. 시험 공개값 11.63°, 82.31%와 차이는 −0.70482°, +0.43639%p다. 시험 녹음마다 같은 비중을 주면 11.15145°, 82.12867%이다. WebRTC 모드 0과 모델이 함께 방향·발화를 검출한 시험 창은 11,238개, 모델만 검출한 창은 603개, WebRTC만 검출한 창은 3,302개였다. 두 환경의 실제 posterior를 확인한 진단이며 논문의 발화 판정 규칙은 여전히 확인되지 않았다. [단일 녹음 대조](evidence/inputs/phase-rsl-source-class-pilot.json) · [양쪽 전체 실행·각도식·발화 마스크와 녹음별 집계](evidence/inputs/phase-rsl-source-class.json)

RSL2019 배포 자료의 100 cm·135° 수집 스크립트와 여섯 원발화 길이 표를 다른 위치에도 그대로 적용할 수 있는지 검증했다. 마지막 발화를 별도로 자르는 M003의 30번 문장을 제외한 실제 25,775개에서, 예상한 창 수와 두 독립 추론의 창 수가 일치한 경우는 1,954개였다. 모든 발화 길이가 맞는 위치는 144곳 중 9곳이었다. F001의 16번 문장은 100 cm·135°의 공개 4채널 원음에서 177,913샘플이지만, 이웃 130°와 140°에서는 각각 135,361샘플이다. 같은 마이크끼리 원음을 정렬하자 이웃 두 파형의 시작은 8 kHz에서 각각 5,841샘플, 5,792~5,793샘플 뒤에 위치했다. 따라서 이 스크립트 한 벌로 전체 녹음의 시작과 끝을 복구할 수 없다. [양쪽 원음별 창 수·4마이크 파형 대조](evidence/inputs/phase-rsl-duration-transfer.json)

## Dixtral NSF-QA 요약 채점과 Table 3 단일 화자 정답

NSF-QA 첫 회의에서 같은 요약 질문이 들어가는 원래 네 문항 배치 두 개를 복원했다. 대상의 4,936개 토큰, 위치, 접근 가능한 토큰 쌍 12,184,516개가 같았다. 동반 세 문항에만 패딩을 넣으면 Transformers 4.55.0이 명시적인 causal mask를 만들었다. 같은 질문 끝의 실제 58개 텍스트 토큰과 배포 체크포인트의 첫 계층으로 CPU BF16에서 대조했다. 대상의 query·key·value는 일치했지만 두 실행 경로에서 attention 출력 237,568개 중 67,407개가 달랐고 최대 절대 차이는 0.0009765625였다. 전체 원음의 GPU 생성 결과나 최종 ROUGE-L에 대한 기여량은 이 실험에서 측정하지 않았다. [두 원본 배치와 마스크](evidence/inputs/dixtral-native-summary-attention-masks.json) · [공식 가중치 첫 계층 대조](evidence/inputs/dixtral-native-summary-text-suffix.json)

NSF-QA에서 반복되는 동일 요약 질문이 실제 채점에도 영향을 주는지 검사했다. 두 환경의 출력이 일치한 900개 문항에서 다섯 회차를 모두 마친 화자·장치 112개를 전부 포함했다. 같은 다섯 정답을 고정하고 각 회차 답변의 최고 ROUGE-L을 계산하면 26개에서 답변이 달라졌고 그중 25개에서 점수가 달라졌다. 한 항목의 최대 회차 간 차이는 10.2701점이었다. 112개 항목에서 일률적으로 첫째부터 다섯째 회차를 사용한 평균은 각각 38.6519, 38.4772, 38.4423, 38.4423, 38.4875점이다. 저자가 사용한 반복 답변 선택 방식은 미확인이다. 이 진단에서는 다섯 회차 모두를 보존했다. [양쪽 원음 실행과 112개 항목별 점수](evidence/inputs/dixtral-summary-repeat-score-sensitivity.json)

LibriSpeechMix 단일 화자 2,620개 전체의 FLAC과 LibriSpeech 배포본 원문을 검증했다. 공식 Dixtral 분할의 문장을 순서대로 이은 결과와 허가된 원배포 정답은 모든 녹음에서 일치했다. 공식 정규화 뒤에도 각각 53,116단어로 동일했다. 실제로 A와 B가 독립 추론을 마친 같은 256개에서, 화자 한 명의 단어 편집거리를 별도로 계산하면 양쪽 모두 5,964단어 중 오류 109개였다. 공식 cpWER의 녹음별 오류 수와 모두 같았고 두 환경 전사 256개의 SHA-256도 일치했다. 이 수치는 부분 채점 검산이며 전체 분할 점수는 아직 없다. [원음 두 개의 최소 대조](evidence/inputs/dixtral-lsmix1-references-2.json) · [전체 정답과 256개 독립 전사의 추적 기록](evidence/inputs/dixtral-lsmix1-references-256.json)

## LS-EEND 초기 릴리스와 스트리밍 릴리스의 AMI 디코더

저자의 초기 커밋 `abb1e530`은 PyTorch TransformerEncoder 안에 attractor 층을 보관하고 고정 커밋 `adcdde13`은 각 층을 직접 순회한다. 두 Git 트리에서 모델 코드를 별도로 가져와 같은 AMI 가중치를 각 버전의 전체 상태 키로 엄격하게 읽었다. PyTorch 1.13.0 CPU에서 AMI 개발 회의 IS1008a의 128프레임으로 먼저 확인하고 같은 회의 전체 9,438프레임으로 확대했다. 화자 활동 로짓 56,628개와 임베딩·attractor 값이 전부 비트 단위로 일치했다. 이 회의에서 디코더 개정에 따른 화자 판정 변화는 0개다. 저자가 실제 사용한 8 kHz 음원과 전처리 설정은 여전히 확인이 필요하다. [128프레임 대조](evidence/inputs/lseend-decoder-revisions-pilot.json) · [개발 회의 전체와 버전별 소스·가중치 해시](evidence/inputs/lseend-decoder-revisions-dev-meeting.json)

## 10:33 KST 이후 조건 상태

<!-- condition comparison starts -->

| Model | Total | Measured | Independent | Previous PASS | Current PASS | New PASS | Revoked PASS | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| community | 12 | 8 | 8 | 3 | 7 | 4 | 0 | PARTIALLY_REPRODUCED |
| diarizen | 16 | 14 | 14 | 8 | 13 | 5 | 0 | PARTIALLY_REPRODUCED |
| dicow | 20 | 13 | 12 | 1 | 12 | 11 | 0 | PARTIALLY_REPRODUCED |
| nemotron | 32 | 24 | 17 | 8 | 11 | 4 | 1 | PARTIALLY_REPRODUCED |
| lseend | 17 | 4 | 4 | 0 | 3 | 3 | 0 | PARTIALLY_REPRODUCED |
| moss | 5 | 3 | 2 | 0 | 0 | 0 | 0 | NOT_REPRODUCED |
| spatex | 12 | 6 | 3 | 0 | 0 | 0 | 0 | BLOCKED |
| dixtral | 10 | 6 | 3 | 0 | 3 | 3 | 0 | PARTIALLY_REPRODUCED |
| phasecoder | 7 | 0 | 0 | 0 | 0 | 0 | 0 | BLOCKED |
| arraydps | 18 | 0 | 0 | 0 | 0 | 0 | 0 | NOT_REPRODUCED |
| 전체 | 149 | 78 | 63 | 20 | 49 | 30 | 1 | 전체 조건 통과 모델 0/10 |

엄격한 통과율은 32.89%다. ArrayDPS를 제외한 9종은 49/131(37.40%)이다. 기준 시점의 독립 미통과 27개 중 새로 PASS로 전환한 조건은 9개다.

<!-- condition comparison ends -->

12:03 KST에 DiariZen 2화자 중첩 체크포인트의 두 번째 환경이 RAMC 시험 녹음 43개 전부의 원음 추론과 평가를 마쳤다. 배포처 변환기가 만든 RTTM으로 두 환경 모두 DER 11.516135%를 얻었다. 논문 11.0%와의 차이는 +0.516135%p다. 평가 구간을 고정하고 대화 참가자 두 명만 정답에 포함하면 두 환경 모두 11.039245%가 된다. 차이 0.476890%p는 정답 표식 처리에서 발생했다. 저자의 표식 처리 근거가 없어 이 조건의 상태는 `PROTOCOL_UNVERIFIED`다. [환경 A](evidence/inputs/diarizen-ramc-label-control-full.json) · [환경 B](evidence/inputs/diarizen-independent-ramc-label-control-full.json) · [RAMC 원 논문](https://www.isca-archive.org/interspeech_2022/yang22h_interspeech.pdf)

11:12 KST 재부팅 뒤 공식 배포 해시로 MSDWild 490개 WAV, RAMC 43개 녹음과 정답, VoxConverse 232개 WAV를 복구했다. 백업에서는 원본 데이터 파일만 읽었다. 이전 구현·예측을 평가에 가져오지 않았다. RAMC 압축 파일은 고정 HF LFS SHA-256과 일치했고, 각 원본 멤버는 OpenSLR origin과 별도로 대조했다. 재부팅 당시 완료된 결과 파일이 없던 Nemotron 실행은 이전 시도와 로그를 보존할 수 있도록 재개 코드를 수정했다. [RAMC 원본 멤버 검산](evidence/inputs/ramc-postboot-publisher-files.json) · [복구 구현](tools/restore_ramc_test.py)

스냅샷을 다시 열어 보관 파일 60,513개와 외부 출력 16,240개의 무결성을 확인했다. 19개 공식 구성 파일은 Git blob 또는 고정 HF snapshot과 바이트 단위로 대조해 manifest에 포함했다. [재부팅 후 검산 기록](evidence/inputs/kernel-reboot-input-recovery.json) · [구성 파일과 condition ID](official_protocol_manifest.json)


14:56 KST 증거 스냅샷부터 Git에는 바뀐 멤버만 압축해 추가한다. 이전 48MiB 누적 파일은 SHA-256을 고정했다. 첫 증분은 바뀌거나 새로 생긴 574개 멤버, 1,190,768바이트였다. 전체 보관 멤버 64,168개와 외부 출력 17,098개의 SHA-256 검산 및 기존 복원 도구의 데이터 manifest 다섯 개 대조를 마쳤다. 같은 공식 소스의 중복된 읽기 전용 Git pack 3개는 앞뒤 무결성 검증 후 하드링크로 보존해 72,896,512바이트를 회수했다. [파일 색인](evidence/execution-members.json) · [고정 압축 파일 해시](evidence/execution-overlay-base.json) · [원본 Git pack별 SHA-256](evidence/inputs/source-pack-storage-verification.json)

## SPATEX 공개 데모와 2초 평가 장면의 첫 입력 차이

저자 배포 데모의 fixed 000000, matched 000009, unmatched 000002를 같은 원본 FLAC 네 개, 같은 순서와 복원한 장면별 난수 seed로 비교했다. 배포 데이터 로더가 실제로 고른 자르기 시작점과 난수 상태를 기록했다. matched의 표적 음성 시작은 2초 생성에서 8,383샘플, 6초에서 0샘플이었다. unmatched는 각각 7,378샘플과 0샘플이었다. 그 뒤의 배열 생성도 달라졌다. 저자 Git 커밋 `9f9f2b5f`의 2초 결과 CSV는 unmatched 000002에 마이크 4개를 기록하고, 저자 6초 데모는 8채널이다. 세 데모 각각의 첫 마이크에서 가능한 모든 연속 2초 구간 32,001개를 확인해도 복원한 혼합음이나 표적과 정확히 일치한 곳은 없었다. 교정한 unmatched 생성기의 마이크 수는 저자 표 500개와 모두 맞지만 원본 2초 파형은 미확보다. [고정 배열](evidence/inputs/spatex-demo-duration-fixed.json) · [matched](evidence/inputs/spatex-demo-duration-matched.json) · [unmatched](evidence/inputs/spatex-demo-duration-unmatched.json) · [500개 배열 수 검산](evidence/inputs/spatex-unmatched-geometry-roster-500.json)

## PhaseCoder의 RSL2019 위치별 원발화 길이 검산

100 cm 여섯 위치에서 배포본의 해당 위치 자르기 스크립트와 같은 디렉터리에서 확보한 원발화 길이표 23개를 대조했다. 동일 화자에 대해 서로 다른 위치에서 읽은 길이 벡터의 해시는 일치했다. 스크립트의 길이로 계산한 250 ms 창 개수는 비교 가능한 685개 녹음 모두 두 독립 디코더의 실제 창 개수와 같았고, 보존된 원본 네 개에서 샘플 길이까지 일치했다. 마지막 M003 발화는 원 녹음 끝까지 자르므로 길이표 대조에서 제외했다. 이 스크립트가 설명하는 범위는 발화 파일의 양 끝이다. 내부에서 어떤 창을 무음으로 제외했는지와 논문의 점수 집계 방식은 미확인이다. [위치별 파일·해시와 두 환경 실측](evidence/inputs/phase-rsl-utterance-generation-available.json) · [144개 위치로 같은 길이를 전용한 음성 대조](evidence/inputs/phase-rsl-duration-transfer.json)

## Dixtral 단일 화자·다중 화자 입력과 코드 버전

AMI SDM 원 WAV 16개를 직접 열어 독립 PCM 판독기와 공식 장문 로더를 대조했다. 110개 평가 조각에 입력된 521,988,864개 샘플이 개별 원음 범위와 모두 같았다. 11,589개 발화의 전체 회의 기준 정수 샘플 좌표와 배포본의 실수 시간 연산을 비교하면 44개 발화에서 경계가 바뀌었다. 423개 표적 화자 입력의 6,702,000프레임 중 결과 클래스가 달라진 80개는 모두 경계에 있었다. [전체 입력·원음 해시](evidence/inputs/dixtral-ami-inputs-full.json)

가중치 두 파일을 공개한 6월 3일 커밋 `41554075`의 LFS SHA-256과 고정 가중치가 일치한다. 당시 공개 코드 `874450d0`은 각 20 ms 창에서 활성 샘플의 비율을 계산했다. 6월 10일 커밋 `2ccd4972`은 경계에 걸치는 창을 활성으로 처리하도록 바꿨다. 논문 제출 시점의 `4aefd43d`와 현재 고정 릴리스의 해당 함수는 같다. 같은 Lhotse 1.28.0에서 두 원본 함수를 직접 실행한 결과다. 아래 분모는 각 화자의 패딩을 포함한 입력 프레임 수다. 중복 화자 요청은 해당 화자별로 각각 계산한다. [공식 Git·가중치 이력 및 해시](evidence/inputs/dixtral-mask-history-origins.json)

| 평가 입력 | 화자 입력 수 | 두 소스가 다르게 처리한 프레임 | 온전히 원음에 속한 프레임에서의 차이 |
|---|---:|---:|---:|
| AMI SDM | 423 | 29,258 / 6,702,000 | 29,254 |
| NOTSOFAR-1 | 758 | 92,922 / 14,700,000 | 92,902 |
| LibriSpeechMix 1화자 | 2,620 | 1,938 / 3,943,500 | 0 |
| LibriSpeechMix 2화자 | 5,240 | 14,338 / 8,013,000 | 9,406 |
| LibriSpeechMix 3화자 | 7,860 | 25,343 / 12,411,000 | 17,594 |

NOTSOFAR의 758개 화자 마스크는 같은 화자의 NSF-QA 요약 입력과도 대조했다. 단일 화자의 현재 로더는 일부라도 원음을 포함한 973,579개 프레임 전부에 표적을 표시한다. 가중치 공개 당시 구현과 차이 나는 지점은 원음 끝의 부분 프레임 또는 패딩이다. AMI 첫 공식 배치의 첫 30초를 CPU BF16으로 처리하면 실제 체크포인트의 합성곱 출력이 같고, 첫 화자 변환(FDDT)에서 4프레임·5,081개 값이 달라진다. 첫 단일 화자 원음에서도 1프레임·1,280개 값이 달랐다. [AMI 두 소스 대조](evidence/inputs/dixtral-ami-sdm-mask-history-full.json) · [NSF의 ASR·QA 마스크](evidence/inputs/dixtral-nsf-mask-history-full.json) · [단일 화자](evidence/inputs/dixtral-lsmix-1-mask-history-full.json) · [AMI 체크포인트 중간값](evidence/inputs/dixtral-ami-sdm-mask-encoder.json)

기존에 원음을 검증한 LibriSpeechMix 2·3화자 예시 1개씩을 고정했다. 각 예시에서 같은 두 소스를 CPU BF16으로 각각 끝까지 실행했다. 현재 소스로 다시 만든 전사는 기존 CPU 실행과도 일치했다. 과거 마스크를 적용해도 전사는 두 예시 모두 바이트 단위로 같았고, 각각 45단어 중 1개 오류와 52단어 중 2개 오류였다. 학술 결과 계산에 쓰인 비공개 작업 트리나 전체 점수에 대한 효과는 이 실험으로 확정할 수 없다. [2화자 전사·실행](evidence/inputs/dixtral-lsmix-2-mask-decoding.json) · [3화자 전사·실행](evidence/inputs/dixtral-lsmix-3-mask-decoding.json)

## Dixtral NSF-QA에서 같은 화자의 요약이 달라진 최초 단계

공식 네 문항 배치 두 개에 들어간 첫 회의 Linda의 동일 요약 질문을 RTX 5080에서 원음부터 실행했다. 여덟 답변 전부가 두 기존 설치의 원음 결과와 각각 일치했다. 대상의 첫 계층 입력, 회전 위치 임베딩, query·key·value는 같았다. 한 배치는 명시적 마스크 없이 8개 KV 헤드의 grouped-query attention을 사용했고, 동반 질문에 패딩이 있는 다른 배치는 32헤드와 명시적 인과 마스크를 사용했다. 같은 대상에서 처음 관측된 차이는 SDPA 출력이었다. 첫 토큰의 로짓부터 차이가 났지만 처음 39개 선택은 같았다. 40번째에서 한쪽 상위 두 로짓은 15.5625로 동률이었고 토큰 4625가 선택됐다. 다른 쪽에서는 15.5와 15.4375로 토큰 10656이 선택됐다. 정답 다섯 개를 고정한 최고 ROUGE-L은 58.6667점과 61.9718점으로 3.3052점 차이였다. 전체 데이터셋에서 저자가 사용한 반복 답변 선택 방식은 미확인이다. [GPU 중간값과 다섯 정답 재채점](evidence/inputs/dixtral-native-summary-attention-gpu.json)

## MOSS Podcast의 입력과 조기 종료, LS-EEND AMI의 정답 구간

MOSS Podcast 25편의 전체 원음을 Transformers와 SGLang-Omni의 공개 요청 처리기로 각각 읽었다. 2,234개 음향 청크의 길이, 883,264개 논리적 입력 토큰과 모든 FP32 Mel 특징이 일치했다. 독립 추론한 `val_000011`에서 두 설치의 전사와 구간이 일치했다. B의 원래 모델 출력에서 종료 토큰이 1위(확률 0.619401)였고 실제로 그 토큰을 생성했다. 생성한 토큰은 16,354개이며 당시 출력 예산은 49,182개, 문맥에는 77,247자리가 남았다. 마지막으로 정답과 대응한 발화 뒤 975.52초와 13,909글자가 빠졌다. 바로 앞의 완전 전사 대조 녹음에서는 종료 토큰 확률이 0.999998이고 마지막 대응 발화 뒤 누락이 없었다. 이 두 녹음의 비교로 11번의 원인이 **생성 단계의 조기 종료**임을 확인했다. 논문 당시 같은 녹음의 출력과 장시간 디코딩 설정은 미확인이다. [두 백엔드 전체 입력](evidence/inputs/moss-podcast-native-request-full.json) · [A/B 원음과 B의 종료 시점 logits](evidence/inputs/moss-podcast-terminal-paired-episodes.json) · [관측 코드 대조](evidence/inputs/moss-terminal-history-pilot.json)

LS-EEND의 AMI dev/test 34개 회의에서 Edinburgh 1.6.1·1.6.2 및 OpenSLR 1.6.1 원배포본을 대조했다. Edinburgh 두 버전의 5,158개 파일 중 라이선스만 바뀌었고 OpenSLR의 1.6.1은 전체 구성 파일의 SHA-256이 Edinburgh 1.6.1과 일치했다. XML의 화자별 발화 단어 183,256개에서 복원한 16,157개 구간의 양 끝점과 화자가 현재 사용한 RTTM과 전부 일치했다. 선행 EEND의 CALLHOME 준비 코드를 고정 AMI RTTM에 직접 적용하면 2개 구간의 시각 표기가 바뀌나 26,672,500개 프레임·화자 레이블에서 차이는 0개였다. 변경된 시각 주변의 실제 8 kHz 원음 창에서도 공식 특징 함수의 레이블과 스펙트럼이 일치했다. 현재 AMI 점수차를 이 두 가지 정답 처리 차이로 설명할 수 없다. 저자의 실제 AMI 8 kHz 입력은 미확인이다. [원배포본과 RTTM 대조](evidence/inputs/lseend-ami-manual-full.json) · [공식 변환 코드 대조](evidence/inputs/lseend-ami-segment-conversion-full.json)

## Dixtral의 AMI 마스크와 MOSS의 채점 입력 검증

Dixtral의 AMI SDM 원음 EN2002a에서 첫 320.57초에 대해 체크포인트·네 화자·배치·정답·BF16 CUDA 디코딩을 고정하고 저자가 공개한 두 시기의 마스크를 대조했다. 제출 시점 마스크의 오류는 1,122단어 중 359개(삽입 29, 삭제 224, 치환 106)였다. 가중치 업로드 시점 마스크에서는 네 화자 전사가 모두 바뀌고 오류가 360개(32, 221, 107)가 됐다. AMI 전체 조건에는 제출 시점 코드를 사용한다. [원음과 두 마스크의 전사·채점](evidence/inputs/dixtral-ami-sdm-mask-decoding.json)

Dixtral 제출 저장소는 PyTorch와 torchaudio 2.10.0을 지정한다. 두 GPU 설치의 완료 그룹은 PyTorch 2.8.0을 사용했다. 같은 원음 2개로 구성한 LibriSpeechMix 첫 미니배치에서 CPU 2.8.0과 CPU 2.10.0의 전사 및 녹음별 오류는 두 기존 GPU 실행과 일치했다(71단어, 삭제 1개). CPU 설치에는 BF16 가중치 로딩 대조 코드가 들어가며 Python 버전도 다르다. 두 원음으로 전체 분할 또는 GPU 버전 동등성을 입증할 수 없다. 집계기는 완료된 GPU 그룹 각각의 실행 기록에서 PyTorch 버전을 읽어 배포 버전과의 차이를 표시한다. [두 원음과 네 실행의 해시](evidence/inputs/dixtral-torch-version-cpu-pilot.json) · [고정 CUDA wheel과 배포 해시](locks/dixtral-torch210-cuda.json)

MOSS의 Movies 800개와 Podcast 25개의 저장된 원본 디코딩을 협력 연구팀의 SGLang-Omni 커밋 `3ee3a11f`의 HTTP 응답 생성기와 벤치마크 텍스트 추출기에 통과시켰다. 채점할 문자열은 825개 모두 입력과 바이트 단위로 같았다. Podcast 10개에서는 내부 파서의 구간열에 차이가 있었으나 채점 텍스트는 같았다. 따라서 이 응답 처리 단계가 해당 전사의 CER·cpCER 차이를 만들 수 없음을 확인했다. 독립 추론 횟수는 늘지 않았다. [전체 텍스트·음원·응답 해시](evidence/inputs/moss-http-response-full.json)

## Dixtral Table 3 단일 화자 전체 분할과 정답 텍스트의 사용 범위

PyTorch 2.8.0을 사용한 두 GPU 환경에서 LibriSpeechMix 단일 화자 시험의 원음 2,620개를 각각 추론했다. 각 설치의 82개 그룹에 대해 native CSV와 녹음별 정답·전사 파일의 해시를 검산했다. 환경마다 원배포 정답 53,116단어 중 오류가 1,147개로 cpWER는 2.159425%였다. 논문 2.2% 대비 −0.040575%p이고 사전 허용치는 ±0.1%p다. 독립 전사 2,620쌍이 모두 일치했으며 원배포 LibriSpeech 문장으로 녹음별 편집거리를 별도 계산한 결과도 모두 일치했다. 저자가 지정한 PyTorch 2.10.0 전체 추론 검증이 남아 이 측정의 상태는 `PROTOCOL_UNVERIFIED`다. [전체 원음·전사·오류 검산](evidence/inputs/dixtral-lsmix1-references-2620.json)

가중치 업로드 시점의 Git `874450d`와 제출 시점 ASR 로더에 같은 두 원음을 넣고 정답 발화의 글자만 교체했다. 당시 Voxtral ASR collator는 원래 정답의 25·106개 토큰(종료 토큰 포함)을 실제 입력 ID에도 넣었다. 정답을 바꾸면 입력 shape이 2×489에서 2×387로 변했다. 제출 버전의 원음 배치는 두 경우 모두 2×383이었고 label 텐서만 달라졌다. 제출 버전으로 2,620개 전체의 원본 1,310개 배치를 검사하자 매 배치에서 글자 교체 뒤 label이 변했고 나머지 모델 입력은 전부 비트 단위로 일치했다. 이 대조는 과거 공개 코드의 동작을 확인하며 저자의 비공개 실험 실행에 대한 근거는 제공하지 않는다. [두 시기의 입력 대조](evidence/inputs/dixtral-asr-postprocessing-cpu.json) · [전체 입력 검사](evidence/inputs/dixtral-asr-reference-inputs-full.json)

CPU 2.10.0 원음 추론 중 실제 scorer에 진입한 두 토큰 배열을 복사했다. 두 배열 모두 프롬프트의 네 토큰이 위치 379부터 있었고, 제출 버전으로 복원한 두 전사의 SHA-256이 원래 채점 파일과 일치했다. 같은 출력에 가중치 업로드 시점의 Voxtral 평가 함수와 정규화를 적용하면 정답 대소문자·전사 표기 차이로 70개 치환과 1개 삭제가 집계됐다. 같은 두 문자열에 릴리스의 `whisper_nsf` 정규화만 적용하면 70개 일치, 0개 치환, 1개 삭제가 되어 원래 cpWER 오류를 복원한다. 이 두 건의 후처리 대조는 전체 점수에 포함하지 않았다. [두 채점 단계별 오류 수](evidence/inputs/dixtral-asr-normalization-cpu.json)

### MOSS Podcast의 종료 토큰과 서빙 메모리

첫 14편 중 B 환경에서 마지막 생성 단계의 모델 출력을 기록한 4편 모두 종료 토큰(EOS)이 1위였다. 10·11·12·13번의 마지막 세 단어는 각각 정답의 한 지점에서만 일치했고 두 환경 전사와 구간이 같았다. 그 지점 이후 남은 정답은 차례로 0초, 975.52초, 77.86초, 868.45초였다. 11~13번은 각각 출력 예산 49,182·49,189·49,058토큰이 남아 있을 때 끝났다. 0~9번은 마지막 단계의 모델 출력 원본을 기록하기 전에 실행했다. 이 결과는 세 편의 누락이 발생하는 단계를 확인한다. 논문을 실행한 환경에서도 같은 지점에서 종료했는지는 확인되지 않았다. [원음·정답·전사·마지막 토큰과 해시](evidence/inputs/moss-podcast-terminal-prefix-14.json)

독립적인 서빙 구현 SGLang-Omni로 11번 원음 전체를 넣었을 때 95개 Mel 청크의 Whisper 인코더 출력 투영에서 280 MiB를 요청했고 가용량은 191.31 MiB였다. 언어 모델에 입력하기 전에 요청이 종료돼 서빙 환경의 마지막 토큰은 관측하지 못했다. 같은 체크포인트의 BF16 CPU 인코더에서 첫 청크와 끝 청크를 한꺼번에 처리한 결과와 차례로 처리한 결과를 비교했다. Whisper 출력 3,072,000개와 언어 모델 직전 특징 480,256개 값이 각각 비트 단위로 같았다. 전체 95개 청크와 CUDA 서빙의 동등성은 검증 대상이다. [실패 요청·서버 로그 해시](evidence/inputs/moss-podcast-server-memory-control.json) · [음향 인코더 대조](evidence/inputs/moss-podcast-encoder-partition-cpu.json)

### PhaseCoder의 RSL2019 원배포 발화 길이

18,450,132,997바이트 배포 아카이브 전체 해시와 배포처 MD5를 확인했다. 해당 아카이브에 들어 있는 MATLAB 분할 스크립트 10개와 길이 표 60개가 지정하는 발화 중 1,790개의 250 ms 창 수를 두 설치의 원음 추론과 비교했다. 1,739개가 일치하고, 차이 51개는 모두 100 cm·35° 위치였다. 이 위치의 F001 16번은 길이 표에서 177,913샘플이지만 배포한 48 kHz WAV는 142,849샘플이다. 135°의 같은 발화는 두 값이 모두 177,913이다. 발화 길이 표만으로 35°의 원래 분할이나 발화 마스크를 복원할 수 없다. [전체 아카이브와 메타데이터](evidence/inputs/phase-rsl-archive-metadata.json) · [스크립트·창 수·원음 대조](evidence/inputs/phase-rsl-utterance-generation.json)

## 11월 27일 밤의 원음 대조

**MOSS Podcast 11번.** 2,827.48초 원음을 그대로 보내면 첫 SGLang 요청은 Whisper 인코더에서 GPU 할당에 실패했다. 앞서 Movies에서 사용한 KV 캐시 메모리 설정(0.65)을 적용하자 95개 음향 청크의 인코딩과 HTTP 전사가 146.61초에 끝났다. 공식 체크포인트와 요청 본문은 동일했다. 서버는 입력 37,471토큰에 대해 요청한 출력 65,536토큰 중 32,036개를 허용했다. 출력은 EOS 151645를 포함한 16,384토큰이었고 허용량 15,652개가 남았다. 두 Transformers 실행은 16,354토큰에서 EOS로 종료됐다. 원문 끝 여섯 단어의 유일한 정답 위치를 기준으로 남은 발화는 Transformers 975.52초, SGLang 919.00초였다. SGLang의 마지막 발화에는 닫는 타임스탬프가 없어 HTTP 구간 목록에서 빠지지만 응답 전문에 들어 있다. 전체 원음 한 건의 CER/cpCER은 각각 38.4548/38.4398%에서 36.8461/36.8611%로 바뀌었다. 입력 길이나 메모리 설정만으로 두 구현의 조기 종료를 설명할 수 없다. 학습 당시 원인과 논문 실행의 디코더 설정은 미확인이다. [응답·요청·토큰 해시와 단일 녹음 채점](evidence/inputs/moss-podcast11-native-serving-coverage.json)

OpenMOSS가 명시한 vLLM 커밋에서 서버 입력·모델 처리 코드 11개 파일의 Git blob과 SHA-256을 확인했다. 배포 Podcast 원음 25개 모두 기본 업로드 한도 25 MiB와 디코드 한도 600초를 각각 초과했다. 로컬 입력 검사에서 각 원음을 온전히 허용하고 비교한 2,234개 청크의 FP32 Mel, 청크 길이, 프롬프트 ID가 Transformers와 SGLang의 같은 원음 결과와 일치했다. 이 vLLM 검사는 언어 모델 생성 전까지를 대상으로 했다. [공식 revision과 소스](locks/moss-vllm-sources.json) · [녹음별 입력 대조](evidence/inputs/moss-vllm-podcast-frontend-full.json)

**PhaseCoder RSL2019.** 원배포 MATLAB 코드가 순번에 0을 채우지 않고 30개씩 화자 그룹을 기록한다. 100 cm·35°에서 각 그룹의 파일명을 문자열 순으로 정렬하면 길이표와 실제 250 ms 창 수가 128/179에서 179/179 일치한다. 다른 9개 위치는 숫자순에서 1,611/1,611이다. 위치별 규칙은 60건에서 먼저 확인하고 같은 규칙으로 나머지 발화를 대조했다. 35° F001_16의 원음 142,849샘플은 정렬 후 23번째 원발화 길이와 일치한다. 다른 위치에서 배포된 F001_23과의 네 마이크 파형 상관은 0.566~0.620이며 F001_16과의 절대 상관은 0.107~0.137이었다. 대조 위치 135°에서는 같은 16번의 상관이 더 높았다. 51개 창 수 불일치의 파일명 대응은 설명됐으며 전체 저자 평가 목록, 발화 마스크, 비표준 2채널 녹음의 처리는 여전히 미확인이다. [최소 사례](evidence/inputs/phase-rsl-utterance-order-pilot.json) · [1,790건 전체](evidence/inputs/phase-rsl-utterance-order-full.json) · [공식 배포 원음 대조](evidence/inputs/phase-rsl-utterance-order-waveforms.json)

**Dixtral Table 3.** 저자 지정 CUDA PyTorch 2.10.0에서 첫 원음 두 건을 새로 디코딩해 71단어 중 삭제 1건을 측정했다. 과거 체크포인트 시대의 평가기와 논문 배포 시점 평가기에 동일한 생성 토큰을 넣어 비교했다. 공식 Table 3의 `whisper_nsf` 정규화를 적용하면 배포 평가기가 쓴 두 정답 및 전사와 단어별로 일치했다. 고정 CUDA 환경에서 과거 평가기의 부가 진단 호출은 RapidFuzz 2.13.7의 Python 구현이 editops를 제공하지 않아 실패했다. 검증한 3.11 채점 환경의 같은 버전 네이티브 구현으로 생성 토큰을 다시 읽었다. 실제 CUDA 추론과 부가 후처리 진단의 환경을 별도로 기록한다. 2.10 전체 작업의 첫 임시 서비스 두 개는 인자 전달 실패로 추론 전에 종료됐다. 완성된 172개 기존 그룹의 영수증을 보존한 뒤 정상 감독 서비스로 교체했다. [공식 버전 추론](evidence/inputs/dixtral-torch-version-cuda-pilot.json) · [토큰 후처리](evidence/inputs/dixtral-asr-normalization-cuda.json) · [재시작 전후 기록](evidence/inputs/dixtral-pinned-runtime-handoff.json)

## 11월 28일 Movies 채점 차이와 Dixtral 실행 버전

**MOSS Movies.** 원음 800개와 두 환경의 전사 해시를 확인한 뒤, 같은 정답·전사를 SGLang 협력자 채점기와 OpenMOSS가 별도 연구인 MOVA에 공개한 채점기에 입력했다. 네 합성 사례와 실제 세 녹음에서 먼저 확인했다. 전체에서 MOVA는 CER 5,162/62,948(8.200419%), cpCER 10,073/62,948(16.002097%)였다. cpCER의 문자 필터만 맞추면 11개 녹음이 바뀌고 10,065/62,936이 됐다. 빈 정답 처리까지 맞추면 두 녹음에서 삽입 15개가 빠졌다. 마지막으로 전사 순서를 유지하면서 같은 숫자의 화자 표기만 통일했다. 34번은 123→113개, 239번은 85→24개 오류로 바뀌고, 유효한 784개 모두 협력자 채점기와 일치했다. 최종 합계는 9,979/62,936(15.855790%)이다. 이로써 두 채점기 사이의 차이는 설명했다. 논문 cpCER 12.76%까지 남은 3.0958%p의 원인과 당시 사용한 채점기는 미확정이다. [두 채점기의 전체 결과](evidence/inputs/moss-mova-scorer-800.json) · [화자별 결과](evidence/inputs/moss-mova-speaker-ids.json) · [저자 그룹이 MOVA에 공개한 구현](https://github.com/OpenMOSS/MOVA/blob/b8cf0252c6e50dd5401b8f1f15f5298b02a2063f/evaluation/metrics/cpcer/speaker_metrics.py)

**Dixtral LibriSpeechMix.** 저자 지정 CUDA PyTorch 2.10에서 A/B가 원음 512개를 각각 새로 디코딩했다. 두 환경의 전사 파일은 전부 일치했고 10,881단어 중 오류 179개였다. 같은 B에서 이전 2.8 실행과 비교하면 9개 녹음의 단어열이 달라졌다. 이들의 구간 시작·종료 시각은 같았고 오류 합계는 180→179개였다. 두 버전 결과를 이어 붙일 수 없다. 별도로 CPython 3.12에서 구버전 RapidFuzz의 Cython 바인딩 5개를 재생성해 과거 채점기의 editops 실패를 해결했다. 나머지 관련 소스 163개는 배포 해시와 같았고, 기존 2,620개 전사에서 대치 858·삭제 135·삽입 154개가 확인됐다. [저자 버전 A/B 비교](evidence/inputs/dixtral-torch210-lsmix1-references-512.json) · [실행 버전 간 비교](evidence/inputs/dixtral-torch28-vs-210-independent-lsmix1-references-512.json) · [바인딩과 채점 검증](evidence/inputs/dixtral-cp312-edit-alignment.json)

## NOTSOFAR 헤드셋 입력과 배치 대조

Microsoft 배포본의 80개 회의에서 근접 마이크 원음 379개의 SHA-256을 확인했다. 고정된 CHiME 코드의 장치 변환 함수와 IHM 판독기에 단일 채널 장치 세션 160개를 넣었다. 회의마다 두 세션은 같은 참가자별 원음에 연결됐고 강제 정렬 RTTM의 화자 집합과 참가자 명단은 전부 일치했다. 이 입력 구성은 참여자별 헤드셋을 제공한다. NVIDIA가 점수를 낸 혼합 파형과 회의별 가중치는 여전히 미확정이다. [원음 및 주최 측 코드 해시](evidence/inputs/nemo-nsf-chime-headset-full.json)

NeMo가 보존한 입력 순서를 공식 길이 정렬 함수로 복구한 순서와 비교했다. 4개 지연 설정의 A/B 추론 8건 모두 32개씩 5배치였고, 회의 80쌍 모두 같은 배치 안에서 두 사후확률 텐서가 원소별로 같았다. 0.32초에서 현지 집계는 124/160이다. 공개 74.38%는 160개 세션을 동일 가중으로 채점했다면 119/160에 해당한다. 모든 쌍에서 정답 화자 수도 같으므로 현재 입력과 채점에서는 홀수 개 정답을 얻을 수 없다. 이 결과는 로컬 회의 쌍의 배치 위치 차이와 정답 화자 명단을 원인 후보에서 제외한다. 저자의 세션별 입력·집계 방식은 알아낼 수 없다. [실행 8건의 배치 위치와 텐서 대조](evidence/inputs/nemo-nsf-headset-native-batches-full.json) · [실제 0.32초 회의별 채점](evidence/inputs/nemo-nsf-paired-microphones-0.32.json)

## MOSS 첫 100토큰과 두 회의 평가셋의 17개 녹음

Podcast 11번의 원음 전체를 사용해 Transformers의 CUDA 입력과 SGLang의 음향 특징을 같은 디코더에서 비교했다. Whisper에 전달된 BF16 특징 22,800,000개 중 4,592,995개가 달랐다. 두 Transformers 실행의 첫 100토큰은 모두 같았고, 원래 SGLang 실행과는 양쪽 모두 100번째 토큰부터 달랐다. 이 원음에서 처음 관측된 생성 차이를 음향 특징 교체만으로 설명할 수 없다. 장시간 전사의 조기 종료 원인은 여전히 미확정이다. [생성 토큰과 특징 해시](evidence/inputs/moss-podcast11-cuda-frontend-decode.json)

AliMeeting과 AISHELL-4의 고정 순서 첫 17개 녹음에서 실제 별도 원음 추론의 입력·프롬프트·전사·채점을 모두 대조했다. AliMeeting은 환경당 384,270토큰과 CER 20.8593%, cpCER 16.6682%였다. AISHELL-4는 227,621토큰과 CER 13.3970%, cpCER 13.8397%였다. 두 환경의 해당 결과가 일치했다. 두 평가셋 모두 공식 전체 분할은 20개다. [AliMeeting 17개](evidence/inputs/moss-alimeeting-first-17-pair.json) · [AISHELL-4 17개](evidence/inputs/moss-aishell-original-first-17-pair.json)

## Dixtral 출판본 평가 대상

ISCA 최종 논문의 Table 3 여섯 cpWER와 Table 4 원거리 네 지표를 조건별 등록값에 대조했다. 열 순서와 열 개의 목표값은 모두 일치했다. Table 1 평가 목록 중 entity, yes/no, detail, emotion 문항 수는 공개 주석이 논문보다 각각 5개 적음, 5개 적음, 2개 적음, 7개 많음으로 확인됐다. 6월 공개 커밋과 10월 논문 인용 추가 커밋 사이의 유일한 변경 파일은 루트 README였다. 이 검사는 논문 평가 때의 비공개 실행 명령까지 특정하지 않는다. [대조 결과와 출처](evidence/inputs/dixtral-isca-proceedings.json) · [ISCA 출판본](https://www.isca-archive.org/interspeech_2026/polok26b_interspeech.pdf)

## 두 회의 코퍼스의 발화 순서와 MOSS Podcast 15번의 종료

M2MeT 배포 커밋 `692a034fd510f1720f547c2c91e0fbadc9c24bf2`의 TextGrid 변환기를 겹침 발화를 포함하는 설정으로 실행했다. AliMeeting 20개 회의의 발화 16,358개 중 등록 정답과 순서가 다른 위치는 12개 회의의 50곳이었다. AISHELL-4에서는 10,572개 중 7개 회의의 34곳이었다. 40개 녹음 모두 각 화자 안에서의 발화 순서와 텍스트는 같았다. 각각 처음 17개 회의에서 두 독립 전사의 해시를 대조한 후, 같은 전사로 정답 순서만 교체했다. AliMeeting CER 오류는 38,761→38,786자, AISHELL-4는 20,246→20,240자였다. 화자별 cpCER 오류는 각각 30,973자와 20,915자로 같았다. 이 시험으로 두 정답 생성 절차의 차이와 지표별 영향은 확인했다. MOSS 논문 당시 사용한 동시 발화 정렬 규칙은 미확인이다. [최소 사례](evidence/inputs/moss-meeting-challenge-turn-order-pilot.json) · [40개 녹음, 변환기 해시 및 점수](evidence/inputs/moss-meeting-challenge-turn-order-full.json)

Podcast 15번에서는 두 환경의 원음 전사와 구간이 같았다. B의 마지막 생성 단계에서 EOS가 1위였고 추가로 생성할 수 있는 토큰이 49,205개 남아 있었다. 마지막 세 단어가 일치하는 유일한 정답 위치부터 끝까지는 1,489.545초였다. 첫 16편 중 마지막 로짓을 저장한 6편 모두 EOS가 1위였다. 저자의 디코딩에서 같은 현상이 있었는지는 미확인이다. [원음과 마지막 생성 단계](evidence/inputs/moss-podcast-terminal-prefix-16.json)

## MOSS Podcast 조기 종료의 통제 실험과 upstream 확인

Podcast `val_000000`(2,962.8초)의 앞 600초만 무손실로 제거하고 공식 프로세서·timestamp 프롬프트·greedy·65,536토큰 한도·가중치 `10304d9`를 그대로 둔 채 다시 디코딩했다. 실행 전에 두 가설의 예상값을 `PROTOCOL.md`에 등록했다. 전체 음원 실행은 16,347토큰에서 EOS로 끝났고 마지막 구간은 2,063.77초였다. 통제 실행은 **16,441토큰**에서 EOS로 끝났고 잘린 파일 기준 2,006.99초(원래 시각 2,606.99초)까지 전사했다. 음원 내용에 따라 멈춘다면 1,463.77초 부근에서 약 11.5k토큰으로 끝났어야 한다. 실제로는 이전 중단 지점을 543.22초 지나서, 다시 문장 중간에서 끝났다. 종료 위치를 결정하는 것은 음원 위치가 아니라 생성 토큰 수다. [두 실행의 토큰 수·종료 시각·해시](evidence/inputs/moss-podcast-token-budget-control.json)

upstream 저장소의 issue #26(2026-07-23 등록, open)은 같은 현상을 Transformers·vLLM·SGLang에서 재현한 기록이다. 다른 사용자의 Transformers 실측은 45·60·82분 입력에서 각각 16,336·16,339·16,337토큰이었고, 16,383번째 단계에서 EOS가 최댓값이라는 관측도 있다. Collaborator 표시가 있는 계정이 7월 24일 수정 중이라고 답했고, 9월에는 다음 버전에서 해결하겠다는 답이 #26과 #57에 달렸다. 유지보수자가 원인이나 분할 추론을 공식 우회책으로 제시한 적은 없다. [issue 세 건의 날짜·계정·수치](evidence/inputs/moss-upstream-early-eos-issues.json)

공식 절차는 음원 전체를 한 번에 디코딩하는 것이며 현재 레시피는 프로세서, 프롬프트, 디코딩 설정, 가중치 리비전이 모두 공식과 같다. 논문 Table 1의 Podcast 길이(1,528.7–3,636.5초, 평균 2,658.9초)는 배포된 25편의 마지막 정답 시각과 일치하므로 평가 대상도 같다. 따라서 공개 가중치와 공식 단일 패스 절차로는 Podcast의 CER 5.97%·cpCER 7.37%를 얻을 수 없고, 협력자 CI의 Podcast 기준값도 약 33%다. 이 조건은 수정된 가중치가 배포되기 전까지 재현할 수 없으며, 분할 추론 결과로 대체하지 않는다.

## LS-EEND AMI: 채점 해상도 차이와 공식 test 출력값

AMI 네 조건의 차이는 데이터·특징·추론이 아니라 채점 해상도에서 생겼다. 공식 Lightning test 프로그램(`train_dia_fintun_real.py --test_from_folder`)은 정답을 모델 프레임(100 ms)으로 내려받아 `test/preliminary_DER`를 출력한다. 배포된 사후 채점기 `metrics.py`는 같은 판정을 10 ms 정답과 비교한다. 두 환경의 공식 실행 로그에는 이미 100 ms 값이 기록돼 있었고, 저장된 logit을 공식 loss 함수로 다시 계산한 값과 일치한다.

| 조건 | 논문 | 공식 test 출력 (100 ms, A=B) | `metrics.py` (10 ms, A=B) |
|---|---:|---:|---:|
| AMI eval | 20.76 | 20.7358 | 21.2126 |
| AMI dev | 20.97 | 21.0509 | 21.5680 |
| AMI eval, oracle SAD | 16.66 | 16.6536 | 17.5974 |
| AMI dev, oracle SAD | 16.74 | 16.8406 | 17.9218 |

추가 오류는 화자 혼동이 아니라 경계의 누락·오검출이다(eval 누락 11.37→11.15%, 오검출 3.77→3.54%, 혼동 6.07→6.05%). 릴리스 기본값 median 11을 켠 대조는 21.72/22.04%로 논문과 더 멀어진다.

저자의 공개 답변은 이 판정과 완전히 맞지는 않는다. FS-EEND issue #5(2023-10-26, DiLiangWU)는 최종 보고 DER를 저장한 예측에서 `metrics.py`로 계산한다고 했고, 같은 글타래(2024-10-23)에서 라벨 해상도를 0.01초/프레임이라고 했다. issue #14(2024-12-03)는 `metrics.py`의 최종 DER가 `preliminary_DER`에 median filter와 collar를 적용한 것이라고 했다. 두 답변 모두 FS-EEND의 CALLHOME·모의 데이터에 관한 것이고 AMI Table VII를 어떤 스크립트로 냈는지는 어디에도 없다. 배포된 `metrics.py`는 네 수치 중 어느 것도 재현하지 못하고(차이 +0.45~+1.18%p), 100 ms 계수는 네 수치를 −0.02, +0.08, −0.01, +0.10%p로 재현한다. 따라서 논문의 AMI 수치가 100 ms 라벨 채점에서 나왔다는 것은 수치로 뒷받침되는 추론이며, 저자 문서로 확인된 사실은 아니다. [issue #5](https://github.com/Audio-WestlakeU/FS-EEND/issues/5) · [issue #14](https://github.com/Audio-WestlakeU/FS-EEND/issues/14)

eval·dev 두 조건은 공식 프로그램의 무수정 출력값이 두 환경 모두 허용 오차 안이어서 PASS로 전환했다. 이 두 PASS는 위 추론에 의존하므로, 저자가 명시한 `metrics.py`만을 공식 채점기로 인정한다면 두 조건은 21.2126%·21.5680%의 MISMATCH로 되돌려야 한다. oracle-SAD 두 조건은 공식 `sad_func`(100 ms 라벨)의 판정을 같은 100 ms 계수로 센 값이며, 이를 출력하는 무수정 공식 프로그램이 없어 PASS로 집계하지 않았다. dev oracle-SAD는 +0.1006%p로 허용 오차를 0.0006%p 넘는다. 저자는 8 kHz 변환 방법을 공개하지 않았다. 등록된 ffmpeg soxr 변환을 유지했고, 상위 EEND의 SoX 변환에서는 같은 공식 지표가 eval 20.6593%, dev 20.7750%다. [두 환경 재채점](evidence/inputs/lseend-frame-rescore-test-primary.json) · [dev](evidence/inputs/lseend-frame-rescore-dev-primary.json) · [SoX 대조](evidence/inputs/lseend-frame-rescore-test-upstream-sox.json) · [재채점 코드](tools/lseend_frame_rescore.py)

## Nemotron 3: 문서화된 입력·집계와의 대조(11월 28일)

모델 카드, 평가 문서, 인용 논문과 저장소에서 확인되는 항목을 전부 현재 실행과 대조했다. 일치한 항목은 다음과 같다. AMI는 NTT 논문 III-A절이 MHM을 전 화자 헤드셋 혼합, SDM을 배열 첫 채널로 정의하고 NeMo `get_ami_data.py`가 `Mix-Headset`·`Array1-01`을 내려받는다. NOTSOFAR SC는 160개 `sc_*/ch0.wav`다. 화자 수는 `der.py`가 manifest 구간과 겹치는 화자를 최소 길이 없이 세며 SCA는 녹음 단위 정답률이다. 추론은 `batch_size=32`, `precision=bf16`, `compile_encoder=false`, 길이 내림차순 정렬, 녹음 분할 없음이다. 다른 항목은 두 가지다. `max_batch_dur`는 공식 기본값 36000 대신 3000을 썼고(네 구간 대조에서 확률이 비트 단위로 같아 영향 없음), GPU는 카드의 속도 표에 적힌 RTX PRO 5000이 아니라 RTX 5080이다. 정확도 표를 만든 장비·배치·소프트웨어 버전과 녹음별 출력은 공개되지 않았다.

AliMeeting Test Near는 카드가 "mix of headset microphones", 20건으로 정의한다. 현재 입력은 회의별 헤드셋 채널의 동일 가중 평균이다(8개 회의는 길이가 달라 짧은 채널의 뒤 최대 0.16초를 0으로 채움). DER는 네 지연 설정 모두 0.008%p 이내이고 1.04·0.64·0.32초는 SCA·MAE까지 일치해 PASS로 전환했다. 저자의 혼합 스크립트는 어디에도 없으므로 이 판정은 카드의 입력 정의를 공식 입력으로 인정한 것이다. 30.4초는 SCA 95.0%(공개 90.0%)로 MISMATCH다.

NOTSOFAR MHM은 현재 입력으로 재현할 수 없다. 카드의 정답 수 127·127·119건은 홀수인데, 현재 입력은 회의마다 두 세션 ID가 같은 파형을 공유하고 길이 정렬상 같은 배치에 들어가므로 짝수만 나올 수 있다. 저자의 160개 입력은 세션별로 서로 다른 파일이었다는 뜻이며, FastMSS·chime-utils·lhotse 어디에도 그 혼합 절차가 없다. 30.4초 조건이 수치상 일치하는 것은 그대로 PROTOCOL_UNVERIFIED로 둔다.

AMI SDM과 NOTSOFAR SC 8개 조건은 문서화된 모든 항목이 같고 두 환경이 완전히 일치하는데도 화자 수가 1–3건씩 다르다. NeMo PR #16276은 정밀도만 바꾼 비교에서 20개 구성 중 AMI SDM 30.4초만 0.5%p를 넘게 움직였다고 적었다(+0.82%p). 입력 16개에 1 PCM16 dither만 더한 통제 실행 8회(시드 0–7, 나머지 명령 동일)는 전부 SCA 87.5%·MAE 0.125로 공개값과 같았고, 원본 입력에서만 과대 계수되던 ES2004a가 8회 모두 정답이 됐다. DER는 11.03–12.02%(평균 11.37%, 표준편차 0.30%p)로 흩어졌고 공개 11.14%와 0.10%p 이내인 실행은 8회 중 3회였다. 원본 입력의 11.43%·81.25%는 이 분포 안의 한 점이다. 들리지 않는 입력 잡음만으로 DER가 허용 오차의 세 배만큼 움직이므로, 이 조건의 차이는 구현 오류가 아니라 비트 단위 입력·연산 차이에 대한 모델의 민감도로 설명된다. 판정은 원본 입력 기준 MISMATCH를 유지한다. [8회 실행의 지표와 회의별 화자 수](evidence/inputs/nemo-ami-sdm-dither-sensitivity.json) [카드](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/README.md) · [NTT 논문](https://arxiv.org/abs/2507.09226) · [NeMo PR #16276](https://github.com/NVIDIA-NeMo/Speech/pull/16276)

## Community-1 AliMeeting: 한 회의의 군집 수 불안정(통제 실험)

공개 20.3%와 실측 21.1467%의 차이는 평가 프로토콜이 아니라 회의 한 건의 군집 수에서 나온다. 근거는 세 가지다.

1. pyannote가 공개한 3.1 AliMeeting 출력에서 정답 화자 이름은 `8031`–`8034` 형태다. 따라서 `1`–`4` 이름의 정답에서 관찰된 정수/문자열 레이블 충돌(RTTM 재채점 20.285%)은 저자의 채점에서 일어날 수 없고, 그 수치가 공개값과 가까웠던 것은 충돌이 다섯 번째 군집을 올바른 화자에 합치는 효과를 냈기 때문이다. 저자의 정답 화자 시간 44,840.78초는 현재 정답과 같다.
2. 공개값과의 오류 시간 차이는 379±22초이고, `R8004_M8006_MS805` 한 회의가 군집 5개(44.03%)에서 4개(33.53%)로 바뀔 때의 차이는 386.7초다.
3. 이 회의만 CPU에서 릴리스 파이프라인으로 다시 추론했다. 원본 입력은 군집 5개·44.035%로 채점 실행과 같았다. 최대 1 PCM16의 삼각 dither를 더한 8회(시드 0–7) 중 6회는 군집 5개(43.59–44.23%), 시드 1과 4는 군집 4개(33.72%, 33.11%)였다. 4개 군집 결과를 대입하면 전체 DER는 20.25–20.30%로 공개 20.3%와 맞는다.

저자의 실행은 이 회의에서 4개 군집 쪽으로 떨어진 것으로 설명된다. 두 환경의 원본 입력 실행은 모두 5개 군집이므로 조건 판정은 MISMATCH로 유지한다. [9회 실행의 군집 수·DER·해시](evidence/inputs/community-alimeeting-dither-sensitivity.json) · [3.1 공개 출력](https://github.com/pyannote/hf-speaker-diarization-3.1)

## Dixtral AMI SDM: 고정 런타임 전체 분할과 배제한 원인(11월 28일)

PyTorch 2.10.0 고정 런타임의 환경 A가 AMI SDM 110개 구간을 모두 마쳤다. cpWER은 19.685118%(오류 17,692 / 89,875단어; 삽입 2,510, 삭제 7,797, 대치 7,385)이고 공개값은 19.4%다. 차이 +0.285%p는 허용 오차 0.1%p 밖이므로 독립 환경은 시작하지 않았다. 같은 런타임에서 LibriSpeechMix 1·2·3화자는 두 환경 모두 2.153777%, 3.102643%, 5.604087%로 통과했다(공개 2.2, 3.1, 5.6). 오류는 특정 구간에 몰려 있지 않다. 회의별 cpWER은 8.9%(IS1009c)에서 28.1%(EN2002a)까지이고 삽입이 가장 많은 구간도 74개다.

공식 자료로 배제한 항목은 다음과 같다.

- **데이터 분할.** 논문은 "AMI decoding에서 각 세션을 diarization에서 얻은 휴지에서 5분 구간으로 나눈다"고 적었다. 평가 manifest `ami-sdm_cutset_test_300s.jsonl.gz`는 저자 도구 `utils/chunk_longform_cutset.py --target-duration 300`이 원 cutset에서 만든 것이다. 이 도구에는 난수가 없고, 검증기는 16개 회의 11,589개 발화가 분할 뒤에도 문장·화자·시각이 같은지 확인한다. 원 cutset은 DiCoW의 AMI SDM 조건(14.430042%, 공개 14.5)에서 통과한 것과 같은 파일이다.
- **설정과 의존성.** 디코딩 설정은 `configs/decode/qa_ft.yaml`→`w_lora.yaml` 그대로다(`generation_max_length` 4000, beam 1, 평가 배치 2, bf16). 공식 `requirements.txt`의 torch 2.10.0, transformers 4.55.0, lhotse 1.28.0, meeteval 0.4.2가 고정 런타임과 같다.
- **attention 구현.** `configs/base.yaml`에 `use_flash_attention: true`가 있지만 이 인자를 읽는 코드는 저장소에 없다(`src/utils/training_args.py`의 선언뿐). `requirements.txt`에도 flash-attn이 없다. 우리 런타임에 flash-attn이 없는 것은 공식 설치와 같은 상태다.
- **마스크 구현 시기.** 가중치 공개 당시 코드의 마스크 계산은 첫 구간에서 오류를 359→360으로 바꿀 뿐이었다(앞 절).
- **upstream 변경.** 코드 저장소 HEAD(`5f5a57f`)와 Hub 가중치 리비전(`83d1ee5`)은 11월 28일 현재 고정본과 같다.

관측했지만 원인으로 확정하지 않은 것이 하나 있다. 이전 설치(PyTorch 2.8.0, 나머지 패키지 동일, 같은 GPU)가 남긴 첫 네 구간의 오류는 359, 247, 345, 323(합 1,274)이고 고정 런타임은 359, 248, 353, 327(합 1,287)이다. 두 전사는 화자별로 1–9단어짜리 차이가 흩어져 있고 통째로 빠진 구간은 없다. 구간당 차이가 평균 0인 무작위 변동이라면 110개 구간 합계의 표준편차는 약 45개(0.05%p)여서 256개 차이를 설명하지 못한다. 런타임에 따른 체계적 이동이 있는지는 전체 분할로만 판단할 수 있어 통제 실험을 등록했다(`PROTOCOL.md` "Dixtral AMI SDM runtime control"). 이 실험은 진단이며 통과 판정에 쓰지 않는다. 남은 미통제 요인은 저자 GPU(A5000)와 우리 GPU(RTX 5080)의 연산 커널 차이다.
