ICSI 전체 데이터 다운로드

출처: https://groups.inf.ed.ac.uk/ami/icsi/download/
수집 목록 생성일: 2026-11-03

공식 페이지의 75개 회의와 두 가지 음성 옵션을 모두 선택한 목록입니다.
WAV 혼합 음성 75개, 원본 SPH 채널 922개, 전사/주석 ZIP 3개,
CCBY4.0.txt 1개로 총 1,001개 파일을 받습니다.
공식 사이트의 다운로드 예상 용량은 약 39 GB입니다.

실행 (Python 3.9 이상, curl, Linux/macOS):
    python3 download_icsi.py --jobs 8

서버 오류로 누락된 파일을 완료될 때까지 재시도하고 마지막에 전체 검증 (Linux):
    bash run_download.sh 8

다른 폴더에 다운로드:
    python3 download_icsi.py --output /path/to/ICSI --jobs 8

로컬 파일 전체 검증 (네트워크 사용 없음):
    python3 download_icsi.py --verify

SPH 전체 디코딩 및 내장 오디오 체크섬, WAV 데이터 길이 검증:
    python3 verify_audio.py --jobs 8
    결과는 audio_verification_report.json에 남깁니다.
    tools/sph2pipe-2.5/sph2pipe가 필요하며 검증 중 임시 PCM 파일을 사용합니다.

로그 확인:
    tail -f download.log

진행 상황 확인 (다운로드 실행 중에도 가능):
    python3 download_icsi.py --status

이번 작업은 독립된 백그라운드 프로세스로 실행합니다.
프로세스 ID: .download/runner.pid
종료가 필요하면 실행 중인 프로세스 ID를 확인한 뒤 다음 명령을 사용합니다:
    kill -- -$(cat .download/runner.pid)

완료 알림:
    notify_when_complete.py가 독립 백그라운드 프로세스로 상태를 확인합니다.
    전체 파일 다운로드와 최종 --verify 검증이 모두 성공하면
    이 PC의 데스크톱 알림을 보내고 DOWNLOAD_COMPLETE.txt에 완료 보고를 남깁니다.
    검증 완료 전에 다운로드 실행기가 종료되면 중단 알림을 보냅니다.
    알림 프로세스 ID: .download/completion_notifier.pid
    알림 로그: .download/completion_notifier.log
    알림 전송 기록: .download/completion_notification.json
    알림 프로세스 수동 실행: python3 notify_when_complete.py

데이터 위치:
    Signals/<회의 ID>/<회의 ID>.interaction.wav
    Signals/<회의 ID>/chan*.sph
    annotations/ICSI_core_NXT.zip
    annotations/ICSI_plus_NXT.zip
    annotations/ICSI_original_transcripts.zip
    CCBY4.0.txt

주석 ZIP은 배포된 원본 그대로 보관합니다. core와 plus는 내용이 겹칩니다.
SPH도 배포된 원본 그대로 보관하며 WAV로 변환하지 않습니다.

SPH 채널의 의미와 재생:
    공식 페이지의 Individual channel headsets 옵션은 원본 개별 채널 묶음입니다.
    SPH 922개에는 참가자용 근접 마이크와 탁상/PDA 마이크 채널이 함께 있습니다.
    화자 연결은 ICSI_original_transcripts.zip 내부 transcripts/<회의 ID>.mrt의
    Preamble/Participants/Participant의 Name, Channel 속성으로 확인합니다.
    채널 번호와 화자 연결은 회의마다 다르므로 번호만으로 판단하면 안 됩니다.
    예: Bdb001의 chan1=mn017, chan2=me001, chan6=탁상 마이크(c2).
    각 파일은 해당 마이크의 회의 녹음이며 다른 사람의 목소리도 들어갈 수 있습니다.

    현재 FFmpeg의 SPH/shorten 직접 디코딩에서 오류 메시지가 관찰되어,
    전용 sph2pipe 2.5를 tools/ 아래에 로컬 빌드했습니다.
    출처: https://github.com/burrmill/sph2pipe (tag 2.5)
    소스, 라이선스, 원본 압축파일도 tools/에 보관합니다.
    Bdb001/chan2.sph 전체를 sph2pipe로 디코딩해 샘플 수 48,350,976개와
    원본 SPH 헤더 체크섬 23005가 모두 일치함을 확인했습니다.

    SPH 직접 재생 (WAV를 별도 저장하지 않고 스트리밍):
        bash play_sph.sh Signals/Bdb001/chan2.sph

    WAV로 변환:
        tools/sph2pipe-2.5/sph2pipe -f wav -p Signals/Bdb001/chan2.sph preview/Bdb001_chan2.wav

    20~50초 구간의 30초 WAV 예제를 preview/에 만들어 두었습니다:
        ffplay -nodisp -autoexit preview/Bdb001_chan2_me001_20-50s.wav
    이 예제는 16 kHz, 16-bit PCM, mono입니다. 전체 원본 SPH는 유지합니다.

재현 및 검증 자료:
    download_icsi.py            실제 다운로드 코드
    run_download.sh            실패 파일 재시도 및 완료 후 전체 검증 실행기
    download_manifest.json      전체 URL 및 저장 경로
    download.log                이번 실행의 진행/재시도 로그
    download_report.json        다운로드 종료 후 성공/실패 및 총 용량
    verification_report.json    --verify 실행 결과
    audio_verification_report.json  전체 오디오 디코딩/체크섬 검증 결과
    SHA256SUMS                  전체 완료 후 생성하는 로컬 SHA-256 목록
    .download/source.html       공식 다운로드 페이지 원본
    .download/estimate.html     전체 회의/음성을 선택한 공식 응답
    .download/request.txt       공식 목록 생성 POST 파라미터
    .download/official.wget.sh  서버에서 생성한 원본 다운로드 코드
    .download/official.manifest.txt  서버에서 생성한 원본 목록
    .download/completed.json    완료 파일의 크기 및 SHA-256 기록
    .download/headers/          각 다운로드의 HTTP 응답 헤더

중단된 파일은 .part 확장자로 남고 같은 명령을 다시 실행하면 이어받습니다.
부분 파일이 원본보다 크면 .download/quarantine/에 보관하고 처음부터 다시 받습니다.
완료 파일은 기록된 크기와 SHA-256이 맞으면 재다운로드하지 않습니다.
서버의 일시적인 403/연결 오류는 파일별 최대 20회 재시도합니다.
서버의 Content-Length/Content-Range와 저장 크기가 일치하는지 확인하고,
WAV/SPH 시그니처와 ZIP 전체 CRC를 검사한 뒤 완료 처리합니다.
SHA-256은 다운로드 후 로컬에서 계산한 값이며 서버 제공 체크섬은 아닙니다.
실패 파일이 있으면 종료 코드는 1이며 download_report.json에 목록을 남깁니다.
스크립트 중복 실행은 파일 잠금으로 방지합니다.
디스크 여유 공간이 2 GiB 미만이면 새 파일 전송을 시작하지 않습니다.

2026-11-05 복구 기록:
    PC 재부팅으로 다운로드/알림 백그라운드 프로세스가 종료된 것을 확인했습니다.
    마지막 Bdb001/chanE.sph의 부분 파일 크기가 원본보다 커서 재시도가 반복됐습니다.
    HTTP 416에 원본 크기가 없을 때 HEAD로 확인하고, 크기가 초과된 부분 파일은
    보관 후 다시 받도록 다운로드 코드를 수정했습니다.
    기존 비정상 부분 파일은 .download/quarantine/에 보관합니다.
