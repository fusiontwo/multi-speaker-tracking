# Speech Separation / TSE / Sensor / Spatial Tracking Paper Downloader

이 패키지는 요청한 읽기 순서를 기준으로 논문 링크를 정리하고, **한 번의 실행으로 공개 PDF를 다운로드한 뒤 `speech_sensor_papers.zip`으로 다시 묶어주는 도구**입니다. 공간 음향·화자 추적·어레이 공동최적화 문헌은 `04_topic_focused/`에 모이며, 2021–2026년 MobiSys·MobiCom·SenSys 본 학회 엄선 논문은 `5_top_tier/`에 모입니다.

## 사용법

### Linux / macOS
```bash
unzip speech_paper_downloader_bundle.zip
cd speech_paper_downloader_bundle
./download_all.sh
```

### Windows
ZIP을 푼 뒤 `download_all.bat`을 더블클릭하거나:
```bat
python download_papers.py
```

완료되면 같은 폴더에 다음이 생깁니다.
- `downloaded_papers/` — 단계별 PDF 폴더
- `speech_sensor_papers.zip` — 다운로드된 PDF 전체 ZIP
- `downloaded_papers/DOWNLOAD_STATUS.md` — 자동 다운로드 실패/유료벽 항목

## 단계별로만 받기
```bash
python download_papers.py --stage 1
python download_papers.py --stage 2
python download_papers.py --stage 3
python download_papers.py --stage 4
python download_papers.py --stage 5
```

4단계만 실행하면 `downloaded_papers/04_topic_focused/`, `downloaded_papers/DOWNLOAD_STATUS_STAGE4.md`, `speech_sensor_papers_stage4.zip`이 생성됩니다. 단계별 ZIP에는 선택한 단계의 PDF만 포함됩니다.

5단계만 실행하면 본 학회 논문 7편이 우선순위 순서의 파일명으로 `downloaded_papers/5_top_tier/`에 저장되고, `speech_sensor_papers_stage5.zip`도 생성됩니다.

## 목록에서 범주명이었던 항목의 처리
원래 목록에는 정확한 논문명과 연구 범주가 섞여 있어서 아래는 대표 논문으로 구체화했습니다.
- AV-TSE: `The Conversation` + `C2AV-TSE`
- enrollment-free TSE: `Unmixing the Crowd`
- streaming TSE: `SpeakerBeam-SS` + 2026 streaming AR-TSE 논문
- REAL-TSE systems: `REAL-T` benchmark + `SLT 2026 REAL-TSE Challenge` overview

## 저작권/접근성
이 도구는 arXiv, ISCA Archive, 저자 공개본 등 공개 접근 경로를 우선 사용합니다. BoneSE/mmMUSE처럼 공개 PDF 주소가 안정적으로 확인되지 않은 항목은 공식 출판사 경로를 시도하고, 실패하면 `DOWNLOAD_STATUS.md`에 공식 링크를 남깁니다. 출판사 인증/기관 구독이 필요한 PDF를 우회하지 않습니다.

## 파일 목록
`papers_manifest.csv` 또는 `papers_manifest.json`에서 전체 61개 항목, 제목, 연도, 출처와 URL을 볼 수 있습니다. JSON의 `resources` 항목에는 데이터셋·코드·공식 랜딩 페이지를 PDF URL과 분리해 기록했습니다.
