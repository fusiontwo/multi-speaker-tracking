# Array8 재검증 v2

프로젝트 루트에서 아래 한 줄을 실행한다.

```bash
bash review/run.sh
```

- **cached** 기본값은 `logs/review_v2/extension.sha256`를 먼저 확인한다. 원본 로더와 저장 PCM·RTTM을 대조하고 기준 활동과 표현을 Git blob과 비교한다. 새 출력은 임시로 원음을 재구성해 run.json의 SHA-256과 설정을 확인한다. 이어서 점수, 테스트, 논문 표·그림, 슬라이드, 보고서를 재생성한다. GPU를 다시 쓰지 않는다. 기준 커밋과 같은 Git 저장소에서 실행한다. 보관 폴더와 기존 phase_only 분석은 덮어쓰지 않는다. 같은 v2 경로의 파생 표와 그림은 재생성한다.
- **full**은 `bash review/run.sh full`이다. 누락된 확장 녹음에 main.run과 Native probe를 호출하고, 두 기준 녹음은 CUDA 대조·형상·시간 측정을 다시 실행한다. 이미 complete가 있는 세션은 재사용한다. 처음부터 실행하려면 기존 결과를 보존한 별도 복사본에서 extension 폴더 없이 실행한다. full로 새 결과를 만들었을 때 기준 실행과 파일 해시가 다를 수 있다. SHA 목록은 이번 실행의 고정 검증용이다. 날짜와 임시 경로를 포함하는 로그는 바이트 동일성이 보장되지 않는다. 제한 녹음 추론을 다시 수행하지 않는다.
- **public**은 `bash review/run.sh public`이다. WOLF 및 확장 전체를 건너뛰며 `public_analysis/`에 기준 유정답 6개만 재채점한다. 공개 저장본에 있는 RTTM·활동·표현과 가중치 없는 CPU 계산으로 DER, 표현 및 동일 프레임 대조를 재현한다. 로컬에 음성이나 기준 전사가 있으면 추가로 검증하고 없으면 해당 해시 대조와 전사 의존 분석을 생략한다. 소스가 없는 경우 원본 길이는 저장된 메타데이터 기준이다. 작은 캐시 연속 대조는 v2 NPZ가 있을 때만 추가한다. 이 모드명은 입력 범위를 가리킨다. 출력물이 재배포 허가를 받았다는 뜻은 아니다.
- GPU 첫 실행은 로컬에 준비된 모델과 실제 코퍼스에서 이뤄졌다. 기존 7개를 전부 새로 추론하지 않았다. 기준 체크포인트 경로는 tools/paths.py 및 logs/review_v2/model_hashes.csv, 버전은 licenses/SOURCES.md와 tools/prepare_weights.py에 있다. 연산 노출은 main.py의 선택 매개변수 prepared와 target, preprocess/arrays.py의 선택 session, tools/native_probe.py의 선택 경로로 분리했다. 기존 main.py 기본 경로는 그대로다.

## 환경

ami-stream의 Python 3.12, torch 2.9.1+cu128, transformers 5.27.1, NumPy 2.3.5, SciPy 1.17.0, rapidfuzz 3.14.3과 기존 environment.yml을 사용했다. 그림은 invention-docs의 Python 3.11, Matplotlib 3.11.2, PyMuPDF 1.28.2, LibreOffice Impress를 사용한다. 기본 실행 경로는 `~/miniconda3/envs/{ami-stream,invention-docs}/bin/python`이다. AMI_PYTHON과 FIGURE_PYTHON으로 변경할 수 있다. ARRAY8_TIMES는 Times.TTF와 Timesbd.TTF가 있는 폴더다. 기본 위치는 `~/.cache/proposal-figure-work/20261210`이다. 글꼴 파일은 포함하지 않는다. TeX 조각은 graphicx, booktabs, multirow가 필요하다. 이 호스트에서 TeX 엔진을 찾지 못해 같은 CSV에서 벡터 표를 직접 렌더링했다.

## 추적 경로

- review/manifest.json과 manifest.sha256에 기준 커밋, 코퍼스, 세션, 개발 분리, 선정 이유, 조건을 고정했다. extension/<session>/sources.json은 원본 경로다. run.json의 /dev/shm 경로는 실행 중에만 존재한다. 저장된 RTTM은 같은 세션 폴더에 있다. AMI·NOTSOFAR·LibriCSS·LOCATA의 루트는 preprocess/arrays.py에 명시돼 있다. AMI ES2008a의 음성과 XML은 각각 practice/datasets와 ami-test-data에서 읽는다. WOLF를 제외한 입력 검증은 로컬 원본이 있어야 완전하다.
- extension 아래 각 녹음은 activity.npz, representations.npz의 원래 Spatial 벡터, controls.npz의 독립 Acoustic·연속 Context·Native 확률·좌표 순서 대조, 모달별 발화 CSV와 native/words.csv, gpu.log, times.npz를 가진다. 디스크 제약으로 새 실험에만 중복된 이력 표현과 원시 슬롯의 중간 복사본을 저장하지 않았다. 공통 분석은 필요한 FP32 벡터와 원래 이진 결정을 사용한다. 원본 오디오는 임시 메모리에서만 썼다.
- logs/review_v2/analysis의 recordings, speakers, scores, reproduction, embedding, dyads, annotation, common, diagnostics, conditions, complement, pooled, recall, attribution, cases, summary가 수치의 원본이다. alignment 파일은 LibriCSS에서 발화 범위, AMI·NOTSOFAR에서 단어 범위를 인용한다. 시간 단위는 초, 조건 오차율은 %, 단어와 청크 번호는 0부터다. 공란은 지표의 분모가 없거나 주석이 없다는 뜻이다.
- layers.csv의 x는 축 구분자다. Mel은 배치×시간×필터, Spatial 패치는 배치×패치×폭, Q/K/V는 배치×토큰×헤드×폭이다. Nemotron의 투영은 배치×토큰×폭, conv는 배치×채널×시간, 분류기는 배치×10 ms 프레임×슬롯 순서다. shape_states.csv의 시간 축 길이는 캐시 결합 직전 상태와 함께 읽는다. asr.module은 lib 내부 leaf hook이고 asr.conformer는 전체 블록이다. 동일 텐서에 대한 두 관측을 중복 연산으로 세지 않는다.
- logs/review_v2/{extend,cuda_replay,rebuild,tests}.log와 analysis/hashes.csv에서 완료 상태를 확인한다. cuda.log는 첫 중단 기록이다. 공통 분석과 기본 보고서의 실행 이력은 초기 분석 로그와 최종 rebuild.log를 구분한다. LOCATA WAV의 비음성 메타 청크 경고는 원본 재구성 검증과 별개다.
