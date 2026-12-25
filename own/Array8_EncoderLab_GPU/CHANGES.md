# 변경 내역

기준 커밋은 `c0a8f00009855dad742e932a5d42d8a79fb4e7cb`이다. 이 문서는 `own/Array8_EncoderLab_GPU/` 안의 변경을 다룬다.

| 경로 | 변경 |
|---|---|
| `main.py`, `encoder/acoustic_encoder.py`, `encoder/context_encoder.py`, `decoder/speaker.py` | Context Model (Nemotron)의 기본 메모리 연속 전달 및 8열 직접 판정. 다른 두 모델의 ID 할당은 그대로 유지 |
| `tools/experiment.py`, `tools/csv_log.py` | 세션 메타데이터, 텐서 해시와 동기화한 처리시간 보관. 재실행 시 파일 묶음 보관 |
| `tools/native_probe.py`, `tools/native_words.py`, `tools/validate_taps.py`, `tools/analyze_phase.py`, `tools/check_geometry.py` | 대조 실험용 특징 추출과 인과적 단어 투표 확인, 지연 진단과 채점 함수 분리 |
| `preprocess/arrays.py` | 추가 로컬 녹음 로더, AMI 병합 규칙 설명 |
| `study/manifest.*`, `study/streaming_config.json`, `study/infer.py` | 세션 고정, 기준 CLI 실행, 확장 WAV 메모리 임시 생성과 RTTM 비교 |
| `study/{trace,isolated,verify,environment,regression}.py` | GPU 레이어·메모리 기록, 독립 구간 재추론, 입력·출력·ASR 회귀 검증 |
| `study/{analyze,data,score,probe,words,blocks,pooled,names}.py` | 십진수 프레임 채점, 지표·조건·보완성·단어 정렬 및 사례 선별 |
| `study/{render,tables,architecture,cases,proof,validate}.py` | 논문 그림과 통합 표 생성, PPTX와 인쇄 검수본, 파일 검증 |
| `study/{run.sh,report.py,report_template.md}` | 단일 실행 스크립트 및 정량 보고서 생성 |
| `tests/test_review.py`, `tests/test_streaming.py`, `pytest.ini` | 독립 채점, 중첩·무음, 메모리, 직접 출력, 매핑 및 레이어 크기 검증 |
| `logs/three_models/` | 실행별 CSV·NPZ와 로그, `analysis/`의 평가 결과 및 대조 기록, 실행 환경·모델 해시·테스트 기록 |
| `figures/` | tables, architecture, modal_comparison, spatial, proofs 및 영문 캡션 |
| `README.md`, `REPORT.md`, `licenses/SOURCES.md`, `.gitignore`, `archive/README.md` | 실행, 해석, 출처, 보관 및 제한 자료 처리 |
| `archive/v2/` | 변경 전 소스, 기존 `tools/verify_phase.py`, `review/`, `logs/`, `figures/` 보존. 경로 이동은 Git에서 기존 파일 삭제와 새 파일 추가로 보일 수 있음 |

[최종 검증](logs/three_models/validation.log) · [단위 테스트](logs/three_models/tests.log) · [주요 파일 목록과 SHA-256](logs/three_models/release.sha256)

WOLF 대화 자료는 로컬 보관한다. 작업 범위에 원격 푸시나 외부 배포는 포함하지 않았다.

## 그림 검수

- 논문 폭의 10쪽과 LibreOffice로 변환한 16:9 PPTX의 15장을 렌더링해 확인했다. 긴 통합 표는 슬라이드에서만 머리글을 반복해 세 장으로 분할했다.
- PDF의 Times New Roman 임베딩, SVG 텍스트, PNG 해상도, 모델 색상과 기호, 그래프의 네 변, 축 단위, 여백, 패널 순서, 화자 블록 및 본문 참조를 확인했다. 중첩 구간의 두 점이 겹치지 않도록 보완성 그래프의 세로 간격을 조정하고 다시 검수했다.
- 표의 PDF, SVG 및 PNG는 CSV와 같은 값으로 직접 렌더링했다. 별도 LaTeX 조각은 지표와 굵은 표시를 검증했다. 이 환경에 TeX 엔진이 없어 원고에 삽입한 상태의 컴파일은 확인하지 못했다.

## 아키텍처 도식 개정

세 모델의 반복 상자열을 신호와 분기가 연결된 그림으로 교체했다. 입력 파형과 특징 맵은 `python -m study.architecture_example`으로 LibriCSS의 고정 구간에서 추출했다. 화자 활동과 단어는 저장된 실행에서 직접 읽는다. 그림만 다시 그릴 때는 그림 환경에서 `python -c 'from study.render import architecture; [architecture(i) for i in range(3)]'`를 실행한다. 검수본과 파일 목록은 차례로 `python -m study.proof`, `python -m study.validate`로 갱신한다.
