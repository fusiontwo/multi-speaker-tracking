# 6종 다중화자 Baseline 최종 검증

두 주 비교군은 이전에 동결한 가중치와 시험 결과를 사용한다. 네 후속 모델은 각자 제공받은 입력과 평가 단위에서 판정했다. 6종의 체크포인트, 원문과의 차이, 측정값, 실행 진입점을 한 표에서 확인할 수 있다. [최종 보고서 PDF](../results/observations/final_six_baseline_qualification.pdf) · [판정표 CSV](../results/tables/final_six_baseline_qualification.csv) · [30개 항목별 근거 파일과 SHA-256](../results/tables/final_six_axis_evidence.csv)

| 비교군 | 적용할 수 있는 비교 조건 | 근거 |
|---|---|---|
| SpatialNet-Small | 제공된 LibriCSS 발화 경계, 7채널, 에너지 기반 스트림 선택, 동일 ASR | [동결된 시험 채점](../results/metrics/paper_qualification/spatialnet/test/scores.json) |
| MCA-DCF-DS 로컬 MC 분기 | NOTSOFAR 단일 물리 어레이, 동일 추정 RTTM으로 자른 원음·분리음, Large-v3 tcpWER | [회의별 시험과 채점 규칙](../results/metrics/paper_qualification/mca/scores.json) |
| PATSE 로컬 학습 모델 | 요청 화자의 방향을 제공하는 추출. 합성 데이터에서는 마이크 0의 목표 음원, LOCATA에서는 측정 방향과 고정 지연으로 검증 | [동일 혼합음에서 방향별 목표 대조](../results/metrics/four_model_validation/patse/targets.jsonl) · [실녹음 eSTOI](../results/metrics/four_model_validation/patse/transfer/locata.json) |
| Beyond DER 로컬 TA | 시간·화자 정렬, 화자 수, 세션 전체 ID 유지에 대한 진단. 80,000시간 공통 사전학습의 저자 가중치가 필요한 비교는 미완료 | [기존 67.83% 역산](../results/metrics/four_model_validation/beyond/decoupled/summary.json) · [논문 하이브리드 손실 모델](../results/metrics/four_model_validation/beyond/summary.json) · [체크포인트 평균과 배치 정규화 진단](../results/metrics/four_model_validation/beyond/averaging/dev.json) |
| PhaseCoder 공식 모델 | 좌표와 채널 순서를 아는 어레이에서 공간 특징과 세 위치 헤드를 추출. 물리 고도 오차 산출에는 학습 시 bin 경계가 필요 | [공식 출력과의 일치 및 실제 위치 채점](../results/metrics/four_model_validation/phasecoder/summary.json) · [재사용 API](../baselines/phasecoder/README.md) |
| ArrayDPS 공식 prior | 주어진 중첩 구간의 400-step 분리. 화자 수 제공과 음향 신호 추정을 별도 집계. 실제 회의의 cpWER와 합성 소스 이미지의 SDR을 구분 | [실녹음 cpWER·연산량](../results/metrics/four_model_validation/arraydps/summary.json) · [13개 정렬된 소스 이미지](../results/metrics/four_model_validation/arraydps/aligned_source_summary.json) |

## 프로젝트 루트에서 재실행

아래 명령은 같은 Ubuntu 환경에서 사용한다. PATSE 합성 학습 및 ArrayDPS 샘플링은 RTX 5080을 사용한다. PhaseCoder 검증은 전용 JAX CPU 환경에서 이루어졌다. 두 GPU 작업은 순차 실행한다. 기존 결과의 검산만 할 때는 마지막 세 명령으로 산출물과 이전 주 비교군의 보존 여부를 확인할 수 있다.

```bash
.venv/bin/python -m scripts.four_patse_source_cache restore
bash scripts/four_model_validation.sh patse
bash scripts/four_model_validation.sh patse-recorded
bash scripts/four_model_validation.sh patse-asr
bash scripts/four_model_validation.sh beyond
bash scripts/four_model_validation.sh beyond-diagnostics
bash scripts/four_model_validation.sh beyond-averaging
bash scripts/four_model_validation.sh array
bash scripts/four_model_validation.sh array-source-images
bash scripts/four_model_validation.sh phasecoder
bash scripts/four_model_validation.sh test
bash scripts/four_model_validation.sh report
.venv/bin/python -m scripts.four_model_receipt deliver
```

PATSE는 등록된 36개 방의 원본 음원과 소음 해시를 보존한다. 방 6개에서 만든 단일 화자 대조까지 포함하면 렌더링은 42개다. 기존 선택 가중치가 있는 상태에서 `patse`는 이를 읽어 시험을 재현한다. 처음부터 이 구간의 최적화까지 반복하려면 별도 체크아웃에 같은 등록 파일과 이전 71개 방의 모델·옵티마이저를 복원하고 새 실험 경로로 실행한다. 휘발성 원본 음원을 복원하는 명령은 측정 당시와 같은 파일 바이트를 사용한다. DNS Git LFS 포인터 확인에는 네트워크가 필요하다. [학습·개발·시험 감독 정보 검산](../results/metrics/four_model_validation/patse/supervision.json) · [원본 음원 명세](../results/metrics/four_model_validation/patse/source_cache.json)

Beyond DER의 5초 단위 GT 재매칭은 오류 원인 진단에만 쓰인다. Oracle 화자 수, 방향, 구간을 사용한 결과의 입력 조건은 비교표마다 표시한다. PhaseCoder의 NOTSOFAR 화자 식별과 위치 추정도 별개의 과제로 유지한다. 기존 Observation A~E와 두 주 비교군의 결과는 이전 보고서에서 확인할 수 있다. [기존 평가·Observation 보고서](paper_baseline_qualification.md) · [새 측정의 소스 스냅숏](../results/logs/four_model_source.json) · [최종 파일 무결성 기록](../results/logs/four_model_validation_delivery.json)
