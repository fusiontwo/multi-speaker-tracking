# 개발 데이터로만 적합한 화자 수 신뢰도 보정

7개 원 논문 재현 및 전체 A–E의 완료 보고서가 아니다. 원 사전학습이 없는 로컬
Beyond DER 모델 3개에 대한 추가 검증이다. 원 모델의 손실·가중치·화자 수 판정은
변경하지 않았다. 유료 API RAISE는 사용자 지시대로 보류했다.

## 실행한 실험

- 이미 학습이 끝난 전체 크기 EEND-TA 3설정을 사용했다.
- MCoRec/NOTSOFAR **Dev 61개 녹음 × 3모델 = 183회** 실제 추론을 실행했다.
- 모델별 양의 온도 하나를 Dev의 9개 순서화된 existence query에 대한 binary NLL로 적합했다.
- 온도 범위 `[0.05,20]`, probability clipping `1e-6`, 10개 ECE bin을 설정 파일에 먼저 고정했다.
- Test 예측·정답을 읽는 단계는 적합 이후에 별도로 실행했다. NOTSOFAR 129개와
  LibriCSS 54개의 기존 확률에만 보정을 적용했다. 새 Test 음성 추론을 했다고 주장하지 않는다.
- 이전 Test 결과를 이미 분석한 상태에서 설계한 후속 실험이므로 완전히 새로운 비노출 Test는 아니다.

표의 낮은 Brier/ECE가 더 좋은 값이다. Brier는 9개 query의 평균 확률 오차이며
발화 복구 성공률이 아니다.

| 모델 | 적합 온도 | NOTSOFAR Brier 전→후 | LibriCSS Brier 전→후 | LibriCSS ECE 전→후 |
|---|---:|---:|---:|---:|
| Decoupled | 0.730335 | 0.149419→0.158447 | 0.259324→0.285102 | 0.328437→0.333528 |
| Hybrid α=1 | 1.652191 | 0.309236→0.264497 | 0.158513→0.140109 | 0.220641→0.231109 |
| Hybrid α=2 | 2.279118 | 0.363950→0.295579 | 0.189141→0.155151 | 0.234230→0.254594 |

NOTSOFAR 129 meeting 및 LibriCSS 9 parent session을 각각 2,000회 paired bootstrap했다.
모든 query와 동일 parent의 녹음은 함께 재표집했다. 전체 값·신뢰구간은
`results/metrics/beyond_der_temperature/evaluation/summary.json`, 549개 모델–녹음 기록은
`per_recording.jsonl`에 있다. Figure `beyond_der_development_calibration_transfer`는
PDF/SVG/600 DPI PNG, 원본 CSV, 영문 caption으로 보존했다.

## 해석과 한계

**질문:** 개발 데이터에서 좋아진 confidence가 다른 녹음에서도 개선되는가?

**실제 근거:** 기본 손실 모델은 Dev NLL 0.193394→0.182223으로 좋아졌지만,
Test Brier는 두 데이터셋에서 모두 악화했다. NOTSOFAR Brier 차이의 95% 구간은
`[+0.007527,+0.010451]`, LibriCSS는 `[+0.024720,+0.026875]`다. Hybrid 두 모델은
LibriCSS Brier가 개선되었지만 ECE는 오히려 악화했다. 유리한 지표만 선택하지 않는다.

**범위 내 결론:** 이 로컬 모델들에서는 Dev calibration의 개선과 Test calibration의 개선이
일치하지 않았다. 하나의 confidence 지표가 좋아졌다는 이유로 복구 검증에 충분하다고
판단할 수 없다. 향후 verifier에는 복구·ID·단어 정확도를 직접 정의한 별도 정답과
독립적인 평가가 필요하다는 **설계 가설**을 제시할 수 있다.

**대안 설명:** 원 사전학습 부재, Dev의 checkpoint 선택 재사용, 도메인/화자 수 분포 차이,
ECE의 bin 의존성, 한 학습 seed가 결과에 영향을 줄 수 있다. 일반적인 보정 불가능성이나
새 시스템의 novelty를 증명하지 않는다. LibriCSS의 reference count는 모두 8이다.

양의 온도는 0.5 경계를 바꾸지 않으므로 **화자 수 변화 0건**이다. DER·화자 누락·음향
복구가 개선되었다고 주장하지 않는다. 존재 rank의 확률은 실제 화자 ID, 누락 발화 복구,
ASR 및 생성 음향 artifact의 correctness probability가 아니다. 따라서 Experiment E의
false-recovery calibration 전체를 완료로 표시하지 않는다.

## 재실행

```bash
env CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv-gpu/bin/python -m experiments.beyond_der_temperature development --output results/metrics/beyond_der_temperature_new
.venv/bin/python -m experiments.beyond_der_temperature fit --output results/metrics/beyond_der_temperature_new
.venv/bin/python -m experiments.beyond_der_temperature evaluate --output results/metrics/beyond_der_temperature_new
.venv/bin/python -m experiments.beyond_der_temperature_figure
.venv/bin/python -m scripts.validate_existence_calibration
```

새 추론·적합·평가에는 새 출력 경로를 사용한다. Figure와 validator의 기본 입력은 이번
검증 출력 `results/metrics/beyond_der_temperature`이다. 성공 exit code와 실제 argv는
`results/logs/beyond_der_temperature_*_receipt.json`에 남겼다.

## 원 재현의 미해결 조건

이 후속 작업이 원 80,000시간 사전학습, MCA teacher 및 독립 RTM/MC 학습,
SpatialNet/PATSE 원 데이터 학습을 대신하지 않는다. 모델별 남은 요구사항은
`docs/remaining_reproduction_requirements.md`에 유지한다.

추가로 확인한 PhaseCoder 공개 GitHub issue에는 label/평가 설정 답변이 없었고,
HAMLET의 RSL2019 Hugging Face 저장소는 README와 `.gitattributes`만 제공했다.
원 데이터 저자 페이지는 기존 Zenodo archive로 연결되며 별도 80개 평가 목록을
제공하지 않았다. OpenReview API 조회는 403이었다. 기록과 해시는
`docs/sources/remaining_training_followup/audit.json`에 있다. 이는 확인한 경로의 결과이며,
다른 공개 자료가 전혀 없다는 증명이 아니다. 임의 subset이나 각도 label을 만들어 원 평가로
기록하지 않았다.
