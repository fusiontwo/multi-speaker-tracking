# API 보류 후 실제 구현·검증 결과

**7종 원 논문 완전 재현과 전체 A–E 실험은 아직 완료되지 않았다.**
이 문서는 구현·실행한 보완 사항과 남은 요구사항을 분리한다.
사용자 지시에 따라 GPT-4o-mini 호출 및 이에 의존하는 RAISE 전체 평가는 보류했다.
이번 작업에서는 OpenAI API를 호출하지 않았다. 키 설정을 재요청하지 않는다.

## 실제로 완료한 사항

### 1. 중간 캐시의 무손실 보관

완료된 NSD 60개 녹음의 `gmm_spliced.ark`와 `ivector_spliced.ark` 120개를
7,356,639,882바이트에서 1,012,506,534바이트로 압축했다. 확보한 용량은
**6,344,133,348바이트**다. 각 파일은 압축 해제 SHA256이 원본과 같음을 확인한 후
중간 ARK를 제거했다. 원본 데이터셋·최종 확률·예측·평가 결과는 변경하지 않았다.
압축본, 원본/압축 SHA256, 파일별 영수증과 복원 명령을 보존했다.

```bash
.venv/bin/python -m scripts.archive_nsd_frontends --restore
```

복원에는 원래 크기의 여유 공간이 필요하다. 현재 분석과 NSD 추론은 보존된
`features.npz`와 최종 출력으로 실행하며, 중간 Kaldi ARK를 직접 재사용할 때만 복원한다.
근거: `results/metrics/nsd_full_cohort/frontend_archive.json`.

### 2. clean reference 시간 정렬의 독립 구간 검증

LibriCSS 개발 녹음 6개에서 1,103개 겹치지 않는 단독 발화 구간을 실제로 읽었다.
화자별 시간 순서에서 번갈아 calibration/validation으로 나누었다. 별도 calibration
구간만으로 녹음별 공통 시간축 기울기와 화자별 지연을 추정했다. 입력 마이크 채널을
이동하거나 모델 출력에 맞춰 정답을 조정하지 않았다. Test 음성은 읽지 않았다.

- 562개 calibration, 541개 validation 구간을 측정했다.
- 0L은 최소 calibration 조건을 충족하지 않아 보정 모델을 만들지 않았다.
- 나머지 5개 녹음의 추정 시간축 차이는 14.13–16.16 ppm이다.
- 동일한 validation 464개에서 고정 지연의 중앙 절대 오차는 28.393 sample,
  선형 시간축 보정의 중앙 절대 오차는 1.565 sample이다.
- 그러나 95백분위 오차는 각각 103.203 / 112.004 sample이다. 꼬리 오차는 개선되지 않았다.
- 사전 고정한 화자별 중앙값 0.5 sample 이하·95백분위 2 sample 이하 조건은
  40개 화자–녹음 중 4개만 통과했다. 완전한 녹음 단위 통과는 **0/6**이다.

따라서 SI-SDR/SDR 산출을 허용하지 않았다. 시간축 차이는 데이터로 확인한 현상이며,
독립 측정된 하드웨어 클럭 오차라는 인과적 결론은 아니다. 이 정렬을 통과하더라도
clean playback stem이 reference microphone의 reverberant source image가 되는 것은 아니다.
개발 조건 6개가 같은 parent session에서 나왔으므로 모집단 신뢰구간을 만들지 않았다.

Figure `libricss_reference_clock`은 PDF/SVG/600 DPI PNG, 전체 측정 CSV와 영문 caption을
함께 저장했다. 이는 데이터 정렬 진단이며, Baseline 실패율이나 새 시스템의 Observation으로
과장하지 않는다. 최초 구현의 optimizer Jacobian 가변성 우려를 수정하고 v2로 재실행했다.
이 데이터의 실제 수치는 동일하지만 최초 코드·로그·대체 이유도 보존했다.

### 3. MCA의 mask 목적함수와 공식 MVDR 경로

| 수식/구성요소 | 새 실행 코드 | 검증 범위 |
|---|---|---|
| DCF-DS Eq.23 source/mixture magnitude ratio | `baselines/mca_dcf_ds/paper_objective.py:ratio_mask_target` | 1보다 큰 ratio를 임의 clipping하지 않음; 0 분모는 미공개 규칙을 추측하지 않고 거절 |
| DCF-DS Eqs.21–24 / MCA Eq.5 | `paper_joint_loss` | **mask-domain** MAE와 activity BCE, 독립 gradient 검증. magnitude-domain 목적함수와 구분 |
| MCA가 인용하는 NOTSOFAR MVDR | `baselines/mca_dcf_ds/author_mvdr.py` | 원 WTA·SCM·선형 연립방정식·reference0 수치 함수 그대로 실행 |
| 실제 multichannel 입력→전체 MC→MVDR | `validate_mask_mvdr.py` | 공식 NOTSOFAR 10초 샘플 중 두 3초 구간, 실제 7채널, 3 output slots, 전체 61,086,340 parameters |

실제 전체 MC에서 mask loss에 대한 Adam update 3회를 실행했고, 두 출력 모두 원 MVDR
함수에서 유한한 complex STFT를 생성했다. 목표 손실은 0.487545→0.464582→0.450799다.
활동 입력은 공식 샘플의 oracle activity이며 **NSD joint training이 아니다**.
이 checkpoint는 `MC_mask_objective_software_fixture_not_trained_baseline`으로 표시했다.
데이터셋 정확도·복구 성공률은 계산하지 않았다.

원 activity score의 -1=비발화, 0=경계 에너지, 1=발화를 확인했다. 0은 입력 prior에서
명시적으로 비활성 처리하지만, 해당 시간 프레임을 supervised loss에서는 제외했다.
불확실한 activity를 확정 정답으로 채우지 않았다. 초기 잘못된 score 인코딩과 CUDA
결정론 환경 설정 누락으로 실패한 실행도 로그에 남겼다.

인용한 NOTSOFAR MVDR은 7채널을 전제로 한다. 다른 채널 수나 시간축 불일치를 거절하고,
원 코드의 자동 min-length 절단을 허용하지 않는다. 원 수치 함수의 WTA, 정규화하지 않은
SCM, 1e-15 diagonal floor 및 frequency0에만 적용되는 trace 보정은 그대로 보존했다.
STFT를 명시적으로 제공하므로 upstream 기본 512-point frontend를 사용하지 않는다.
원 MCA 저자의 미공개 beamformer 설정까지 확인되었다는 의미는 아니다.

중요한 잔여 사항: 인쇄된 speaker-mask MAE만 적용하면 noise head의 gradient가 0이다.
실제 실행에서도 이를 확인했다. 논문에 명시되지 않은 noise 학습 손실을 임의 추가하여
원 논문 구현이라고 부르지 않았다. 기존 `upstream.joint_loss`는 magnitude라는 인자명을
가진 미사용 helper이며, 새 명시적 mask-domain 경로와 혼용하지 않는다.

## 실행 명령과 증거

```bash
.venv/bin/python -m scripts.archive_nsd_frontends
.venv/bin/python -m experiments.libricss_reference_clock --output results/metrics/libricss_reference_clock_v2
env CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv-gpu/bin/python -m baselines.mca_dcf_ds.validate_mask_mvdr --output results/metrics/mca_mask_mvdr_contract_v3
.venv/bin/python -m experiments.reference_clock_figure
.venv/bin/python -m pytest -q tests
.venv/bin/python -m scripts.validate_non_api_followup
```

완료된 출력은 덮어쓰지 않는다. 재실행에는 새로운 출력 경로를 지정한다.
전체 unit test **150개**가 통과했다. 성공/실패 exit code와 정확한 argv는
`results/logs/*_receipt.json`, 보완 사항의 검증 결과는
`results/logs/non_api_followup_validation.json`에 있다.

## 완료되지 않은 요구사항

원 규모 사전학습·학습, 독립 RTM/MC/teacher, SpatialNet·PATSE 학습 데이터와 완료된
학습, PhaseCoder의 실제 label/preprocessing contract, ArrayDPS 원 벤치마크와 정렬,
전체 모델의 동일 조건 복구·실시간 비용·false recovery 평가는 남아 있다.
자세한 모델별 목록은 `docs/remaining_reproduction_requirements.md`와
`results/observations/completion_audit.json`에 유지한다. 공간 확보나 소프트웨어 테스트를
이 요구사항의 완료로 바꾸어 기록하지 않는다.
