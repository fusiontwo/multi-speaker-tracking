# 감독 학습 구현 보완 — 완료와 미완료

이 문서는 이전 113-test 검증 시점의 기록입니다. 이후 원 LibriCSS ASR worker와 SpatialNet 연결 시험이 추가되어 해당 코드 통합 미완료 항목은 해소됐습니다. [후속 구현·실행·남은 한계](original_asr_followup.md)를 함께 확인하세요. 원 학습 코퍼스와 전체 학습은 여전히 미완료입니다.

7개 논문의 원 실험 전체 재현은 아직 미완료입니다. 이 보완 작업은 SpatialNet/PATSE의 학습 코드와 검증을 추가하며, 기존 A–E 결과에 미실행 성능을 추가하지 않습니다.

| 항목 | 실제 완료 | 아직 미완료 |
|---|---|---|
| SpatialNet | 원 Small/Large 전체 구조, 16kHz·7채널, 원 SA-SDR/PIT·simulator 연결, 학습/재시작/연속 추론 코드, 실제 정렬 샘플 검증 | 원 LibriSpeech100/360·REVERB noise·RIR 코퍼스, 원 session0 ASR worker, 전체 학습·Test |
| PATSE | 연결된 전체 구조의 Eq12–14 학습, 정답/DOA 검증 manifest, 저장 모델 추론, 전체 모델 감독 손실·재시작 소프트웨어 시험 | 원50h/6h 코퍼스, 실제 음성 전체 학습, VAD/ASR 평가, 비공개 구성 확인 |
| 기존 5개 모델 | 이전 보고서의 실제 실행 결과 유지 | 각 status.json의 원 학습·가중치·프로토콜·전체 평가 미완료 항목 유지 |

SpatialNet은 NOTSOFAR 공개 원 샘플의 실제 정렬된 음성과 direct-plus-early 정답으로 검증했습니다. 논문의 direct-path 학습과는 다릅니다. Small/Large 모두 batch2·4초, 실제 비어 있는 출력 스트림, 3회 업데이트, 별도 다음 업데이트 재시작 일치, 원 코드와 재계산의 gradient 일치, 전체10초 출력 보존을 확인했습니다. Small1,772,660개/Large8,411,428개 파라미터를 유지했고 측정 최대 GPU 할당은 각각2.385/5.303GiB였습니다. 이 메모리는 검증 오버헤드를 포함하며 모델 효율 순위가 아닙니다.

PATSE는 실제 녹음에 없는 정답 위치·clean reference를 만들지 않았습니다. 별도 해석적 평면파 시험만으로 전체27,660,971개 파라미터의 감독 손실/학습/재시작을 검증했습니다. 이는 실제 음성 성능 근거가 아닙니다. 저장 후 다음 업데이트는 이번 실행에서 bitwise 일치했지만 원 CUDA 연산의 비결정성 때문에 일반적인 보장은 하지 않습니다. 정확히18개 미연결 파라미터는 원 TIGER 코드에도 존재함을 독립 검사했고 제거하지 않았습니다. 나머지 연결된 파라미터는 모두 유한한 gradient를 확인했습니다.

전체 단위 테스트는 최종 실행에서113개 통과했습니다. 직전 실행의112개 통과/1개 실패는 CPU safetensors 누락이 원인이며, 의존성 설치 후 성공했습니다. 초기 PATSE CUDA 결정성 제한, 원 코드의 미사용 파라미터 검사 실패도 원 로그와 수정 전 소스를 보존했습니다.

실제 완료 영수증과 독립 해시 검증은 `results/logs/supervised_extension_validation.json`에 있습니다. 원 데이터는 수정하지 않았습니다. 별도 원 학습을 완료한 checkpoint처럼 시험 가중치를 사용하는 것은 코드에서 거절합니다.

현재 사용자 확인 하드웨어는 RTX5080 16GB 한 장이며 추가 GPU는 없습니다. 이번 전체 구조 검증은 그 카드에서 완료했습니다. 남은 문제를 GPU 용량만으로 설명하지 않습니다: 저장공간 약2.2GiB, 원 학습 자료와 일부 미공개 설정, RAISE router API 인증도 미해결입니다. 원 자료 없는 실험·미측정 복구 결과·원 논문 수치를 생성하거나 완료로 표시하지 않습니다.

## 실제 실행 명령

```bash
.venv-gpu/bin/python -m baselines.spatialnet.validate_supervised --size small --output results/metrics/spatialnet_supervised_contract_small_v3
.venv-gpu/bin/python -m baselines.spatialnet.validate_supervised --size large --output results/metrics/spatialnet_supervised_contract_large
.venv-gpu/bin/python -m baselines.patse.validate_supervised --output results/metrics/patse_supervised_contract_v3
.venv/bin/python -m pytest -q tests
.venv/bin/python -m scripts.validate_supervised_extension
```

이미 있는 출력 경로는 덮어쓰지 않으므로 재실행에는 새 출력 디렉터리를 지정합니다. 원 실행의 전체 argv·시작/종료·반환 코드는 `results/logs/*supervised*receipt.json`에 있습니다. 실제 학습 명령·필수 데이터 스키마·미확정 옵션은 각각 Baseline README에 명시했습니다.
