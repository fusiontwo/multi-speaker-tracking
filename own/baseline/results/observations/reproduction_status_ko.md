# 네 로컬 데이터셋의 Baseline 평가 및 연구 관찰

완료 기준은 방법 구현과 가중치, 지정 데이터에서의 실제 평가, 연구 질문 A–E의 실측 근거다. 원 실험표 전수 복제와 사전학습 반복은 이 프로젝트의 종료 조건에서 제외했다. 이 문서의 로컬 평가는 지정 데이터의 실제 녹음에 한정한다.

| 모델 | 구현과 로컬 평가 상태 | 모델별 결론·한계 |
|---|---|---|
| [Beyond DER](../../baselines/beyond_der/README.md) | 로컬 학습 모델 평가 완료 | TA·EDA 및 hybrid의 화자 누락과 혼동을 세 데이터셋에서 대조했다. 개발 집합은 가중치 선택에 사용했다. |
| [MCA-DCF-DS](../../baselines/mca_dcf_ds/README.md) | 구성요소 평가 완료 · 완성 모델 미확보 | 채널 변경·복구에 따른 이득과 기존 화자 훼손, 단어 삽입을 같은 녹음에서 검증했다. |
| [SpatialNet](../../baselines/spatialnet/README.md) | 공식 구조 검증 · 중간 가중치 진단 | LibriCSS 시험 전체의 1,000회 체크포인트가 원 채널보다 높은 WER을 보였다. 개발 544발화에서는 2,100회 모델의 WER이 내려갔다. |
| [PATSE](../../baselines/patse/README.md) | 구조·감독 경로 검증 · 최종 가중치와 타깃 DOA 부족 | 네 코퍼스에서 신뢰할 수 있는 화자별 DOA 조건을 구성할 수 없어 PATSE 실패율을 산출할 수 없다. |
| [PhaseCoder](../../baselines/phasecoder/README.md) | 공식 가중치 검증 · 임베딩 평가 완료 | NOTSOFAR의 동일 발화에서 IPD와 임베딩의 식별 정확도 및 서로만 성공한 사례를 측정했다. |
| [ArrayDPS](../../baselines/arraydps/README.md) | 공식 가중치 검증 · 대표 중첩 구간 평가 | LibriCSS 개발 10구간·NOTSOFAR 시험 1구간을 처리했다. NOTSOFAR 단일 사례의 cpWER는 원음 10/20, 분리 19/20이었다. |
| [RAISE](../../baselines/raise/README.md) | 분기 실행 검증 · 로컬 추론 정답 부재 | 네 코퍼스 모두 원 태스크의 음향 추론 질문·정답이 없어 RAISE 정확도나 복구 실패에 관한 로컬 결론은 유보했다. |

## 실험 A–E

- **A · 전수 실패 분석**. 기준 TA로 화자 구간 정답이 있는 378녹음·90,922발화 전체를 채점했다. 208개는 기존 추론을 재사용하고 170개는 같은 가중치로 추론했다. Train, 가중치 선택 Dev, 독립 Test를 구분했다. MCoRec 시험 67개의 명단 크기 평가와 WOLF 14게임의 무라벨 공간 통계는 별도 결과다. [470개 조건별 통계와 신뢰구간](../tables/local_failure_strata.csv) · [녹음별 근거](../failure_analysis/local_census/recordings.csv)
- **B · 공간 정보**. NOTSOFAR 시험에서 IPD와 PhaseCoder의 동일 구간 식별 정확도는 53.21%와 52.52%였다. 두 조건 차이의 95% 구간은 −1.52~+0.18%p였다. LibriCSS의 301개 초기 누락 발화에서 2·4·7채널 고정 구성은 각각 17·124·150건을 복구했다. 화자 식별과 활동 복구의 분모를 구분했다. [특징 비교](../metrics/phasecoder_full_probe/summary.json) · [실제 채널별 복구](../metrics/estimated_spatial_channels/summary.json)
- **C · Oracle**. LibriCSS에서 행동마다 정답으로 화자 ID를 다시 매칭하면 합집합 159건·최선 고정 150건이었다. 최초 예측 ID에 고정하면 두 값 모두 150건이었다. NOTSOFAR 80회의에서는 예측 ID 고정 후에도 780건·719건으로 61건 차이가 남았다. [LibriCSS](../metrics/libricss_joint_failure/estimated_alignment_summary.json) · [NOTSOFAR](../recovery_oracle/notsofar_sc_array/summary.json)
- **D · 예산**. LibriCSS에서 약 1,522초의 한도 아래 저신뢰 녹음을 먼저 처리한 고정 7채널은 100건을 복구했다. 정답으로 처리할 녹음을 고르는 고정 7채널은 129건, 채널까지 고르는 동적 상한은 137건이었다. 평가한 단계의 실제 경과시간이며 완전한 서비스 지연·FLOPs는 미측정이다. [정책별 비용·훼손](../metrics/estimated_spatial_channels/budget_summary.json)
- **E · 훼손**. NOTSOFAR 80회의에서 최선 고정 행동이 719건을 복구하면서 기존 포착 1,390건을 잃었다. 별도 대표 회의의 두 장치에서 분리 후 삽입 단어 2,808개 중 2,104개가 다른 스트림의 동시간대 동일 단어와 겹쳤다. 실제 중복과 음향 생성 여부는 별도 정답이 필요하다. [활동 훼손](../recovery_oracle/notsofar_sc_array/summary.json) · [삽입 단어의 시간·화자 대조](../failure_analysis/notsofar_separated_words/test/scores_first_pair/summary.json)

## 설계 근거

최초 후보에 화자 ID가 없는 경우와, 이미 있는 ID가 잘못 배정된 경우에 서로 다른 처리가 필요하다는 가설을 제시한다. 새 화자 후보 추가와 ID 검증을 먼저 평가하고, 동일 예산의 고정 7채널 저신뢰 재처리를 기준으로 둔다. 검증 지표는 신규 복구·기존 정답 훼손·삽입 단어를 함께 사용한다. 개선 효과는 Ours의 독립 실험으로 확인해야 한다.

## 범위 및 결과 파일

원본 파일은 수정하지 않았다. 구간 정답·채널 기하·화자별 위치·정합된 깨끗한 원음·질문 정답이 없는 셀은 원 단위 채점에서 제외했다. 부분 모델, 외부 음원, 정답 조건부 상한, 배포 가능한 정책을 구분했다.

[로컬 평가 보고서 PDF](local_evaluation_report.pdf) · [연구 관찰 보고서 PDF](local_research_observation_report.pdf) · [7×4 평가 및 사유](../tables/local_baseline_dataset_status.csv) · [지표와 효율](../tables/local_baseline_metrics.csv) · [우선 Figure 및 원자료](local_figure_index.json) · [재실행 방법](../../docs/local_evaluation.md)

[7개 모델별 다섯 가지 검증 항목 및 실제 학습 조건](../../docs/local_method_readiness_ko.md) · [추론·학습 진입점과 근거 파일 해시](../tables/local_model_readiness.csv)

동일 19,331개 발화, 80회의의 정답과 활동 출력을 다시 매칭했다. 3개 행동의 고유 복구는 43·18·74건이고 645건이 두 가지 이상에서 복구됐다. 가장 많은 누락을 복구한 Rockfall NSD는 순복구 −671건, Plaza NSD는 +47건이었다. 정수 시간 경계에서 합집합·최선 고정은 781·721건이 된다. Rockfall NSD가 추가한 구간 중 3,296개는 그 화자의 정답 활동과 전혀 겹치지 않았다. [발화별 검산과 지표 정의](../recovery_oracle/notsofar_sc_array/reaudit/summary.json) · [복구·훼손 그림](../figures/local_closeout/notsofar_oracle_audit.pdf)

공식 NOTSOFAR 80회의·160장치의 원 채널 전사와 전체 화자별 단어 채점을 완료했다. SC 및 SC→NSD 구성요소의 tcpWER은 59.61% 및 58.94%였다. [주최 측 ASR 채점](../metrics/notsofar_native_whisper/test/scores/summary.json) · [구성요소 채점](../metrics/notsofar_challenge_sc_nsd/test/scores/summary.json)

ArrayDPS의 실제 NOTSOFAR 대표 구간에서 원 채널과 분리 후 단어 편집 수는 각각 10개, 19개였다. 동일한 8 kHz 대역폭, 정답 화자 수와 구간을 사용했다. [파형·전사·연산 시간](../metrics/arraydps_local_notsofar/summary.json)
