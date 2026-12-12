# 전체 실험 결과

마감 결과 · 2026-12-04 09:01 KST · 20261203T233924KST

CI는 95%다. 표에서 —는 해당 측정이 없거나 분모가 0임을 뜻한다. 날짜별 상태와 분모는 [experiment_status.csv](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/experiment_status.csv) 및 [master_summary.json](/home/yereum/proj/multi-speaker/own/proposal/runs/20261203T233924KST/master_summary.json)에 기록한다.

## E00 · 원 제안서의 수치를 예측 원본에서 재현하는가?

**VERIFIED** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 원 제안서의 수치를 예측 원본에서 재현하는가? |
| 가설 | 화자 키와 지표 정의를 일치시키면 원 수치가 재현된다. |
| 설계 | 원본 5개 CSV에 대해 회의·발화 키와 시간을 검증했다. 독립 시간 배정과 단어 편집거리 최적 순열을 계산했다. |
| 독립 변수 | 모델, 취약 조건, 평가 시 매핑 범위 |
| 통제 변수 | 같은 902개 발화, 공통 등록, 정답 구간·전사 |
| 데이터·표본 | 902개, 47회, 5개 모델, 2,252.515 화자-초 |
| 기준선 | 원 그림과 fixed-ID 시간 오류 |
| 평가 지표 | SAE, DER, fixed-ID 시간, cpWER |

**정량 결과.** 902개 모두에서 4개 주요 모델의 오류 수는 Qwen 595, Astra 360, Spatial 107, Acoustic 45였다. 기존 4B는 630개다. 여섯 교집합과 원 DER·cpWER가 모두 일치했다. Qwen의 언어 모호 그룹과 전체를 비교하면 회의 전체에서 고정한 순열에서는 +0.81%p, 그룹 안에서 다시 맞춘 DER에서는 -4.41%p다. 순열 재추정 자체의 차이는 -5.23%p [-8.72, -2.64]였다.

| model | n | errors | SAE | DER | fixed_ID_time | cpWER |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen | 902 | 595 | 65.96 | 48.01 | 67.28 | 79.95 |
| Astra | 902 | 360 | 39.91 | 27.36 | 38.38 | 48.09 |
| Spatial | 902 | 107 | 11.86 | 5.10 | 12.24 | 8.36 |
| Acoustic | 902 | 45 | 4.99 | 1.47 | 1.47 | 1.79 |
| Qwen4B | 902 | 630 | 69.84 | 50.85 | 71.20 | 81.16 |

**통계적 불확실성.** 회의 10,000회 bootstrap. 원래 DER은 subset마다 순열을 다시 맞춘다.

**관찰.** 신원 보존이 핵심인 시스템에서는 fixed-ID SAE를 주 지표로, DER을 별도로 제시한다.

**실패 사례.** 언어 모델은 화자 순열을 허용하면 고정 ID 시간 오류보다 크게 낮아진다.

**다른 설명.** 조건별 화자 구성과 매핑 자유도가 DER을 낮출 수 있다.

**한계.** 예측·프롬프트 무결성과 실행 경로를 검사했다. 서버 가중치는 독립 고정할 수 없다.

**후속 검증.** 동일 매핑으로 조건 간 시간을 비교한다.

원자료 · [independent_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/independent_metrics.csv) · [provenance.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/provenance.json) · [speaker_recall.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/speaker_recall.csv) · [fixed_identity_confusions.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/fixed_identity_confusions.csv) · [meeting_bootstrap.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/meeting_bootstrap.csv) · [per_meeting.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/per_meeting.csv) · [challenging_vs_remaining.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/challenging_vs_remaining.csv) · [baseline_audit_report.md](/home/yereum/proj/multi-speaker/own/proposal/experiments/E00_baseline_audit/results/20261203T233924KST/baseline_audit_report.md)

## E01 · 902개가 전체 회의를 대표하는가?

**VERIFIED** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 902개가 전체 회의를 대표하는가? |
| 가설 | 등록·중첩 필터가 평가 대상을 강하게 선택한다. |
| 설계 | 공식 split의 모든 로컬 전사를 다시 읽어 엄격한 교차 여부, 화자별 첫 세 예시, 마지막 등록 종료 시각을 재구성했다. |
| 독립 변수 | 선택 단계, 발언 빈도, 음성 에너지, 등록 3개와 1개 |
| 통제 변수 | 버전·배열·회의 단위 ID, 평가 시각이 등록보다 늦어야 한다. |
| 데이터·표본 | 원 전사 58,428개·237회. A 902, B 616, C 1,272 |
| 기준선 | 전체 대 선정 집합, 공식 평가 B 대 완화 C |
| 평가 지표 | 회의·화자·시간 coverage, 선택률, 짝지은 SAE |

**정량 결과.** 58,428개 원 구간 중 902개(1.54%)가 남았다. B와 같은 616개를 C의 1-shot 등록으로 바꾸면 음성 오류가 5.52%p [2.66, 8.63] 증가했다. 추가된 656개에서 C의 음성 오류율은 15.40%다. C-new의 28개 회의 중 28개의 등록 화자 명단이 B에 이미 등장했고 모든 회의실도 B와 겹쳤다. 공식 평가 B의 회의들을 공유 화자 별칭으로 연결하면 독립 연결 집합은 1개다. 제외된 57,526개 중 두 인코더 점수를 정의할 수 있었던 발화는 2,443개였다. 나머지는 추정값을 넣지 않았다.

| population | model | n | meetings | errors | sae | low | high | B_sae | delta_C_minus_B | delta_low | delta_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all C | Spatial | 1272 | 62 | 158 | 12.42 | 6.77 | 18.57 | — | — | — | — |
| all C | Acoustic | 1272 | 62 | 166 | 13.05 | 9.23 | 17.00 | — | — | — | — |
| all C | Qwen | 4 | 1 | 1 | 25.00 | 25.00 | 25.00 | — | — | — | — |
| B keys | Spatial | 616 | 34 | 74 | 12.01 | 4.66 | 21.15 | 13.64 | -1.62 | -7.34 | 2.91 |
| B keys | Acoustic | 616 | 34 | 65 | 10.55 | 6.69 | 15.32 | 5.03 | 5.52 | 2.66 | 8.63 |
| additional C keys | Spatial | 656 | 62 | 84 | 12.80 | 6.43 | 19.93 | — | — | — | — |
| additional C keys | Acoustic | 656 | 62 | 101 | 15.40 | 10.24 | 20.24 | — | — | — | — |
| additional C keys | Qwen | 4 | 1 | 1 | 25.00 | 25.00 | 25.00 | — | — | — | — |

**통계적 불확실성.** 회의 단위 비율 CI. 모든 회의의 공식 녹음 길이를 대조했다. 로컬 파형이 없는 회의의 SNR은 결측이다.

**관찰.** 모델 정확도 옆에 회의·화자·발화 coverage를 표시한다.

**실패 사례.** 평가 발화가 한 개도 남지 않은 회의 및 화자가 많다.

**다른 설명.** 화자 발언 횟수는 겹침, 회의 유형 및 마지막 등록 시점과 함께 변한다.

**한계.** 데이터셋 익명 이름은 사람이 동일함을 보증하는 전역 ID가 아니다.

**후속 검증.** C와 B의 공통 키와 추가 키를 따로 분석한다.

원자료 · [flow.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/results/20261203T233924KST/flow.csv) · [official_time_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/results/20261203T233924KST/official_time_coverage.csv) · [raw_vs_selected_ambiguity.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/results/20261203T233924KST/raw_vs_selected_ambiguity.csv) · [speaker_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/results/20261203T233924KST/speaker_coverage.csv) · [speaker_selection_quartiles.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/results/20261203T233924KST/speaker_selection_quartiles.csv) · [meeting_inventory.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/results/20261203T233924KST/meeting_inventory.csv) · [protocol_C_vs_B.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E01_dataset_audit/results/20261203T233924KST/protocol_C_vs_B.csv)

## E02 · 이전 등록 발화의 수와 시간이 성능을 얼마나 설명하는가?

**PARTIAL** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 이전 등록 발화의 수와 시간이 성능을 얼마나 설명하는가? |
| 가설 | ECAPA에서 추가 등록의 효과가 크고 그 이득은 감소할 수 있다. |
| 설계 | 평가 발화를 등록에서 전부 제외하고 동일한 seed와 등록 구간을 공유했다. 초 기준 마지막 예시를 자르고 시간 정렬된 완전 단어만 L 입력으로 썼다. |
| 독립 변수 | 화자당 1·2·3·5·10·전체 및 1·3·5·10·20초, seed 7·19·31 |
| 통제 변수 | 각 dose의 동일 표적, 모달리티 간 동일 참조, 시간 인과성 |
| 데이터·표본 | NOTSOFAR 902개, 47회. 외부 10개 참조 가능 고정 표적 69개 |
| 기준선 | 원 3-shot과 새 3-shot을 별도 보존, 가능한 dose 공통집합 |
| 평가 지표 | SAE, coverage, seed 변이 |

**정량 결과.** 같은 A902에서 ECAPA의 seed 평균 SAE는 1·2·3개와 가능한 전체에서 12.38·6.43·5.21·3.99%였다. 5·10개가 불가능한 A의 구조를 확인했다. 외부 고용량 패널에서 AMI 9개/1회, ICSI 60개/2회가 10개를 충족했다. ICSI 동일 60개에서 1·3·5·10개를 사용한 ECAPA SAE는 43.33·39.44·37.22·37.22%였다. 독립 회의가 두 개라 포화를 단정하기 어렵다. 원 3개 등록 안에서 화자당 1개씩 2개 시드로 뽑고 같은 10턴을 고정한 Astra의 공식 평가 34개에서 1→3개 SAE는 58.82→44.12%, 순개선 +14.71%p [-1.51, 32.35]였다. 세 모달리티에 정확히 같은 등록 ID를 썼다. 원 3개 등록 안에서 화자당 1개씩 2개 시드로 뽑고 같은 10턴을 고정한 Spatial의 공식 평가 34개에서 1→3개 SAE는 10.29→11.76%, 순개선 -1.47%p [-4.41, 0.00]였다. 세 모달리티에 정확히 같은 등록 ID를 썼다. 원 3개 등록 안에서 화자당 1개씩 2개 시드로 뽑고 같은 10턴을 고정한 Acoustic의 공식 평가 34개에서 1→3개 SAE는 8.82→2.94%, 순개선 +5.88%p [1.47, 11.76]였다. 세 모달리티에 정확히 같은 등록 ID를 썼다. 동일 Astra 등록 payload를 사용한 로컬 Qwen 4b-control에서 완성된 공식 34개 표적의 등록 1→3개 SAE는 75.00→70.59%, 순개선 +4.41%p [-8.82, 19.12]였다. 동일한 체크포인트, 2개 스레드, 매 호출 프롬프트 캐시 해제로 두 등록량을 새로 실행했다. AMI·ICSI의 사전 표집 2개 표적에 같은 2개 시드와 여섯 등록량을 모두 실행했다. 1개·3개·10개·과거 전체 등록의 Qwen 4B Q4 오류율은 100.00%, 100.00%, 50.00%, 100.00%였다. 같은 참조 ID로 실행한 ECAPA를 별도 열에 제공한다. 전체 참조의 문맥 초과도 오류에 포함한다. 1·2·3·5·10개 등록량을 모두 채운 별도 외부 공통 표적은 6개(3회, 두 시드)였다. Qwen 4B Q4의 1개와 10개 SAE는 100.00%, 66.67%였다. 전체 과거까지 끝난 표본과 분모가 다르다.

| axis | dose | model | n | coverage | sae | low | high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | 1 | Spatial | 902 | 1.00 | 7.95 | 3.58 | 13.47 |
| count | 1 | Acoustic | 902 | 1.00 | 12.38 | 8.98 | 16.71 |
| count | 2 | Spatial | 902 | 1.00 | 10.64 | 4.99 | 17.87 |
| count | 2 | Acoustic | 902 | 1.00 | 6.43 | 4.04 | 9.50 |
| count | 3 | Spatial | 902 | 1.00 | 9.65 | 4.36 | 16.39 |
| count | 3 | Acoustic | 902 | 1.00 | 5.21 | 3.23 | 7.71 |
| count | all | Spatial | 902 | 1.00 | 9.87 | 4.69 | 16.50 |
| count | all | Acoustic | 902 | 1.00 | 3.99 | 2.33 | 6.16 |
| seconds | 1 | Spatial | 902 | 1.00 | 9.94 | 5.07 | 16.02 |
| seconds | 1 | Acoustic | 902 | 1.00 | 14.26 | 11.38 | 17.69 |
| seconds | 3 | Spatial | 770 | 0.85 | 8.10 | 3.58 | 14.37 |
| seconds | 3 | Acoustic | 770 | 0.85 | 6.49 | 4.28 | 9.23 |
| seconds | 5 | Spatial | 593 | 0.66 | 8.49 | 2.77 | 16.53 |
| seconds | 5 | Acoustic | 593 | 0.66 | 5.34 | 3.24 | 8.21 |
| seconds | 10 | Spatial | 131 | 0.15 | 8.40 | 0.00 | 24.43 |
| seconds | 10 | Acoustic | 131 | 0.15 | 4.07 | 0.00 | 8.13 |

**통계적 불확실성.** seed 측정을 먼저 발화별로 평균한 후 회의 bootstrap. 분모가 변하는 초 기준 결과 별도.

**관찰.** 추가 참조를 요청하는 비용과 과소대표되는 화자를 함께 평가한다.

**실패 사례.** A에서 모든 화자에게 5·10개 또는 20초를 확보한 회의가 없다.

**다른 설명.** 참조 수와 단어 수, 주제 다양도, 음질이 동시에 변한다.

**한계.** 외부 고용량 패널은 기존 E08 표적을 모두 등록에서 제외한 별도 코호트다.

**후속 검증.** 높은 등록량에서도 같은 평가 신원을 유지한다.

원자료 · [sv_summary.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/sv_summary.csv) · [coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/coverage.csv) · [matched_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/matched_coverage.csv) · [language_predictions.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/language_predictions.csv) · [coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/external/coverage.csv) · [metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/external/metrics.csv) · [local_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/astra_dose/local_metrics.csv) · [local_scored.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/astra_dose/local_scored.csv) · [high_dose_4b_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/external/high_dose_4b_metrics.csv) · [high_dose_4b_rows.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/external/high_dose_4b_rows.csv) · [matched_modality_dose_interaction.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E02_enrollment_ablation/results/20261203T233924KST/astra_dose/matched_modality_dose_interaction.csv)

## E03 · 과거 문맥이나 후보 설명을 바꾸면 언어 오류가 감소하는가?

**PARTIAL** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 과거 문맥이나 후보 설명을 바꾸면 언어 오류가 감소하는가? |
| 가설 | 더 긴 문맥과 후보 제한이 유용할 수 있으나 일관된 효과는 자료로 검증해야 한다. |
| 설계 | Qwen 30B/4B GGUF greedy 및 Astra 구독 호출. 0·3·10·20·30·전체 이전 발화, 후보 설명·주제 단어·S/V 상위 2개·문법 제한·이전 예측 조건을 저장한다. |
| 독립 변수 | 문맥 길이, 제공 정보, 후보군, 조건부 출력 |
| 통제 변수 | 동일 표적·등록·시스템 지시문. 순차 조건은 이전 직접 예측만 기록한다. |
| 데이터·표본 | 원 통제 집합 902개와 모델·조건별 완료 키. Astra는 사전 표집 47개 표적×6조건 |
| 기준선 | 원 10-turn의 동일 키 예측 및 여섯 조건이 모두 완료된 발화 |
| 평가 지표 | SAE, DER, 입력토큰, 후보 포함률, 원본 대비 차이 |

**정량 결과.** 기존 원 문맥 10개의 입력 해시를 대조했다. 실제 S/V 상위 두 후보의 정답 포함률은 공식 평가 98.05% [96.69, 99.13]. 아래 표에서 독립적으로 완료한 키, 실제 토큰 수 및 같은 키의 원 모델 차이를 볼 수 있다. Qwen의 여섯 조건이 모두 끝난 공식 평가 34개에서 문맥 0개와 같은 실행의 10개 간 SAE 차이는 -11.76%p [-26.47, 0.00]였다. Astra의 여섯 조건이 모두 끝난 공식 평가 34개에서 문맥 0개와 같은 실행의 10개 간 SAE 차이는 +17.65%p [0.00, 35.29]였다. 확장 문맥용 런타임에서 동일 10턴 프롬프트를 다시 실행하자 Qwen 표적 55개 중 5개의 출력 ID가 보관본과 달랐다. 새 문맥 효과는 새 10턴 대조군에 짝지었다. 양쪽에서 여섯 문맥이 모두 완료되고 실제 입력 해시를 대조한 동일 공식 평가 34개에서 10턴→0턴의 SAE 변화는 Qwen -11.76%p, Astra +17.65%p, 변화의 차이는 -29.41%p [-52.94, -8.82]였다. 회의당 한 표적의 비교다. 원래 1,024-token·8-thread 옵션 및 행 순서로 재실행한 332개에서 4개 ID가 달랐다. 원본 파일은 해시가 일치한다. 개발 회의의 고정 12키로 Qwen의 ctx0를 선택했다. 같은 공식 평가 34개에서 원 10턴 대비 SAE 순감소는 +11.76%p [0.00, 26.47]다. 개발 회의의 고정 12키로 Qwen4Q의 ctx20를 선택했다. 같은 공식 평가 9개에서 원 10턴 대비 SAE 순감소는 +11.11%p [0.00, 33.33]다. Astra 282건(47회×6조건)은 입력 해시와 유효 ID가 전부 일치했다. 공식 평가 34개의 10턴 15오류에서 전체 과거(중앙 145.5턴)는 6오류로 줄었다. 10복구·1신규, 26.47%p [8.82, 44.12], 5개 문맥 Holm p=0.059, 9개 방 단위 Holm p=0.156. 한 회의에서 일부 표적만 평가한 문맥 조건에는 전체 회의 DER을 기재하지 않았다. 고정 ID 시간 오류와 기존 전체 회의 순열을 적용한 시간 오류를 별도로 계산했다. 좁은 조건만으로 순열을 재학습한 값은 진단용 열에 보존했다.

| model | condition | n | meetings | sae | fixed_id_time_error | archived_meeting_map_time_error | delta_pp | avg_tokens | invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Astra | base10 | 34 | 34 | 44.12 | 37.01 | 19.05 | 0.00 | 7628.74 | 0 |
| Qwen | base10 | 34 | 34 | 76.47 | 84.68 | 40.14 | 0.00 | 465.03 | 0 |
| Qwen4Q | base10 | 9 | 9 | 44.44 | 41.90 | 24.00 | 0.00 | 465.89 | 0 |
| Qwen | constrained | 28 | 28 | 75.00 | 87.02 | 52.17 | 3.57 | 464.54 | 0 |
| Qwen4Q | constrained | 8 | 8 | 37.50 | 33.89 | 13.52 | 0.00 | 478.12 | 0 |
| Astra | ctx0 | 34 | 34 | 61.76 | 67.45 | 61.95 | 17.65 | 7461.21 | 0 |
| Qwen | ctx0 | 34 | 34 | 64.71 | 70.66 | 45.72 | -11.76 | 320.85 | 0 |
| Qwen4Q | ctx0 | 9 | 9 | 44.44 | 32.83 | 30.44 | 0.00 | 305.11 | 0 |
| Astra | ctx20 | 34 | 34 | 29.41 | 27.49 | 24.09 | -14.71 | 7795.41 | 0 |
| Qwen | ctx20 | 34 | 34 | 67.65 | 76.17 | 52.98 | -8.82 | 607.94 | 0 |
| Qwen4Q | ctx20 | 9 | 9 | 33.33 | 29.78 | 24.00 | -11.11 | 607.78 | 0 |
| Astra | ctx3 | 34 | 34 | 50.00 | 46.21 | 40.16 | 5.88 | 7528.97 | 0 |
| Qwen | ctx3 | 34 | 34 | 67.65 | 71.58 | 44.79 | -8.82 | 362.35 | 0 |
| Qwen4Q | ctx3 | 9 | 9 | 33.33 | 29.78 | 24.00 | -11.11 | 355.56 | 0 |
| Astra | ctx30 | 34 | 34 | 26.47 | 25.54 | 24.09 | -17.65 | 7930.56 | 0 |
| Qwen | ctx30 | 34 | 34 | 67.65 | 71.98 | 40.99 | -8.82 | 747.91 | 0 |
| Qwen4Q | ctx30 | 9 | 9 | 44.44 | 32.83 | 24.00 | 0.00 | 768.22 | 0 |
| Qwen | description | 28 | 28 | 64.29 | 71.49 | 43.06 | -7.14 | 539.96 | 0 |
| Qwen4Q | description | 9 | 9 | 44.44 | 37.91 | 32.13 | 0.00 | 537.33 | 0 |
| Astra | full | 34 | 34 | 17.65 | 25.60 | 34.71 | -26.47 | 9342.85 | 0 |
| Qwen | full | 34 | 34 | 70.59 | 78.05 | 51.68 | -5.88 | 2224.68 | 0 |
| Qwen4Q | full | 9 | 9 | 55.56 | 62.00 | 59.89 | 11.11 | 1948.00 | 0 |
| Qwen | sequential | 28 | 28 | 46.43 | 44.97 | 47.49 | 0.00 | 462.79 | 0 |
| Qwen4Q | sequential | 8 | 8 | 62.50 | 42.20 | 20.42 | 12.50 | 489.25 | 0 |
| Qwen | sv_top2 | 28 | 28 | 39.29 | 44.60 | 66.41 | -32.14 | 482.14 | 0 |
| Qwen4Q | sv_top2 | 9 | 9 | 55.56 | 41.66 | 41.90 | 11.11 | 483.22 | 0 |
| Qwen | topics | 28 | 28 | 71.43 | 75.76 | 44.54 | 0.00 | 545.32 | 0 |
| Qwen4Q | topics | 9 | 9 | 55.56 | 40.96 | 41.62 | 11.11 | 541.56 | 0 |

**통계적 불확실성.** 같은 키 비교, 회의 bootstrap. 적은 표본의 subset별 재매핑 DER은 특히 낙관적이다.

**관찰.** 언어 호출 가치는 문맥 길이, 실제 후보 coverage와 호출비용을 함께 보고 판단한다.

**실패 사례.** S/V 후보에 참 화자가 없으면 언어 모델은 복구할 수 없다.

**다른 설명.** Q4와 BF16 차이, 서버 모델 변경, 캐시와 문맥 창·회의 구성의 영향.

**한계.** 관측한 진행률과 후보 포함률을 제시한다. Astra의 서비스 입력토큰에는 플랫폼 오버헤드가 포함된다.

**후속 검증.** 완료한 여섯 조건의 교집합으로 차이를 판단한다.

원자료 · [condition_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/condition_metrics.csv) · [astra_official_contrasts.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/astra_official_contrasts.csv) · [astra_context_fusion.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/astra_context_fusion.csv) · [context_model_interaction.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/context_model_interaction.csv) · [original_command_agreement.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/original_command_agreement.csv) · [original_command_predictions.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/original_command_predictions.csv) · [fresh_paired_context_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/fresh_paired_context_metrics.csv) · [baseline_rerun_agreement.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/baseline_rerun_agreement.csv) · [runtime_environment_agreement.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/runtime_environment_agreement.csv) · [runtime_factor_contrasts.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/runtime_factor_contrasts.csv) · [validation_selected_prompts.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/validation_selected_prompts.csv) · [common_targets.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/common_targets.csv) · [candidate_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/candidate_coverage.csv) · [context_strata.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/context_strata.csv) · [predictions.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E03_llm_context/results/20261203T233924KST/predictions.csv)

## E04 · 이진 텍스트 모호성은 실제 LLM 오류를 예측하는가?

**PARTIAL** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E04_linguistic_ambiguity/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 이진 텍스트 모호성은 실제 LLM 오류를 예측하는가? |
| 가설 | 가능한 후보 수만으로는 선택 빈도의 집중도를 표현하기 어렵다. |
| 설계 | 동결된 두 인코더에서 후보별 3개 예시 중 2개 평균 cosine을 사용했다. 모든 조합의 최상위 집합과 두 인코더 사이 교집합을 재계산했다. |
| 독립 변수 | entropy/log(K), 최빈 비율, 1·2위 빈도 차, 순위 분산, 모델 간 일치 |
| 통제 변수 | LLM 예측을 사용하지 않고 점수 구성. 150개 인간 평가 패킷에서 정답·이전 예측 분리. |
| 데이터·표본 | 902개·47회, 인간용 150개 |
| 기준선 | 원 이진 proxy와 연속 점수, 길이·회의 효과 조정 |
| 평가 지표 | SAE·DER·Spearman·AUROC·AUPRC |

**정량 결과.** 902개에서 두 인코더의 원 후보 집합이 모두 일치하고 547개가 이진 proxy 양성이다. 같은 가중치로 다시 인코딩한 최대 절대 cosine 차이는 0.00000090 미만이다. 길이 10단어 이상인 proxy 양성도 195개였다. Qwen의 entropy 회귀계수는 15.94%p [−7.75, 39.62], Astra는 12.26%p [−9.53, 34.05]다. Qwen의 언어 모호 그룹과 전체를 비교하면 회의 전체에서 고정한 순열에서는 +0.81%p, 그룹 안에서 다시 맞춘 DER에서는 -4.41%p다. 순열 재추정 자체의 차이는 -5.23%p [-8.72, -2.64]였다.

| model | n | spearman | auroc | auprc | prevalence |
| --- | --- | --- | --- | --- | --- |
| Qwen | 902 | 0.11 | 0.56 | 0.70 | 0.66 |
| Astra | 902 | 0.09 | 0.55 | 0.44 | 0.40 |
| Spatial | 902 | -0.07 | 0.44 | 0.11 | 0.12 |
| Acoustic | 902 | 0.10 | 0.64 | 0.09 | 0.05 |

**통계적 불확실성.** 회의 bootstrap. 순열 수를 맞춘 부분표집 안정성과 회의 고정 효과를 별도 점검했다.

**관찰.** 텍스트 모호성을 난이도의 정답 라벨로 사용하지 않는다.

**실패 사례.** 오류가 아닌 발화에도 후보가 여러 개 등장한다. 언어 proxy 그룹의 재매핑 DER은 전체보다 낮다.

**다른 설명.** 짧은 발화, 대화 주제 및 예시 길이. 회의 효과는 회의 내 주제 변화를 제거하지 못한다.

**한계.** 독립 인간 응답은 수집되지 않았다. 사람 판단과의 일치도는 미측정이다.

**후속 검증.** 모델 출력을 보지 않은 독립 평가자 판단과 비교한다.

원자료 · [associations.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E04_linguistic_ambiguity/results/20261203T233924KST/associations.csv) · [adjusted_associations.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E04_linguistic_ambiguity/results/20261203T233924KST/adjusted_associations.csv) · [four_speaker_vote_concentration.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E04_linguistic_ambiguity/results/20261203T233924KST/four_speaker_vote_concentration.csv) · [encoder_repeat.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E04_linguistic_ambiguity/results/20261203T233924KST/encoder_repeat.json) · [human_packet.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E04_linguistic_ambiguity/results/20261203T233924KST/human_packet.csv)

## E05 · 방향이 가까울 때 공간 오분류가 증가하는가?

**PARTIAL** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 방향이 가까울 때 공간 오분류가 증가하는가? |
| 가설 | 방향 분리가 작으면 신원 구분이 어려우며 사람이 움직이면 정확한 DOA만으로 실패할 수 있다. |
| 설계 | 등록 추정 대표각과 원형 거리로 구간·임계값을 분석했다. 동결한 발화에 직접경로 RIR을 적용해 분리각·거리·좌석 교환을 조절했다. |
| 독립 변수 | 최소 각도, 0.3·1·2 m, 2–90° 및 교환 |
| 통제 변수 | 동일 원발화, 7센서 geometry와 등록 좌석 |
| 데이터·표본 | 902개 통제 발화, 직접경로 3,528개·측정 RIR 합성 576개 및 별도 LOCATA·AMI |
| 기준선 | 원 ≤15°와 나머지, 시뮬레이션의 동일 위치/교환 |
| 평가 지표 | SAE, 2가지 DER 매핑, 각도 오차 |

**정량 결과.** Spatial SAE는 ≤15° 사후 그룹의 107개에서 33.64%, 나머지 795개에서 8.93%로 차이 24.71%p [5.54, 40.10]다. 42개 회의 84개 음원에서 교환한 시뮬레이션은 고정 좌석 ID가 100% 틀리고 교환 전 0%였다. 실제 WalkAndTalk 지정 회의에서 이름이 명시된 참여자는 8/11개 오류(2회), 나머지는 0/20개(3회)였다. 지정 태그는 순간 위치 정답이 아니다. AMI ES2008a에서 두 자세가 모두 주석된 같은 두 화자를 비교했다. 앉은 발화 14개 중 공간 오류 0개, 화이트보드 앞에 선 발화 13개 중 9개였다. 두 화자의 등록 방향 대비 중앙 각도 차이는 앉았을 때 각각 약 3°, 보드 앞에서 136°·156°였다. 자세는 독립 영상 주석이고 모집단은 한 회의다. 별도 측정 RIR 합성은 건조 음성 16명, 명목 RT60 0.16·0.36·0.61초 및 1·2m에서 고정 좌석 288개 중 0오류, 좌석 교환 288개 중 288오류였다. 교환 조건에서 방향 오차 5° 이내인데 신원을 틀린 경우가 288개였다. 실녹음 LOCATA 다중 음원 2개 녹음의 엄격 단독 활성 0.25초 창 9개에서 독립 광학 좌석에 가장 가까운 음원을 2번 잘못 지정했다. 사람 이동이 없는 스피커 재생 조건이다.

| condition | n | meetings | sae | sae_low | sae_high | der | der_fullmap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0–5 | 72 | 4 | 44.44 | 30.77 | 57.14 | 27.90 | 32.84 |
| 5–10 | 0 | 0 | — | — | — | — | — |
| 10–15 | 35 | 4 | 11.43 | 0.00 | 60.00 | 4.12 | 5.04 |
| 15–20 | 6 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 20–30 | 72 | 12 | 5.56 | 0.00 | 17.65 | 1.28 | 1.32 |
| 30–45 | 229 | 21 | 5.24 | 0.62 | 15.31 | 0.28 | 3.42 |
| 45–60 | 137 | 15 | 21.17 | 0.00 | 45.03 | 2.12 | 2.26 |
| 60–inf | 351 | 32 | 7.41 | 0.80 | 17.05 | 0.94 | 2.01 |

**통계적 불확실성.** 관찰 발화 단위값에 회의 bootstrap. 독립 회의 1개인 구간은 일반화 근거가 약하다.

**관찰.** 공간 위치와 화자 신원을 따로 추적하고 갱신할 필요가 있다.

**실패 사례.** 좌석 교환에서 추정 각도가 맞아도 고정 신원 대응은 틀린다.

**다른 설명.** 등록 방향 자체의 잡음, 실제 이동, 잔향 및 회의 환경.

**한계.** NOTSOFAR의 위치·RT60 정답이 없다. 시뮬레이션은 직접경로 조건이다.

**후속 검증.** 이동 화자의 신원과 위치를 독립 측정한다.

원자료 · [angle_bins.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/results/20261203T233924KST/angle_bins.csv) · [ami_posture_within_speaker.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/results/20261203T233924KST/ami_posture_within_speaker.csv) · [locata_tracked_summary.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/results/20261203T233924KST/locata_tracked_summary.csv) · [measured_rir_summary.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/results/20261203T233924KST/measured_rir_summary.csv) · [official_scenario_results.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/results/20261203T233924KST/official_scenario_results.csv) · [thresholds.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/results/20261203T233924KST/thresholds.csv) · [simulation_summary.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E05_spatial_ambiguity/results/20261203T233924KST/simulation_summary.csv)

## E06 · 자연적으로 짧은 음성과 같은 발화를 짧게 만든 경우가 일치하는가?

**VERIFIED** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 자연적으로 짧은 음성과 같은 발화를 짧게 만든 경우가 일치하는가? |
| 가설 | 음성 길이 감소가 ECAPA 오류를 증가시킨다. |
| 설계 | 175개 ≥4초 원발화, 세 위치, 여섯 crop 길이에서 S/V를 직접 재실행했다. 902개에 합성 잡음, 다른 등록 화자의 음성 혼합을 각각 적용했다. |
| 독립 변수 | 길이·crop 위치·합성 SNR·중첩 비율 |
| 통제 변수 | 원발화, 화자, 마이크, 등록, 모델. crop에는 L 입력이 없다. |
| 데이터·표본 | 902개, 통제 crop 175개×6길이×3위치 |
| 기준선 | 902개 원음 S/V 재실행 및 동일 표적의 전체 길이 |
| 평가 지표 | SAE, DER, 원음 대비 paired SAE |

**정량 결과.** 세 코퍼스에서 0.75초 이하 발화의 ECAPA 오류율이 나머지보다 높았다. 회의 단위 95% CI를 포함한 차이는 NOTSOFAR 19.99%p [13.24, 26.81], AMI 26.65%p [15.46, 37.57], ICSI 42.97%p [23.94, 61.12]다. 37개 회의의 동일한 긴 발화 175개에서도 0.25초로 자르면 음성 오류가 42.29% [35.68, 49.17]였다. 4초 crop의 오류는 0%였다. 같은 원 파형에서 WeSpeaker ResNet34의 짧은 발화 대 나머지 차이도 22.09%p [13.26, 30.93]였다. 동일 원 발화의 세 crop 위치 사이 평균 cosine은 0.25초 0.134 [0.123, 0.144], 4초 0.908 [0.897, 0.919]였다. 같은 등록·902개 채널 0 파형의 WeSpeaker ResNet34에서도 짧은 발화 대 나머지 SAE 차이는 +22.09%p [13.26, 30.93]였다.

| level | model | n | meetings | sae | low | high | change_pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.25 | Spatial | 175 | 37 | 20.19 | 10.55 | 30.74 | 7.62 |
| 0.25 | Acoustic | 175 | 37 | 42.29 | 35.68 | 49.17 | 42.29 |
| 0.50 | Spatial | 175 | 37 | 14.86 | 6.28 | 24.20 | 2.29 |
| 0.50 | Acoustic | 175 | 37 | 15.81 | 12.28 | 19.39 | 15.81 |
| 0.75 | Spatial | 175 | 37 | 13.90 | 5.16 | 23.36 | 1.33 |
| 0.75 | Acoustic | 175 | 37 | 4.95 | 3.11 | 7.08 | 4.95 |
| 1.00 | Spatial | 175 | 37 | 13.14 | 4.82 | 22.28 | 0.57 |
| 1.00 | Acoustic | 175 | 37 | 2.48 | 1.32 | 3.89 | 2.48 |
| 2.00 | Spatial | 175 | 37 | 12.19 | 4.13 | 21.07 | -0.38 |
| 2.00 | Acoustic | 175 | 37 | 0.38 | 0.00 | 1.13 | 0.38 |
| 4.00 | Spatial | 175 | 37 | 12.19 | 4.37 | 20.96 | -0.38 |
| 4.00 | Acoustic | 175 | 37 | 0.00 | 0.00 | 0.00 | 0.00 |

**통계적 불확실성.** 세 위치를 발화 안에서 먼저 평균하고 회의 단위 CI를 계산했다.

**관찰.** 발화 끝에서 음성 단서의 정보량을 추정하고 추가 처리 여부를 결정한다.

**실패 사례.** 0.25초 crop은 ECAPA 오류가 크다. 합성 중첩에서 단일 화자 식별 한계가 보인다.

**다른 설명.** 원래 짧은 발화는 백채널·낮은 에너지를 동반할 수 있다.

**한계.** 합성 SNR은 설정값, 자연 SNR은 참고용 추정치다. 혼합의 표적 화자는 고정했다.

**후속 검증.** 잡음·중첩과 짧은 길이를 독립 조절한다.

원자료 · [intervention_summary.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/results/20261203T233924KST/intervention_summary.csv) · [encoder_replication.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/results/20261203T233924KST/encoder_replication.csv) · [encoder_predictions.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/results/20261203T233924KST/encoder_predictions.csv) · [embedding_stability.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/results/20261203T233924KST/embedding_stability.csv) · [natural_snr_proxy.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/results/20261203T233924KST/natural_snr_proxy.csv) · [enrollment_similarity.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/results/20261203T233924KST/enrollment_similarity.csv) · [duration_bins.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E06_acoustic_ambiguity/results/20261203T233924KST/duration_bins.csv)

## E07 · 한 모달리티의 실수를 다른 하나가 실제로 맞혔는가?

**VERIFIED** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 한 모달리티의 실수를 다른 하나가 실제로 맞혔는가? |
| 가설 | 기저 오류율을 통제한 뒤에도 복구 여지가 존재한다. |
| 설계 | 4개 모델의 키별 정오로 모든 짝의 분할표, 방향별 복구, 모든 부분집합의 oracle, 13개 공동 오류 사례를 작성했다. |
| 독립 변수 | 모델 조합 및 복구 방향 |
| 통제 변수 | 동일 902개와 고정 등록 문자, 결측도 오류 처리 |
| 데이터·표본 | 902개, 47회, 4개 모델, 13개 공동 실패 |
| 기준선 | 무조건 독립 기대치, 회의별 오류수 고정 무작위화, 무작위 화자 |
| 평가 지표 | 교집합/합집합, Jaccard, 방향 복구, oracle SAE·시간 |

**정량 결과.** S/V 공동 실패는 13개였고 두 LLM 중 하나 이상이 5개를 맞혔다. Qwen만 0개, Astra만 2개, 양쪽 모두 3개였다. S/V의 오류 독립 기대치는 5.34개, 회의 내 오류 수를 고정한 기대치는 7.46개였다. 관찰된 13개에 대한 Holm 보정 p는 0.019다. 언어 예측 쌍을 회의 내 섞었을 때 L 적중 기대치는 6.68개여서, 실제 5개가 우연 수준을 넘었다는 근거는 없다. 같은 단일 채널의 WeSpeaker가 13개 중 6개를 복구했고, 세 모델이 모두 틀린 7개에서 L이 맞힌 것은 1개였다. 별도의 전체 과거 요청에서는 Astra가 13개 중 7개, WeSpeaker까지 틀린 7개 중 3개를 맞혔다. 10턴과 짝지은 정확검정 p=0.50다. 실제 불일치 102개에서 두 후보 Astra는 9개 복구·11개 신규 오류였다. 균등 S/V 대비 -0.32%p [-2.18, 1.72]. 문맥 탐색 34개를 제외한 582개에서도 9개 복구·10개 신규였다. S→V 잠재 복구는 94/107=87.85% [78.57, 93.33], V→S는 32/45=71.11% [54.29, 85.42]다. 동일 마이크에 WeSpeaker를 추가하여 세 모델 모두 틀린 발화는 A에서 7개였다. 언어 정답은 그중 1개, 공식 B에서는 3개 중 0개였다. 같은 10턴에서 원 4B 구현은 13개 공동 실패 중 5개, 별도 4B Q4는 6개를 맞혔다. 네 언어 구현의 적중 합집합은 7개, 회의 내 네 예측을 함께 섞은 기대는 8.21개였다. WeSpeaker도 실패한 7개에서는 네 구현 모두 같은 한 발화만 맞혔다. 기존 10턴에서 S/V 공동 실패 13개 중 Astra는 5개를 맞혔다. 별도의 전체 과거·전체 후보 요청에서는 7개를 맞혔고, 2개가 새 적중·0개가 새 오류였다(짝지은 정확검정 p=0.500). WeSpeaker도 실패한 7개에서는 1→3개, 공식 평가에서는 0→1개(분모 3)였다. 이 비교는 결과를 보고 선택한 13개에 한정한다.

| a | b | intersection | union | jaccard | expected | stratified_expected | holm_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen | Astra | 282 | 673 | 41.90 | 237.47 | 243.62 | 0.00 |
| Qwen | Spatial | 69 | 633 | 10.90 | 70.58 | 72.94 | 0.47 |
| Qwen | Acoustic | 34 | 606 | 5.61 | 29.68 | 30.08 | 0.47 |
| Astra | Spatial | 51 | 416 | 12.26 | 42.71 | 46.49 | 0.47 |
| Astra | Acoustic | 28 | 377 | 7.43 | 17.96 | 19.71 | 0.02 |
| Spatial | Acoustic | 13 | 139 | 9.35 | 5.34 | 7.46 | 0.02 |

**통계적 불확실성.** 회의 bootstrap 및 회의층화 10,000회 무작위화. 여섯 검정에 Holm 보정.

**관찰.** 실제 게이트의 순개선과 새 오류를 측정한다.

**실패 사례.** S/V 공동 오류 13개 중 8개는 네 모델이 모두 틀렸다.

**다른 설명.** 두 LLM의 일부 적중은 우연일 수 있으며 오류 기저율이 Jaccard에 영향을 준다.

**한계.** oracle은 실제 선택기가 얻은 수치와 구분한다.

**후속 검증.** S/V가 틀리고 L만 맞는 조건을 안정적으로 검출할 특징을 찾는다.

원자료 · [pairwise.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/pairwise.csv) · [sv_casebook.md](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/sv_casebook.md) · [sv_cases.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/sv_cases.json) · [sv_recovery.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/sv_recovery.json) · [two_llm_guessing_null.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/two_llm_guessing_null.json) · [joint_language_alignment_null.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/joint_language_alignment_null.csv) · [oracle_transcript_assignment.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/oracle_transcript_assignment.csv) · [recovery.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/recovery.csv) · [oracle.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/oracle.csv) · [chance_baselines.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/chance_baselines.csv) · [joint_language_implementation_nulls.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/joint_language_implementation_nulls.csv) · [joint_language_implementation_pairs.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E07_error_complementarity/results/20261203T233924KST/joint_language_implementation_pairs.csv)

## E08 · 동일 추출 규칙의 관찰이 다른 데이터셋으로 전이되는가?

**PARTIAL** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 동일 추출 규칙의 관찰이 다른 데이터셋으로 전이되는가? |
| 가설 | 짧은 음성 오류 증가는 자연 회의 간에도 유지될 수 있다. |
| 설계 | AMI 수동 전사와 ICSI MRT를 같은 무교차·선행 3예시 규칙으로 변환했다. 완전 배열은 가능한 표적 전수, 단일 채널은 회의당 최대 32개 seed 해시 표집했다. |
| 독립 변수 | 코퍼스, 짧은 발화, 후보 각도, 이용 가능한 모달리티 |
| 통제 변수 | 같은 ECAPA, Qwen 체크포인트와 등록 규칙 |
| 데이터·표본 | AMI 445개/15회, ICSI 343개/12회, 완전 배열 AMI 55개/2회 |
| 기준선 | NOTSOFAR A·B·C는 별도 집계, AMI 완전 배열과 L/V 표본을 분리 |
| 평가 지표 | SAE, DER, cpWER, 집합 겹침, coverage |

**정량 결과.** AMI 445개/15회의 ECAPA SAE는 31.24%, ICSI 343개/12회는 32.36%였다. AMI 공간은 55개/2회의 27.27%. 두 데이터셋의 자연 짧은 음성 차이는 각각 26.65%p, 42.97%p였다. AMI에서 화자를 공유하는 회의를 묶은 5개 그룹의 bootstrap CI는 [19.28, 31.99]%p다. ICSI 12회는 화자 공유로 모두 연결되어 그 방법의 독립 그룹 CI가 정의되지 않았다. WOLF 수동 주석의 단독 발화 10개에서 ECAPA는 6개, 기하를 쓰지 않는 등록 위상 특성은 2개를 틀렸다. 수동 주석 1분보다 앞선 헤드셋 추정 등록이며 L 전사는 없다. 별도 Earnings-21 실물 UMA-16 재생에서 전사·재생 정렬을 확인한 원 발언은 19개(10명)다. 과거 완결 발언 하나로 등록한 기존 화자의 오류 수는 ECAPA 0/9, Qwen4Q 6/9, phase channel index spread 0/9다. 기하 기반 절대 DOA와 독립적인 녹음 CI는 없다. 실제 배열 순서가 확인된 AMI 두 회의의 공통 55개 표적 전부에서 4b-control 언어 모델은 S/V 공동 실패 11개 중 1개를 맞혔다. 고정 ID를 사용했고, 회의별 지표와 교집합을 array_panel_overlap.csv에 기록했다. 두 회의만으로 코퍼스 전체를 일반화하기 어렵다. 실제 배열 순서가 확인된 AMI 두 회의의 공통 55개 표적 전부에서 30b 언어 모델은 S/V 공동 실패 11개 중 1개를 맞혔다. 고정 ID를 사용했고, 회의별 지표와 교집합을 array_panel_overlap.csv에 기록했다. 두 회의만으로 코퍼스 전체를 일반화하기 어렵다. 언어 판정이 일부만 있는 회의에서는 고정 ID의 시간 가중 오류를 보고했다. 부분 표본에서 새로 최적화한 DER·전사 재배정 cpWER은 진단용 열에 따로 보존했다. AMI 배열 55개 중 두 Qwen 체크포인트의 예측 ID는 40개에서 같았다. S/V 공동 실패 11개 중 4B만 0개, 30B만 0개, 둘 다 1개를 맞혔다.

| dataset | model | n | meetings | invalid | sae | low | high | der | cpwer |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AMI | Qwen | 72 | 15 | 0 | 62.50 | 36.83 | 71.80 | — | — |
| AMI | Spatial | 55 | 2 | 0 | 27.27 | 25.00 | 66.67 | 13.61 | 24.67 |
| AMI | Acoustic | 445 | 15 | 0 | 31.24 | 24.33 | 38.51 | 14.01 | 24.88 |
| ICSI | Qwen | 15 | 12 | 0 | 86.67 | 68.75 | 100.00 | — | — |
| ICSI | Acoustic | 343 | 12 | 1 | 32.36 | 21.95 | 42.57 | 21.53 | 30.96 |
| NOTSOFAR-C | Qwen | 4 | 1 | 0 | 25.00 | — | — | — | — |
| NOTSOFAR-C | Spatial | 1272 | 62 | 0 | 12.42 | 6.77 | 18.57 | 6.14 | 10.95 |
| NOTSOFAR-C | Acoustic | 1272 | 62 | 0 | 13.05 | 9.23 | 17.00 | 6.88 | 10.10 |

**통계적 불확실성.** 코퍼스별 회의 bootstrap. 두 배열 회의에서 공간 일반화 CI는 제한적이다.

**관찰.** 음성 취약성의 전이와 전체 L/S/V 시스템의 전이를 구분한다.

**실패 사례.** ICSI 1개 표적이 로컬 음파 끝을 넘었고 오류에 포함했다.

**다른 설명.** 발화 경계 정책, 원거리 채널 및 대화 주제가 다르다.

**한계.** ICSI의 검증된 마이크 geometry와 WOLF의 호환 화자 전사/등록을 확보하지 못했다.

**후속 검증.** 완전 배열·전사·등록이 있는 추가 코퍼스에서 반복한다.

원자료 · [metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/metrics.csv) · [short_vs_long.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/short_vs_long.csv) · [coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/coverage.csv) · [overlap.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/overlap.csv) · [scored_cross.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/scored_cross.csv) · [ami_role_and_movement_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/ami_role_and_movement_metrics.csv) · [short_speaker_cluster_sensitivity.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/short_speaker_cluster_sensitivity.csv) · [clock.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/wolf_manual/clock.json) · [metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/wolf_manual/metrics.csv) · [array_panel_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/array_panel_coverage.csv) · [array_panel_single.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/array_panel_single.csv) · [array_panel_overlap.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/array_panel_overlap.csv) · [array_panel_oracle.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/array_panel_oracle.csv) · [array_language_size_contrast.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E08_cross_dataset/results/20261203T233924KST/array_language_size_contrast.csv)

## E09 · 실제 화자 수와 회의 길이가 오류에 어떤 관련이 있는가?

**PARTIAL** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 실제 화자 수와 회의 길이가 오류에 어떤 관련이 있는가? |
| 가설 | 후보 수가 늘면 언어 및 공간 식별이 더 어려워질 수 있다. |
| 설계 | 실제 roster, 녹음 분 단위, 회의 내 상대 위치와 마지막 발언 시차로 계층을 나눴다. 코퍼스별 coverage와 기회수준을 별도 계산했다. |
| 독립 변수 | 실제 화자 수, 회의 길이, 대화 진행률 |
| 통제 변수 | 원 후보군과 등록을 그대로 유지 |
| 데이터·표본 | A 902개, 외부 788개. 코퍼스별 실제 roster와 평가 가능 모달리티 구분 |
| 기준선 | 동일 코퍼스 내 구간과 K별 균등 무작위 수준 |
| 평가 지표 | SAE, DER, cpWER, chance 및 Jaccard |

**정량 결과.** A에서 3–4명은 660개/33회, 5–6명은 230개/13회, 7–8명은 12개/1회다. Qwen SAE는 앞 두 그룹에서 62.58%와 75.65%였다. ICSI 9–10명은 2회의 49개가 있다. Earnings-21 실물 녹음에서 10명이 전부 1초 창 3개씩 등록된 뒤의 24창에는 실제로 2명만 발언했다. 각 창은 RTTM에 따른 단일 화자이며, 등록과 같은 원 발언/별도 원 발언을 분리했다. 실제 12인인 WOLF 그룹의 녹음 4개에서 첫 10분에 12명 모두 3개 참고를 갖춘 녹음은 1개였다. 사전 표집된 32개에는 독립 헤드셋 추정 라벨만 있다. 이 한 그룹의 32개에서 ECAPA 오류는 24개(75.00%), 배열 위상 특성 오류는 17개(53.12%)였다. 등록 12명 균등 추측의 기대 오류율은 91.67%이고 독립 그룹 CI는 없다. 별도 실물 사전 녹음으로 10명을 모두 등록하고, 등록과 같은 원 발언 또는 같은 원 음원이 겹치는 본 녹음 발언을 제외했다. ECAPA 0/9, Qwen 30b 9/9, Qwen 4b-control 9/9, phase 0/9 오류였다. 평가 발언을 한 사람은 3명, 원본 통화와 출력 위치 배치는 각각 하나다. 등록은 각 화자의 실제 1초 조각으로 고정했다. 같은 엄격한 독립 원 발언에서 선택한 1초 창 72개에서 ECAPA는 37오류, 2채널 위상 특성은 0오류였다. 창은 9개 원 발언에서 왔으며 독립 녹음은 하나다. 이 실물 녹음의 엄격한 9개 독립 원 발언에서 대상 ASR WER은 8.75%(210/2400단어)였다. 사전 10명 등록의 1초당 전사는 합쳐서 30단어였다. 각 등록 1초의 정확한 원 전사는 없다. 1초 등록과 대화 이력을 같은 ASR로 유지하고 대상의 전체 발언만 원 전사로 바꾸면, Qwen 4b-control의 엄격한 9개 오류는 9→9개였다. 단일 녹음·같은 3명의 반복 발언이다.

| stratum | n | meetings | expected_random_error_pct | median_target_gap | median_candidate_count |
| --- | --- | --- | --- | --- | --- |
| 2 speakers | 0 | 0 | — | — | — |
| 3–4 speakers | 660 | 33 | 74.05 | 58.33 | 2.00 |
| 5–6 speakers | 230 | 13 | 80.38 | 32.00 | 2.00 |
| 7–8 speakers | 12 | 1 | 85.71 | 80.67 | 2.00 |
| 9–10 speakers | 0 | 0 | — | — | — |
| 11+ speakers | 0 | 0 | — | — | — |

**통계적 불확실성.** 희소 구간은 회의 수를 함께 표시. 다른 코퍼스 간 단순 비교에 인과성을 부여할 수 없다.

**관찰.** 다수 화자가 장시간 참여하는 독립 평가 회의가 필요하다.

**실패 사례.** A의 7–8명 구간은 1회의 12개 발화이며 9명 이상은 없다.

**다른 설명.** 회의 주제·발언 빈도와 녹음 조건이 화자 수에 동반된다.

**한계.** UMA의 9명은 한 개 원 회의의 재생이며 자연 9명 회의의 반복 표본으로 취급할 수 없다.

**후속 검증.** 회의 길이와 후보 수를 독립적으로 변화시킨다.

원자료 · [notsofar_strata.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/notsofar_strata.csv) · [coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/wolf_twelve/coverage.csv) · [metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/wolf_twelve/metrics.csv) · [roster_profile_diagnostics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/roster_profile_diagnostics.csv) · [external_duration_and_roster.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/external_duration_and_roster.csv) · [external_enrollment_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/external_enrollment_coverage.csv) · [cross_dataset_strata.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/cross_dataset_strata.csv) · [pair_overlap.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/pair_overlap.csv) · [target_wer_summary.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/ten_speaker_probe/target_wer_summary.csv) · [oracle_target_contrasts.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E09_speaker_scalability/results/20261203T233924KST/ten_speaker_probe/oracle_target_contrasts.csv)

## E10 · 정답을 확인하기 전에 모달리티별 실패를 판별할 수 있는가?

**VERIFIED** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 정답을 확인하기 전에 모달리티별 실패를 판별할 수 있는가? |
| 가설 | S/V의 모델 점수와 안정성에는 실패 신호가 있다. |
| 설계 | 훈련 회의에서 표준화·ridge logistic을 학습하고 별도 개발 회의에서 보정 및 임계값을 고정했다. 공간 peak·안정성, 음성 cosine margin, 언어 예시 민감도 등을 사용했다. |
| 독립 변수 | 사용 가능한 신뢰도 특징, 위험 임계값 |
| 통제 변수 | 훈련·개발·공식 평가 회의 분리. 정답 방향 간격·oracle 중첩·정답 유사도 배제. |
| 데이터·표본 | 훈련 139개/9회, 개발 147개/4회, 평가 616개/34회 |
| 기준선 | 실패 prevalence, 무작위 AUROC 0.5 및 모든 coverage |
| 평가 지표 | AUROC, AUPRC, prevalence, Brier, ECE, risk–coverage, recall/FPR |

**정량 결과.** 세 특징만 사용한 ECAPA 위험 모델의 코퍼스 전이 AUROC는 AMI 0.758 [0.701, 0.815], ICSI 0.813 [0.749, 0.871]였다. ICSI 원 파형 범위 오류 1개는 위험 점수가 정의되지 않는다. 공식 평가에서 입력 텍스트 기반 오류 AUROC는 Qwen 0.430, Astra 0.471, Spatial 0.764, Acoustic 0.938이었다. 오류 양성률 및 AUPRC는 아래 표에 있다. 개발 FPR을 고정한 임계값의 실제 평가 FPR도 저장했다. 로컬 Qwen의 첫 출력 위치에서 얻은 후보 간 실제 확률 margin은 공식 평가 34개에서 오류 AUROC 0.577 [0.317, 0.809]였다. 완전한 후보 확률이 있는 표본에 한정한다. Astra 서비스는 같은 확률을 제공하지 않았다.

| model | n | auroc | auroc_low | auroc_high | auprc | prevalence | brier | ece | fpr | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen | 616 | 0.43 | 0.36 | 0.50 | 0.61 | 0.65 | 0.27 | 0.19 | 0.59 | 0.51 |
| Astra | 616 | 0.47 | 0.40 | 0.53 | 0.35 | 0.37 | 0.28 | 0.18 | 0.06 | 0.02 |
| Spatial | 616 | 0.76 | 0.63 | 0.89 | 0.29 | 0.14 | 0.15 | 0.14 | 0.14 | 0.46 |
| Acoustic | 616 | 0.94 | 0.92 | 0.97 | 0.40 | 0.05 | 0.04 | 0.04 | 0.03 | 0.35 |

**통계적 불확실성.** 판별 AUROC/AP는 회의 1,200회 재표집. Brier·ECE·risk–coverage 및 고정 개발 FPR의 평가 recall 별도.

**관찰.** S/V 신뢰도는 게이트 입력 후보이며 언어 게이트는 별도의 독립 신호가 필요하다.

**실패 사례.** 언어 모델 점수는 평가 회의에서 일관된 양의 판별력을 제공하지 못했다.

**다른 설명.** 작은 훈련·개발 표본과 대화 주제 이동, 언어 logprob 미제공.

**한계.** Astra 서비스 confidence와 cosine·텍스트 엔트로피는 서로 다른 종류의 점수다.

**후속 검증.** 보지 않은 코퍼스에서 calibration과 오류 recall을 재검증한다.

원자료 · [metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/metrics.csv) · [transport_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/transport_metrics.csv) · [half_embedding_reliability.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/half_embedding_reliability.csv) · [language_token_reliability.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/language_token_reliability.csv) · [language_consistency_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/language_consistency_metrics.csv) · [risk_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/risk_coverage.csv) · [calibration.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/calibration.csv) · [split_audit.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/split_audit.json) · [fitted_models.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E10_reliability_estimation/results/20261203T233924KST/fitted_models.json)

## E11 · 신뢰도 기반 실제 선택과 결합이 정확도를 개선하는가?

**VERIFIED** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 신뢰도 기반 실제 선택과 결합이 정확도를 개선하는가? |
| 가설 | S/V 결합은 음성 단독보다 나을 수 있으나 적응 가중이 균등 결합보다 나은지는 별도 검증이 필요하다. |
| 설계 | 개발에서 온도·가중치·fallback·길이 임계값을 고정한 뒤 공식 평가 616개에 적용했다. 정답을 보지 않고 호출했다. |
| 독립 변수 | 고정/입력별 결합, 1초 길이, 언어 항 및 fallback |
| 통제 변수 | 공통 후보, 동일 34개 평가 회의 |
| 데이터·표본 | 개발 147개/4회, 평가 616개/34회 |
| 기준선 | 단독·균등 S/V·오라클, S/V 대비 언어 추가의 순수 차이 |
| 평가 지표 | SAE, DER, 회복/도입/순개선, 호출수 |

**정량 결과.** 공식 평가 616개에서 ECAPA 실패 예측 AUROC는 0.938 [0.916, 0.966], Spatial은 0.764 [0.628, 0.894]였다. 신뢰도 가중 S/V는 ECAPA의 오류 31개 중 13개를 복구하고 1개를 새로 틀려 19개가 됐다. 순개선은 1.95%p [0.71, 3.62]다. 균등 S/V는 18개를 틀렸다. 음성 인코더 두 개의 23오류에 Spatial을 더하면 15개였다(10개 복구·2개 신규, +1.30%p [0.28, 2.72], 7개 비교 Holm p=0.383). 실제 DiariZen 34회의 3,324구간에서 같은 음성 margin 게이트는 공간을 807회 요청해 음성 단독 대비 DER을 0.82%p [0.44, 1.21] 줄였다. 균등 S/V 대비 +0.21%p [-0.31, 0.88]였다. 평가 지표에 따라 언어 모호성 효과의 부호가 바뀌었다. Qwen의 모호 그룹 대 전체 DER 차이는 회의 전체의 화자 순열을 고정하면 +0.81%p [−2.76, 4.09], 그룹 안에서 순열을 다시 맞추면 −4.41%p [−8.39, −1.21]였다. 같은 발화에서 모호 그룹 대 나머지의 고정 ID SAE 차이는 +8.44%p [1.16, 14.69]였다. 별도의 공식 평가 34발화에서 Astra는 직전 10턴을 주면 15개, 전체 과거를 주면 6개를 틀렸다. 순개선 26.47%p [8.82, 44.12], 다섯 비교 Holm p=0.059다. A에서 제외됐던 28개 회의 329개에서 검증 고정 균등 결합은 39개를 복구하고 6개를 새로 틀렸다. 순개선 10.03%p [3.56, 15.40]이다. C-new에서 회의실 9개를 단위로 재표집한 균등 S/V의 순개선은 10.03%p [2.76, 15.79]다. B와 C-new는 모두 정책을 학습·설정한 13개 회의와 방 및 화자 별칭이 겹치지 않았다. 두 평가 집합끼리는 방과 명단을 공유하므로 별개의 화자 집단에 대한 두 번의 검증으로 셀 수 없다. Qwen의 실제 후보 확률을 균등 결합한 34개에서 S/V 대비 0개 복구, 3개 신규 오류였다. 같은 단일 마이크의 서로 다른 인코더 둘을 결합한 오류 23개에서 공간 모델을 추가하자 10개 복구·2개 신규 오류였다. 순개선 +1.30%p [0.28, 2.72], 회의 단위 정확 부호순열 p=0.062, 일곱 비교 Holm p=0.383다. 비용 일치 비교는 아니다. 개발에서 고정한 1초 길이 정책을 공식 평가 34회로 옮기면 ECAPA 대비 DER 순감소는 WebRTC -0.05%p [-1.18, 0.91], ASR -0.04%p [-0.36, 0.25]였다. WebRTC 2,554개 구간에서는 20 ms 프레임을 순서대로 처리해 라우팅을 재현했다. 실제 원시 S/V 화자 ID가 다를 때 두 후보로 좁힌 전체 과거 Astra를 102/616회 호출했다. 균등 S/V 18오류에서 20오류, 9복구·11신규, 순개선 -0.32%p [-2.18, 1.72]였다. 후보에 참 화자가 포함된 비율은 97.06%다. 기존 10턴에서 S/V 공동 실패 13개 중 Astra는 5개를 맞혔다. 별도의 전체 과거·전체 후보 요청에서는 7개를 맞혔고, 2개가 새 적중·0개가 새 오류였다(짝지은 정확검정 p=0.500). WeSpeaker도 실패한 7개에서는 1→3개, 공식 평가에서는 0→1개(분모 3)였다. 이 비교는 결과를 보고 선택한 13개에 한정한다. DiariZen 구간을 고정한 공식 34회 3324구간의 ECAPA margin이 작을 때만 공간 점수를 더한 정책은 ECAPA 대비 DER +0.82%p [0.44, 1.21] 순감소였다. 고정 화자 ID에서 복구된 활동은 70.79초, 새 오류는 24.99초, 논리적 공간 호출은 807회다. 실제 음성 점수는 구간 끝에서만 얻었고 이 표의 비용은 실측 지연이 아니다. DiariZen 구간을 고정한 공식 34회 3324구간의 균등 S/V은 ECAPA 대비 DER +0.62%p [-0.29, 1.40] 순감소였다. 고정 화자 ID에서 복구된 활동은 102.60초, 새 오류는 68.26초, 논리적 공간 호출은 3324회다. 실제 음성 점수는 구간 끝에서만 얻었고 이 표의 비용은 실측 지연이 아니다.

| policy | errors | sae | recovered | new_errors | net_pp | net_low | net_high | language_calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen | 400 | 64.94 | 7.00 | 376.00 | -59.90 | -66.72 | -53.19 | 616.00 |
| Astra | 229 | 37.18 | 12.00 | 210.00 | -32.14 | -39.56 | -25.13 | 616.00 |
| Spatial | 84 | 13.64 | 23.00 | 76.00 | -8.60 | -17.88 | -0.56 | 0.00 |
| Acoustic | 31 | 5.03 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| SV uniform | 18 | 2.92 | 22.00 | 9.00 | 2.11 | 0.00 | 4.58 | 0.00 |
| SV fixed | 28 | 4.55 | 4.00 | 1.00 | 0.49 | 0.00 | 1.06 | 0.00 |
| SV + Qwen uniform | 24 | 3.90 | 21.00 | 14.00 | 1.14 | -1.78 | 3.99 | 616.00 |
| SV + Astra uniform | 17 | 2.76 | 19.00 | 5.00 | 2.27 | 0.76 | 3.99 | 616.00 |
| SV + Astra tuned | 28 | 4.55 | 4.00 | 1.00 | 0.49 | 0.00 | 1.06 | 616.00 |
| Duration selector | 20 | 3.25 | 22.00 | 11.00 | 1.79 | -0.63 | 4.48 | 0.00 |
| Reliability selector | 28 | 4.55 | 11.00 | 8.00 | 0.49 | -1.70 | 2.65 | 0.00 |
| SV adaptive weight | 19 | 3.08 | 13.00 | 1.00 | 1.95 | 0.71 | 3.62 | 0.00 |
| V fallback S | 29 | 4.71 | 2.00 | 0.00 | 0.32 | 0.00 | 0.81 | 0.00 |
| SV selective Astra | 28 | 4.55 | 4.00 | 1.00 | 0.49 | 0.00 | 1.06 | 0.00 |
| SV oracle | 8 | 1.30 | — | — | — | — | — | — |
| SVA oracle | 5 | 0.81 | — | — | — | — | — | — |
| All oracle | 5 | 0.81 | — | — | — | — | — | — |

**통계적 불확실성.** 동일 bootstrap 표본에서 복구·새 오류·순개선 95% CI. 여러 정책을 비교한 탐색적 결과.

**관찰.** 적응성은 강한 고정 결합과 동일 비용에서 다시 비교한다.

**실패 사례.** 언어 균등 결합은 맞춘 발화도 잃는다. 개발에서 최적 언어 가중치가 0이었다.

**다른 설명.** 균등 S/V도 강하다. 검증 회의 4개의 최적값이 평가에 일반화되지 않을 수 있다.

**한계.** 모두 발화 종료 시점의 오프라인 의사결정. selective의 0회도 결과로 남겼다.

**후속 검증.** 균등 결합 기준을 넘어서는 순개선을 측정한다.

원자료 · [policy_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/results/20261203T233924KST/policy_metrics.csv) · [external_policy_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/results/20261203T233924KST/external_policy_metrics.csv) · [native_fusion_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/results/20261203T233924KST/native_fusion_metrics.csv) · [incremental_language.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/results/20261203T233924KST/incremental_language.csv) · [policy_predictions.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/results/20261203T233924KST/policy_predictions.csv) · [policy_config.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E11_adaptive_fusion/results/20261203T233924KST/policy_config.json)

## E12 · 정답 구간을 제거하면 검출과 귀속 오류의 비중이 어떻게 바뀌는가?

**PARTIAL** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 정답 구간을 제거하면 검출과 귀속 오류의 비중이 어떻게 바뀌는가? |
| 가설 | 전체 녹음에서는 Miss·FA·겹침을 고려해야 한다. |
| 설계 | 마지막 등록 이후 녹음 끝까지 같은 UEM에서 WebRTC VAD, 실제 Whisper 단어·구간, DiariZen의 단일 스트림·원 다중트랙과 oracle activity를 비교한다. |
| 독립 변수 | 분할기, 단일/다중 트랙, oracle/ASR 전사 |
| 통제 변수 | 같은 마이크, 화자별 등록, 공통 분할의 S/V. 언어는 사전 선택한 완결 스트림만 채점한다. |
| 데이터·표본 | 원 녹음 47회, 3회의 언어 패널. 현재 완료한 전체 스트림만 채점 |
| 기준선 | 원 정답 비중첩 평가 A는 독립 표로 유지 |
| 평가 지표 | Miss, FA, confusion, DER, 검출 coverage·recall, cpWER |

**정량 결과.** WebRTC 공통 분할 47회의 공간·음성 DER은 각각 47.80%, 46.30%였다. 표는 확보된 회의 수와 시간 분모를 방법마다 함께 표시한다. 같은 회의에서 실제 ASR 전사를 배정해 cpWER도 계산했다. ASR timestamp 기반 ECAPA의 DER은 31.08% [28.39, 33.83], Miss 24.22%, 실제 ASR cpWER 28.18%였다(47회). 개발에서 고정한 1초 길이 정책을 공식 평가 34회로 옮기면 ECAPA 대비 DER 순감소는 WebRTC -0.05%p [-1.18, 0.91], ASR -0.04%p [-0.36, 0.25]였다. WebRTC 2,554개 구간에서는 20 ms 프레임을 순서대로 처리해 라우팅을 재현했다. Qwen 4B Q4의 완결된 MTG_32331 녹음에서 asr/asr_text 18구간은 DER 72.70%와 cpWER 116.07%였다. DiariZen 구간을 고정한 공식 34회 3324구간의 ECAPA margin이 작을 때만 공간 점수를 더한 정책은 ECAPA 대비 DER +0.82%p [0.44, 1.21] 순감소였다. 고정 화자 ID에서 복구된 활동은 70.79초, 새 오류는 24.99초, 논리적 공간 호출은 807회다. 실제 음성 점수는 구간 끝에서만 얻었고 이 표의 비용은 실측 지연이 아니다. DiariZen 구간을 고정한 공식 34회 3324구간의 균등 S/V은 ECAPA 대비 DER +0.62%p [-0.29, 1.40] 순감소였다. 고정 화자 ID에서 복구된 활동은 102.60초, 새 오류는 68.26초, 논리적 공간 호출은 3324회다. 실제 음성 점수는 구간 끝에서만 얻었고 이 표의 비용은 실측 지연이 아니다. 같은 34회·UEM에서 다중 동시 화자 출력을 보존한 원 DiariZen DER은 13.99% [12.57, 15.52], 검출 활동 구간당 등록 화자 한 명을 선택한 margin 정책은 24.50% [22.17, 26.83]였다. Miss는 각각 8.46%·21.91%였다. 출력이 표현할 수 있는 중첩 화자 수가 다르다.

| method | model | n_meetings | reference_seconds | der_seconds_pct | miss_pct | false_alarm_pct | confusion_pct | asr_cpwer | cpwer_meetings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asr | Acoustic | 47 | 7607.57 | 31.08 | 24.22 | 3.68 | 3.18 | 28.18 | 47 |
| asr | Spatial | 47 | 7607.57 | 35.79 | 24.22 | 3.68 | 7.89 | 37.25 | 47 |
| diarizen | Acoustic | 47 | 7607.57 | 25.18 | 21.08 | 0.89 | 3.20 | 32.56 | 47 |
| diarizen | Spatial | 47 | 7607.57 | 28.10 | 21.08 | 0.89 | 6.12 | 39.79 | 47 |
| diarizen_native | Diarizen | 47 | 7607.57 | 13.98 | 8.07 | 2.25 | 3.66 | — | 0 |
| oracle_activity | Acoustic | 47 | 7607.57 | 21.19 | 17.42 | 0.00 | 3.77 | 32.32 | 47 |
| oracle_activity | Spatial | 47 | 7607.57 | 23.83 | 17.42 | 0.00 | 6.41 | 39.08 | 47 |
| webrtc | Acoustic | 47 | 7607.57 | 46.30 | 39.40 | 0.20 | 6.71 | 54.12 | 47 |
| webrtc | Spatial | 47 | 7607.57 | 47.80 | 39.40 | 0.20 | 8.20 | 58.00 | 47 |

**통계적 불확실성.** 구간 스윕과 회의 화자매핑 후 시간 가중 CI. 일부 분할의 미완료 회의는 표에 표시한다.

**관찰.** 현실적인 오류 회복은 검출 Miss와 화자 confusion을 구분해 최적화한다.

**실패 사례.** 단일 출력은 중첩의 두 번째 화자를 검출할 수 없다.

**다른 설명.** VAD 지연, ASR 단어 경계, diarizer 분할 granularity가 귀속 입력을 바꾼다.

**한계.** 원어 전사 재배정 cpWER와 실제 ASR cpWER의 분모·단어 공급자를 명시했다.

**후속 검증.** 공통 분할·전체 UEM에서 검출과 귀속을 함께 채점한다.

원자료 · [summary.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/summary.csv) · [md_eval_check.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/md_eval_check.csv) · [detection_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/detection_coverage.csv) · [speaker_recall.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/speaker_recall.csv) · [language_stream_coverage.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/language_stream_coverage.csv) · [language_complete_streams.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/language_complete_streams.csv) · [risk_transfer_contrasts.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/risk_transfer_contrasts.csv) · [native_vs_single_output.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/native_vs_single_output.csv) · [md_eval_check.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E12_realistic_segmentation/results/20261203T233924KST/md_eval_check.csv)

## E13 · 채널 수와 기하를 바꾸면 기존 오류를 복구하는가?

**VERIFIED** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 채널 수와 기하를 바꾸면 기존 오류를 복구하는가? |
| 가설 | 추가 채널은 일부 오류를 복구하지만 새 오류도 생길 수 있다. |
| 설계 | NOTSOFAR subset별 독립 등록과 실제 UMA-16 8회 녹음을 사용했다. A1 등록, 나머지 7회에 같은 원 회의의 표적을 재생했다. 중심/분산/최대간격/무작위 및 신호·화자 지향 선택, DAS·MVDR 후 ECAPA를 비교했다. |
| 독립 변수 | 실제 채널 수·위치, 선택 규칙, 공간 전처리 |
| 통제 변수 | 같은 원발화·등록, 고정 4채널 기준 오류 집합, 스윕 동기 |
| 데이터·표본 | A902 및 1개 ICSI 콘텐츠, 16채널, 8재생. 527개×7회 결정 중 test 402개×7회 |
| 기준선 | 7채널 SRP 원 예측 및 UMA 1채널 ECAPA·고정 좌석 SRP |
| 평가 지표 | SAE, 시간 오류, 회복·도입·순효과, 실제 접근한 채널 수 |

**정량 결과.** 자연 평가 616개에서 분산 4채널에서 7채널로 바꾸면 141개를 복구하고 36개를 새로 틀려 순개선 17.05%p [7.17, 28.14]였다. 0.25초 게이트가 같은 결정을 내린 상태에서 기존 4채널의 과거를 유지하고, 추가 3채널의 과거만 더하면 17개를 복구하고 2개 오류를 만들어 2.44%p [0.28, 5.06] 개선했다. 버퍼가 있어도 106개를 틀려 고정 6채널의 78개보다 많았다. 실물 UMA A2의 고정 좌석 402개 구간은 분산 2·16채널 모두 오류 0개였다. 7개 재녹음의 2,814개 테스트 구간-회차에서 단일 채널 ECAPA 564오류, DAS 후 587, MVDR 후 534였다. 10명의 원 음성을 각자 고정 출력 장치 하나로 재생한 Earnings 녹음에서, 분산 인덱스 2채널과 16채널의 위상 프로파일은 각각 0/144, 0/144 오류였다. 사람 목소리와 장치·방의 음향 응답이 함께 바뀌므로 이 결과는 고정 출력 조건에 해당한다. 이 두 번째 실물 16채널 녹음에서는 마이크 좌표가 독립 검증되지 않아 채널 번호와 쌍별 위상 프로파일로 재분석했다. 소스는 역할이 정해진 단일 실적발표 통화다. 채널 수별 복구·신규 오류는 E08 earnings16/channel_recovery.csv에 기록했다. 독립 좌석 sweep의 각도는 SRP 추정치이며 광학 위치 측정은 없다. 8회×16입력의 채널별 확인 구간에서 전부 0인 입력은 0개였다. ECAPA의 기준 채널 1은 좌표 원점에서 6.64cm인 고정 입력이다.

| k | strategy | unique_windows | replays | errors | sae | fixed_id_time |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | central_ch1 | 402 | 7 | 564 | 20.04 | 18.36 |
| 2 | distributed | 402 | 7 | 0 | 0.00 | 0.00 |
| 4 | distributed | 402 | 7 | 0 | 0.00 | 0.00 |
| 6 | distributed | 402 | 7 | 0 | 0.00 | 0.00 |
| 8 | distributed | 402 | 7 | 0 | 0.00 | 0.00 |
| 12 | distributed | 402 | 7 | 0 | 0.00 | 0.00 |
| 16 | DAS | 402 | 7 | 587 | 20.86 | 19.34 |
| 16 | MVDR | 402 | 7 | 534 | 18.98 | 17.88 |
| 16 | distributed | 402 | 7 | 0 | 0.00 | 0.00 |

**통계적 불확실성.** 자연 회의는 회의 CI. UMA는 동일 원 구간을 묶은 CI, 독립 원 회의는 1개.

**관찰.** 좌석 미등록·이동이 있는 환경과 약한 기준을 분리해서 검증한다.

**실패 사례.** 기본 분산 4채널이 UMA에서 0오류라 공간 복구를 실증할 여지가 없다.

**다른 설명.** 알려진 좌석·확성기 대응, 회전·이동 부재는 UMA 과제를 크게 단순화한다.

**한계.** 소프트웨어 입력을 선택했으며 새 녹음·하드웨어 조작은 하지 않았다.

**후속 검증.** 고정 좌석 정보를 제거한 자연 이동 실험을 설계한다.

원자료 · [notsofar_summary.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/notsofar_summary.csv) · [physical_channel_quality.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/physical_channel_quality.csv) · [physical_channel_quality_protocol.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/physical_channel_quality_protocol.json) · [observed_spatial_information.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/observed_spatial_information.csv) · [physical_enhancement_recovery.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/physical_enhancement_recovery.csv) · [natural_mask_oracle_and_snr.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/natural_mask_oracle_and_snr.csv) · [repeatability.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/repeatability.csv) · [summary.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/summary.csv) · [capture_config.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E13_channel_selection/results/20261203T233924KST/capture_config.json)

## E14 · 제한된 처리 예산에서 실용적인 개선이 있는가?

**VERIFIED** · [재현 명령](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/README.md)

| 항목 | 내용 |
| --- | --- |
| 연구 질문 | 제한된 처리 예산에서 실용적인 개선이 있는가? |
| 가설 | 낮은 신뢰도의 표적에 추가 채널을 처리하면 비용과 오류를 절충할 수 있다. |
| 설계 | 고정 및 추가 처리 정책을 개발에서 선택했다. 실제 원시 채널 subset에서 warm-up 후 3회 벽시간·CPU시간 중앙값을 측정했다. |
| 독립 변수 | 처리 채널·마스크, 추가 처리 임계값, LLM 호출 |
| 통제 변수 | 동일 표적, 고정 CPU 구현·동일 녹음, 실측 I/O와 계산 분리 |
| 데이터·표본 | 자연 평가 616개/개발 147개. UMA A2 test 402개/개발 125개 |
| 기준선 | 항상 전체 채널, 여러 고정 K·무작위 K, 실측 Pareto |
| 평가 지표 | SAE, DER, 처리 채널/호출수, CPU·wall·I/O, RTF, RSS |

**정량 결과.** 자연 분산 4/6/7채널은 각각 CPU 2.71/5.16/6.79 ms와 SAE 30.68/12.66/13.64%. 평균 5.73채널의 추가 처리 정책은 6.40 ms와 16.88%로 고정 분산 6채널보다 느리고 오류도 많았다. 같은 CPU 예산의 무작위 fallback 300회 대비 이 정책의 SAE 감소는 4.52%p [−0.82, 10.28]였다. UMA A2 분산 2·16채널은 0.48·21.37 ms였다. 0.25초 파일럿 후 개발 회의에서 고정한 동일 gate에서, 추가 채널의 과거 구간을 저장하지 않은 재생 정책은 118오류, 저장해 재처리하면 106오류였다. 추가 채널 활성화는 소프트웨어로 모사했다. 별도 통제에서 기존 4개 채널이 관측한 전체 구간과 동일한 394번의 요청을 유지하고, 새 채널과 관련한 초기 위상 정보만 바꿨다. 버퍼의 순개선은 +2.44%p [0.28, 5.06], 복구 17개와 신규 오류 2개였다. 원시 WAV 읽기부터 반환 ID까지 각 경로를 독립적으로 3회 측정했다. 34회 616개에서 ECAPA는 평균 85.09 ms(31오류), 균등 S/V는 88.40 ms(18오류), 음성 margin으로 공간 처리를 요청한 정책은 85.28 ms(23오류, 42회 추가 호출)였다. 발화 종료와 모델·등록의 사전 준비를 가정했다. 동일 회의 내 추가 공간 호출 횟수를 고정하고 위치를 10,000번 바꾸면 margin 정책의 관측 순복구 8개에 대응하는 기대는 2.00개였다(단측 p=0.0049). 길이 정책은 20오류, 평균 76.52 ms로 음성 단독보다 8.57 ms [7.20, 10.12]를 절약했다. 길이 정책과 같은 공간 호출 167회의 무작위 배정은 평균 -13.89개의 순복구, 추정 64.32 ms였다. 호출 수가 같아도 실제 처리 시간은 달랐다. 공간 단독·음성 단독·균등 S/V를 발화와 무관하게 무작위로 배정하는 정책 중 평가 자료에서 가장 유리한 조합을 계산했다. 평균 76.52 ms에서 길이 규칙의 SAE는 3.25%, 고정 처리 조합의 기대 SAE는 4.42%로 차이는 +1.17%p [-0.62, 3.64]였다. 동일한 방법에서 margin 규칙 차이는 -0.42%p [-1.89, 0.75]였다. 같은 SAE를 허용하면 길이 규칙은 9.30 ms 빨랐지만 회의 bootstrap 중 고정 조합이 해당 SAE에 도달한 것은 6894/10,000회다. 고정 혼합값은 실측 단일 경로를 이용한 사후 기대값이다.

| policy | n | errors | sae | der | channels | invocations | cpu_ms | io_ms | rtf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 distributed | 616 | 134 | 21.75 | 11.48 | 2.00 | 616 | 1.37 | 0.28 | 0.00 |
| 4 distributed | 616 | 189 | 30.68 | 17.07 | 4.00 | 616 | 2.71 | 0.60 | 0.00 |
| 6 distributed | 616 | 78 | 12.66 | 7.04 | 6.00 | 616 | 5.16 | 0.98 | 0.00 |
| 7 distributed | 616 | 84 | 13.64 | 6.14 | 7.00 | 616 | 6.79 | 1.23 | 0.00 |
| Adaptive 5.5 | 616 | 154 | 25.00 | 14.91 | 4.61 | 741 | 4.11 | 0.85 | 0.00 |
| Adaptive 6 | 616 | 104 | 16.88 | 9.90 | 5.73 | 972 | 6.40 | 1.28 | 0.00 |

**통계적 불확실성.** 고정 녹음의 기계 측정, 가동 중인 다른 작업과 파일 캐시가 시간에 영향을 준다. SAE의 회의 CI는 별도 표.

**관찰.** 기하·발화별 신뢰도와 재처리 비용까지 포함하는 예산 정책이 다음 검증 대상이다.

**실패 사례.** 학습한 추가 처리 정책보다 고정 배치가 유리한 예산점이 있다.

**다른 설명.** 개발에서 추정한 채널 예산이 평가에서 그대로 유지되지 않고 재처리 비용이 더해진다.

**한계.** 버퍼가 있어야 지나간 채널 신호를 재처리할 수 있다. 전력·USB·실제 하드웨어 활성화 및 MACs는 미측정이다.

**후속 검증.** 고정 K와 실제 계산 예산을 맞춰 gate 비용까지 측정한다.

원자료 · [notsofar_pareto.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/notsofar_pareto.csv) · [causal_policy_metrics.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/causal_policy_metrics.csv) · [causal_policy_contrasts.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/causal_policy_contrasts.csv) · [causal_policy_config.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/causal_policy_config.json) · [matched_budget_controls.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/matched_budget_controls.csv) · [measurements.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/measurements.csv) · [pareto.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/pareto.csv) · [modality_call_cost.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/modality_call_cost.csv) · [decision_benchmark.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/decision_benchmark.json) · [notsofar_benchmark.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/notsofar_benchmark.json) · [duration_matched_invocations.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/duration_matched_invocations.json) · [endpoint_matched_random.json](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/endpoint_matched_random.json) · [equal_budget_fixed_mixtures.csv](/home/yereum/proj/multi-speaker/own/proposal/experiments/E14_accuracy_compute/results/20261203T233924KST/equal_budget_fixed_mixtures.csv)
