# Observation Experiment: Dynamic Microphone Channel Selection

## 1. 연구 목적

기존 N01의 UMA-16 실측 데이터를 활용하여 Dynamic Channel Selection의 연구 타당성을 검증하라.

단순히 마이크 채널 수를 줄였을 때 정확도가 어떻게 변하는지를 확인하는 데 그치지 말고, 다음 연구 질문에 답할 수 있는 정교한 Observation을 도출하라.

- 동일한 채널 수에서도 마이크 조합에 따라 다중화자 위치 추정 성능이 크게 달라지는가?
- 적절한 소수의 채널이 전체 16채널과 유사하거나 더 좋은 성능을 달성할 수 있는가?
- 최적의 채널 조합은 발화 구간, 화자 위치, 음량 차이에 따라 달라지는가?
- 정적인 채널 선택보다 동적인 채널 선택이 유리한가?
- 화자와 가까운 마이크를 선택하는 것이 실제로 최선인가?
- 강한 화자에게 가려진 약한 화자를 특정 채널 조합으로 복구할 수 있는가?

특정 가설이 참이라는 전제하에 실험하지 말고, 가설이 틀렸다면 그 결과와 원인도 명확하게 보고하라.

## 2. 기존 실험 재사용 및 검증

기존 실험 경로:

`/home/yereum/proj/multi-speaker/own/baseline/observations/uma16-n01/a1-calibrated/`

다음 파일을 먼저 분석하라.

- measure.py
- METHODS.txt
- pair_windows.csv
- excerpt_scores.csv
- N01 A1의 16채널 원본 녹음 및 좌석별 calibration 데이터

기존 1,791개 평가 구간, 222ms 분석 길이, 발화 정답, 주파수 처리 방식, 공간 패턴, Explained Energy 계산 방식을 최대한 동일하게 유지하라.

16채널에서 Individual Ranking 35.2%, Joint Fitting 65.5%가 재현되는지 먼저 검증하라.

기존 실험과 새로운 실험의 차이는 원칙적으로 입력 마이크 채널의 구성에만 있어야 한다.

## 3. EXP-01: Channel Count Sweep

K = 2, 3, 4, 6, 8, 12, 16에 대해 두 화자의 위치 식별 정확도를 측정하라.

모든 채널 조합에 대해 가능한 범위에서 Individual Ranking과 Joint Fitting을 평가하라.

단, Joint Fitting이 2채널에서 두 공간 벡터를 사용하여 모든 관측을 설명할 수 있는 수학적 퇴화가 발생하는지 확인하라. 후보별 점수가 모두 동일하거나 100%에 가까워지는 경우 이를 정상적인 위치 추정 성능으로 해석하지 말고 별도로 보고하라.

채널 수에 따른 행렬 rank, condition number, 후보 점수 간 margin 및 tie 발생 빈도도 분석하라.

4채널의 1,820개 조합 전수 평가를 최우선으로 수행하라.

8채널 및 6채널 전수 평가가 지나치게 오래 걸리는 경우 대표 조합 및 층화 무작위 샘플을 우선 평가한 뒤 점진적으로 확장하라.

## 4. EXP-02: Channel Selection Strategy Comparison

다음 방식을 동일한 K에서 비교하라.

1. Random Selection: 무작위로 채널을 선택하고 충분한 반복 실험으로 평균과 분산 측정.

2. Proximity-based Selection: 화자 위치와 가까운 마이크 선택. 두 화자에 대해 균형 있게 채널을 배정하는 방식도 비교. 정답 위치를 사용하는 Oracle 버전과 추정 위치만 사용하는 실제 추론 가능 버전을 구분.

3. Energy-based Selection: 관측된 신호 에너지가 높은 채널 선택.

4. Geometry-based Selection: 넓은 aperture, 모서리, 중앙, 수평, 수직, 분산형 배열 등 비교.

5. Best Fixed Selection: 전체 구간에서 공통으로 사용하는 최적의 고정 채널 조합. 전체 데이터에서 사후 선택한 상한과 개발 데이터에서 선택 후 별도 평가한 결과를 구분.

6. Oracle Adaptive Selection: 각 구간에서 정답 좌석 쌍을 맞힐 수 있는 채널 조합이 하나라도 존재하는지를 평가하여 잠재적 복구 상한 계산.

7. Full Array: 전체 16채널 사용.

Oracle이 추론 시 정답 정보를 사용하는 실제 배포 불가능한 상한임을 명확히 표시하라.

특히 수많은 조합을 검색하면 우연히 정답을 맞히는 조합이 존재할 수 있으므로 Oracle 정확도만으로 동적 채널 선택이 유효하다고 결론 내리지 마라.

가능하다면 A1에서 선택한 구간별 채널 조합을 동일 대화의 독립 반복 녹음에 적용하여 복구 효과가 재현되는지 확인하라.

## 5. EXP-03: Channel Combination Sensitivity

동일한 4채널 수에서 마이크 조합에 따른 성능 편차를 철저히 분석하라.

- 전체 1,820개 조합의 평균, 중앙값, 최솟값, 최댓값 및 분위수.
- 가장 좋은 조합과 가장 나쁜 조합의 배열 형태.
- 인접 마이크 중심 조합과 넓게 분산된 조합의 차이.
- 채널 간 거리, aperture, 공간 패턴 간 유사도와 정확도의 관계.
- 두 화자의 위치 관계에 따라 유리한 배열 형태가 달라지는지 분석.

좌석 쌍의 공간 벡터 간 정규화된 유사도 및 condition number를 계산하고, 이를 채널 조합의 화자 구별 능력과 연결하여 분석하라.

단순히 최적 채널 번호를 나열하는 데 그치지 말고 물리적·수학적 원인을 탐색하라.

## 6. EXP-04: Temporal Variation of Optimal Channels

실제 대화가 진행됨에 따라 유리한 마이크 조합이 어떻게 달라지는지 분석하라.

- 4채널 Best Fixed 대비 Oracle Adaptive의 정확도 차이.
- 각 구간에서 성공한 채널 조합의 수와 분포.
- 화자 쌍이 바뀌었을 때 유리한 채널 조합의 변화.
- 연속 구간 간 유효 채널 조합의 일관성.
- 0.25초, 0.5초, 1초, 2초, 5초 단위로 채널 선택을 유지할 때의 정확도 변화.
- 채널 전환 빈도 및 실제 재계산 비용.

특정 구간에서 정답을 맞히는 조합이 여러 개일 수 있으므로, 임의의 Oracle 조합 하나가 바뀐다는 사실만으로 동적 제어의 필요성을 주장하지 마라.

## 7. EXP-05: Weak Speaker Recovery

기존 Playback Level Difference 그룹을 그대로 활용하라.

- 0–3 dB
- 3–6 dB
- 6–12 dB
- 12–24 dB
- ≥24 dB

각 그룹에서 채널 수 및 채널 조합에 따른 위치 추정 정확도를 비교하라.

Both Seats Correct뿐 아니라 다음 지표를 별도로 계산하라.

- Stronger Speaker Recall
- Weaker Speaker Recall
- At-least-one-seat Accuracy
- 16채널 실패 → 부분 채널 성공 비율
- 16채널 성공 → 부분 채널 실패 비율

강한 화자와 약한 화자의 구분은 기존 디지털 재생 트랙 RMS 기준임을 명시하라. 이를 실제 마이크 수신 SIR과 혼동하지 마라.

인접 여부와 음량 차이를 동시에 고려하는 교차 분석도 수행하여 두 변수의 영향을 최대한 분리하라.

## 8. EXP-06: Predictability of Channel Utility

Oracle 실험에서 유의미한 개선 가능성이 발견된 경우, 실제 추론 시 이용 가능한 특징만으로 유리한 채널 조합을 예측할 수 있는지 소규모 실험을 수행하라.

후보 특징:

- Spatial score margin
- Explained Energy 및 residual energy
- Spatial posterior entropy
- Inter-channel coherence
- Estimated overlap
- Estimated direction
- Spatial signature similarity

정답 화자 위치, 실제 재생 음량 차이, 미래 발화, 처리하지 않기로 한 채널의 고비용 특징을 몰래 입력으로 활용하지 마라.

초기에는 heuristic, logistic regression, small MLP 등 단순한 방법으로 검증하라. 동일한 구간에서 학습하고 평가하지 말고 시간 블록 또는 별도 회의로 분리하라.

## 9. 반드시 생성할 Figure

Fig. 1. Channel Count vs. Localization Accuracy  
X축: 마이크 채널 수.  
Y축: Both Seats Correct (%).  
Random, Proximity, Best Fixed, Oracle Adaptive, Full Array 비교.

Fig. 2. Performance Distribution across 4-channel Subsets  
1,820개 조합의 정확도 분포를 CDF 또는 box plot으로 표현.

Fig. 3. Best and Worst Microphone Geometries  
동일한 4채널에서 최고·최저 성능 배열의 실제 마이크 배치를 시각화.

Fig. 4. Channel Utility under Speaker Proximity and Level Imbalance  
화자 인접 여부와 음량 차이에 따른 채널 구성별 성능 heatmap.

Fig. 5. Stronger vs. Weaker Speaker Recall  
음량 차이에 따른 강한 화자 및 약한 화자의 개별 검출률.

Fig. 6. Temporal Variation of Channel Utility  
실제 대화 시간축에서 화자 활성화, 채널 조합, 위치 추정 성공 여부를 함께 표현.

Fig. 7. Accuracy–Computation Trade-off  
실측 처리 시간 또는 연산 비용 대비 정확도를 비교. 채널 선택 및 특징 추출 비용도 포함.

모든 Figure는 실제 측정 데이터만 사용하고, Times New Roman, 검정색 테두리, 완전한 사각형 축, 통일된 색상 및 범례 스타일을 적용하라.

## 10. 실행 전략

오늘 밤 가용 실행 시간과 GPU·CPU·RAM·디스크 상태를 고려해 가능한 한 많은 유효한 실험을 수행하라.

- 동일 음성 및 calibration 특징을 반복 계산하지 말고 캐싱하라.
- 가능하면 기존 점수 계산을 수학적으로 동일한 벡터화 연산으로 최적화하라.
- 소규모 brute-force 결과와 최적화된 결과의 일치 여부를 검증하라.
- 중간 결과를 주기적으로 저장하고 중단 후 재개 가능하도록 구성하라.
- 기존 재현 코드와 원본 녹음은 수정하거나 삭제하지 마라.
- 우선순위는 기존 결과 재현 → 4채널 전수 평가 → Best Fixed와 Oracle 비교 → 약한 화자 복구 → 시간적 변화 분석 → 실제 선택 정책 검증 순서로 설정하라.

## 11. 최종 결과 보고

실험별로 다음 내용을 반드시 보고하라.

- Experimental Setup
- Quantitative Results
- Observation
- Root Cause
- Design Implication
- Counterexamples and Limitations
- Follow-up Experiment

특히 단순히 정확도 수치를 나열하지 말고 각 Observation이 향후 Spatial Encoder, Dynamic Channel Selector, Multimodal Fusion, Speaker Recovery Architecture를 어떻게 변경해야 하는지 설명하라.

모든 원본 결과 CSV, 실행 코드, 설정, Figure, 실행 로그를 보존하라.

최종적으로 Dynamic Channel Selection이 실제로 유의미한 연구 방향인지, 어떤 설계가 타당한지, 기존 가설 중 무엇을 폐기해야 하는지를 실험적 근거에 기반하여 판단하라.