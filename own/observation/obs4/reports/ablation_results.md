# 구성 요소 대조

모든 수치는 DER(%). 가로 열은 서로 다른 모집단이다. full과 같은 너비의 입력 제거 대조는 동일 dense 층을 실행한다. 전처리까지 같다고 할 수는 없다. no_damage_loss는 복구기 학습 벌점 제거, no_damage는 M5 추론 효용의 손상 항 제거다. no_acoustic은 Nemotron posterior와 슬롯은 유지한다. allch는 정밀 공간 처리만 전체 채널을 쓴다. same_groupB는 게이트와 억제 방법을 유지하는 마이크 대조다.

| 방법 | N01 | confirm | N11 | stress | prefix | middle | ali |
|---|---|---|---|---|---|---|---|
| nemotron | 43.512 | 26.595 | 51.872 | 30.532 | 23.610 | 12.319 | 17.529 |
| tuned | 41.835 | 26.702 | 52.539 | 30.020 | 24.311 | 12.713 | 19.942 |
| attention | 38.161 | 24.006 | 59.669 | 29.207 | 64.746 | 26.185 | 26.189 |
| full | 32.202 | 23.459 | 49.158 | 28.451 | 40.286 | 17.376 | 20.983 |
| efficient | 30.924 | 23.676 | 52.821 | 24.265 | 42.336 | 15.574 | 21.695 |
| acoustic | 40.753 | 23.997 | 59.271 | 31.002 | 25.678 | 13.325 | 19.659 |
| posterior | 36.652 | 25.047 | 53.090 | 30.459 | 24.264 | 12.541 | 21.009 |
| late | 38.843 | 25.616 | 52.080 | 27.298 | 29.982 | 12.162 | 20.479 |
| concat | 37.041 | 24.365 | 52.231 | 28.478 | 46.572 | 17.186 | 22.700 |
| no_acoustic | 33.053 | 23.387 | 50.125 | 29.187 | 48.424 | 18.969 | 24.154 |
| no_intermediate | 31.557 | 23.578 | 49.999 | 26.914 | 36.251 | 16.384 | 22.863 |
| raw | 33.091 | 23.539 | 49.640 | 28.377 | 43.683 | 15.725 | 21.698 |
| no_preservation | 36.558 | 24.019 | 54.300 | 29.120 | 56.623 | 19.729 | 20.768 |
| fixed | 32.183 | 23.475 | 49.365 | 28.546 | 45.254 | 17.401 | 21.832 |
| no_memory | 35.387 | 24.028 | 52.611 | 26.806 | 53.161 | 19.091 | 22.661 |
| no_recovery | 33.636 | 23.167 | 48.539 | 29.294 | 44.725 | 18.651 | 19.949 |
| no_damage | 35.609 | 23.414 | 51.008 | 29.089 | 35.161 | 15.736 | 20.319 |
| no_phase | 32.998 | 22.925 | 53.244 | 24.865 | 40.403 | 18.139 | 22.007 |
| full_42 | 33.760 | 23.252 | 53.364 | 26.487 | 47.196 | 21.702 | 23.240 |
| full_73 | 33.151 | 23.240 | 51.272 | 28.164 | 44.178 | 17.866 | 22.423 |
| allch | 32.445 | 23.872 | 49.051 | 29.197 | 40.682 | 15.811 | 20.960 |
| m5_13 | 35.714 | 23.334 | 51.026 | 29.110 | 34.286 | 15.177 | 20.069 |
| best_fixed_same_gate | 35.659 | 23.383 | 50.922 | 29.236 | 33.314 | 14.439 | 19.874 |
| same_groupB | 35.601 | 23.404 | 50.928 | 29.108 | 34.490 | 14.923 | 20.085 |
| same_mode | 35.780 | 23.337 | 51.026 | 29.238 | 33.074 | 14.751 | 19.861 |
| same_random | 35.487 | 23.521 | 51.110 | 29.354 | 38.563 | 16.054 | 20.768 |
| same_energy | 35.728 | 23.378 | 50.951 | 29.060 | 34.250 | 14.976 | 19.994 |
| same_coherence | 35.686 | 23.348 | 51.069 | 29.081 | 34.646 | 15.263 | 20.033 |
| no_false | 35.669 | 23.363 | 51.002 | 29.130 | 34.784 | 15.381 | 20.085 |
| no_cost | 35.682 | 23.320 | 51.021 | 29.110 | 34.370 | 15.177 | 20.069 |
| quality | 34.820 | 23.901 | 51.178 | 28.799 | 38.676 | 17.261 | 21.223 |
| m5_13_force | 34.959 | 23.417 | 51.116 | 28.748 | 34.808 | 15.370 | 20.059 |
| m5_42 | 35.651 | 23.567 | 50.824 | 29.142 | 35.210 | 15.589 | 19.893 |
| m5_73 | 35.814 | 23.571 | 51.066 | 29.564 | 33.789 | 14.403 | 19.926 |
| m6_13 | 34.604 | 23.513 | 51.149 | 28.495 | 33.757 | 14.454 | 19.887 |
| m6_13_force | 34.604 | 23.513 | 51.149 | 28.495 | 33.757 | 14.454 | 19.887 |
| m6_42 | 34.303 | 23.584 | 51.093 | 29.197 | 35.347 | 14.958 | 19.926 |
| m6_73 | 34.657 | 23.454 | 51.116 | 28.536 | 36.195 | 14.812 | 19.913 |
| fixed_action0 | 35.062 | 23.426 | 51.083 | 29.057 | 33.243 | 14.966 | 19.799 |
| fixed_action1 | 33.968 | 24.054 | 51.296 | 29.045 | 44.509 | 17.526 | 21.441 |
| fixed_action2 | 34.904 | 23.476 | 51.030 | 28.664 | 33.750 | 14.618 | 19.858 |
| fixed_action3 | 33.867 | 24.073 | 51.343 | 28.973 | 46.848 | 17.390 | 21.419 |
| no_damage_loss | 32.808 | 23.345 | 49.738 | 27.267 | 40.692 | 17.505 | 20.843 |
| contrast_13 | N/A | N/A | N/A | 28.932 | 34.250 | 14.944 | 20.030 |
| contrast_42 | N/A | N/A | N/A | 29.062 | 33.632 | 15.130 | 20.121 |
| contrast_73 | N/A | N/A | N/A | 29.028 | 33.887 | 15.044 | 20.137 |
| robust_13 | N/A | N/A | N/A | N/A | N/A | N/A | 18.297 |
| robust_fixed | N/A | N/A | N/A | N/A | N/A | N/A | 18.280 |
| robust_groupB | N/A | N/A | N/A | N/A | N/A | N/A | 18.316 |
| average_13 | N/A | N/A | N/A | N/A | N/A | N/A | 18.521 |
| robust_42 | N/A | N/A | N/A | N/A | N/A | N/A | 18.931 |
| average_42 | N/A | N/A | N/A | N/A | N/A | N/A | 18.043 |
| robust_73 | N/A | N/A | N/A | N/A | N/A | N/A | 18.410 |
| average_73 | N/A | N/A | N/A | N/A | N/A | N/A | 17.913 |

## 장면 또는 회의별 짝지은 차이

모델 DER에서 대조군 DER을 뺀 %p다. 음수는 개선을 뜻한다. 같은 방의 회의를 묶은 보조 구간도 표시했다. 각 5,000회 재표집했다.

| 자료 | 단위 | 모델 | 대조군 | 차이 | 하한 | 상한 |
|---|---|---|---|---|---|---|
| confirm | recording | full | nemotron | -3.135 | -3.749 | -2.563 |
| confirm | recording | full | acoustic | -0.537 | -0.950 | -0.132 |
| confirm | recording | m5_13 | nemotron | -3.261 | -3.885 | -2.665 |
| confirm | recording | m5_13 | best_fixed_same_gate | -0.049 | -0.225 | 0.120 |
| confirm | recording | m5_13 | same_groupB | -0.070 | -0.179 | 0.036 |
| confirm | recording | m5_13 | attention | -0.672 | -1.026 | -0.323 |
| stress | recording | full | nemotron | -2.080 | -3.311 | -1.073 |
| stress | recording | full | acoustic | -2.551 | -3.891 | -1.366 |
| stress | recording | m5_13 | nemotron | -1.421 | -2.128 | -0.758 |
| stress | recording | m5_13 | best_fixed_same_gate | -0.125 | -0.446 | 0.217 |
| stress | recording | m5_13 | same_groupB | 0.002 | -0.286 | 0.318 |
| stress | recording | m5_13 | attention | -0.097 | -0.809 | 0.565 |
| stress | recording | contrast_13 | same_groupB | -0.176 | -0.447 | 0.034 |
| prefix | recording | full | nemotron | 16.675 | 12.285 | 22.422 |
| prefix | recording | full | acoustic | 14.608 | 10.893 | 19.119 |
| prefix | recording | m5_13 | nemotron | 10.676 | 5.970 | 16.477 |
| prefix | recording | m5_13 | best_fixed_same_gate | 0.973 | -0.380 | 2.548 |
| prefix | recording | m5_13 | same_groupB | -0.203 | -1.124 | 0.909 |
| prefix | recording | m5_13 | attention | -30.460 | -36.507 | -24.627 |
| prefix | recording | contrast_13 | same_groupB | -0.240 | -0.929 | 0.537 |
| prefix | room_prefix | full | nemotron | 16.675 | 10.861 | 27.757 |
| prefix | room_prefix | full | acoustic | 14.608 | 9.245 | 22.808 |
| prefix | room_prefix | m5_13 | nemotron | 10.676 | 4.384 | 21.732 |
| prefix | room_prefix | m5_13 | best_fixed_same_gate | 0.973 | 0.183 | 1.778 |
| prefix | room_prefix | m5_13 | same_groupB | -0.203 | -0.634 | 0.204 |
| prefix | room_prefix | m5_13 | attention | -30.460 | -38.732 | -23.421 |
| prefix | room_prefix | contrast_13 | same_groupB | -0.240 | -0.915 | 0.426 |
| middle | recording | full | nemotron | 5.057 | 1.996 | 8.854 |
| middle | recording | full | acoustic | 4.050 | 1.416 | 7.592 |
| middle | recording | m5_13 | nemotron | 2.858 | 0.458 | 6.023 |
| middle | recording | m5_13 | best_fixed_same_gate | 0.738 | 0.109 | 1.584 |
| middle | recording | m5_13 | same_groupB | 0.254 | -0.243 | 0.994 |
| middle | recording | m5_13 | attention | -11.008 | -17.780 | -6.380 |
| middle | recording | contrast_13 | same_groupB | 0.021 | -0.422 | 0.630 |
| middle | room_prefix | full | nemotron | 5.057 | 2.502 | 7.904 |
| middle | room_prefix | full | acoustic | 4.050 | 1.684 | 6.867 |
| middle | room_prefix | m5_13 | nemotron | 2.858 | 0.950 | 4.937 |
| middle | room_prefix | m5_13 | best_fixed_same_gate | 0.738 | 0.125 | 1.342 |
| middle | room_prefix | m5_13 | same_groupB | 0.254 | -0.277 | 0.755 |
| middle | room_prefix | m5_13 | attention | -11.008 | -12.779 | -8.890 |
| middle | room_prefix | contrast_13 | same_groupB | 0.021 | -0.445 | 0.404 |
| ali | recording | full | nemotron | 3.454 | 2.161 | 4.807 |
| ali | recording | full | acoustic | 1.324 | 0.225 | 2.467 |
| ali | recording | m5_13 | nemotron | 2.540 | 1.410 | 3.776 |
| ali | recording | m5_13 | best_fixed_same_gate | 0.195 | 0.051 | 0.370 |
| ali | recording | m5_13 | same_groupB | -0.016 | -0.083 | 0.061 |
| ali | recording | m5_13 | attention | -6.121 | -9.529 | -3.062 |
| ali | recording | contrast_13 | same_groupB | -0.055 | -0.203 | 0.070 |
| ali | recording | robust_13 | nemotron | 0.768 | 0.197 | 1.425 |
| ali | recording | robust_13 | robust_fixed | 0.016 | -0.035 | 0.079 |
| ali | recording | robust_13 | robust_groupB | -0.020 | -0.050 | 0.003 |
| ali | recording | robust_13 | average_13 | -0.224 | -0.541 | 0.050 |
| ali | room_prefix | full | nemotron | 3.454 | 2.088 | 5.401 |
| ali | room_prefix | full | acoustic | 1.324 | 0.454 | 2.828 |
| ali | room_prefix | m5_13 | nemotron | 2.540 | 1.325 | 4.620 |
| ali | room_prefix | m5_13 | best_fixed_same_gate | 0.195 | 0.118 | 0.317 |
| ali | room_prefix | m5_13 | same_groupB | -0.016 | -0.045 | 0.026 |
| ali | room_prefix | m5_13 | attention | -6.121 | -10.521 | -0.516 |
| ali | room_prefix | contrast_13 | same_groupB | -0.055 | -0.114 | 0.033 |
| ali | room_prefix | robust_13 | nemotron | 0.768 | 0.161 | 1.655 |
| ali | room_prefix | robust_13 | robust_fixed | 0.016 | -0.029 | 0.096 |
| ali | room_prefix | robust_13 | robust_groupB | -0.020 | -0.059 | 0.000 |
| ali | room_prefix | robust_13 | average_13 | -0.224 | -0.702 | 0.026 |

## 세 학습 seed의 변동

| 자료 | 방법 | 평균 DER (%) | 표본 분산 (%p²) |
|---|---|---|---|
| N01 | full | 33.038 | 0.61651 |
| N01 | m5 | 35.726 | 0.0068 |
| N01 | m6 | 34.521 | 0.03649 |
| confirm | full | 23.317 | 0.01523 |
| confirm | m5 | 23.491 | 0.01846 |
| confirm | m6 | 23.517 | 0.00421 |
| N11 | full | 51.265 | 4.42353 |
| N11 | m5 | 50.972 | 0.01675 |
| N11 | m6 | 51.119 | 0.00077 |
| stress | full | 27.701 | 1.12566 |
| stress | m5 | 29.272 | 0.06419 |
| stress | m6 | 28.743 | 0.15534 |
| stress | contrast | 29.007 | 0.00457 |
| prefix | full | 43.887 | 12.00304 |
| prefix | m5 | 34.428 | 0.51984 |
| prefix | m6 | 35.100 | 1.53123 |
| prefix | contrast | 33.923 | 0.09624 |
| middle | full | 18.981 | 5.61093 |
| middle | m5 | 15.056 | 0.36217 |
| middle | m6 | 14.741 | 0.06746 |
| middle | contrast | 15.040 | 0.00869 |
| ali | full | 22.215 | 1.30598 |
| ali | m5 | 19.963 | 0.00873 |
| ali | m6 | 19.909 | 0.00039 |
| ali | contrast | 20.096 | 0.00335 |
| ali | robust | 18.546 | 0.11431 |
| ali | average | 18.159 | 0.10255 |
