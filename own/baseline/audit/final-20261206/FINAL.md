# 8개 baseline 후속 재현 결과

2026-12-06 16:15:11 ~ 2026-12-07 04:15:11 KST. 신규 진입 마감은 04:05:11 KST였다. 관측된 마지막 worker 종료 시각은 2026-12-07T04:07:54+09:00다. A/B는 같은 물리 호스트의 두 소프트웨어 설치다.

04:05:11 이후 새 회의·모델 진입을 닫았다. 이미 실행 중이던 DiariZen 비교 설치의 마지막 embedding·RTTM·DER 저장에 최대 4분을 사용했다. 해당 회의의 A/B stage 영수증 저장 True.

핵심 세 경로의 실제 optimizer 학습은 472.1분이었다. SPATEX는 세 경로 모두 개발에서 큰 화자에 치우쳤다. PhaseCoder 1.5M은 같은 독립 배열 512개에서 좌표계 진단 Acc@10이 23.63%까지 올라갔지만 새 방에서는 5.70%였다. Gemma는 개발 T1의 네 방향 대조쌍 모두에서 공간 입력에 맞게 답을 바꿨고, 두 화자의 위치 필드를 모두 정확하게 생성한 답은 0/8이었다. 신규 정식 Gate 및 등록 benchmark 완료는 각각 0건이다.

## SPATEX fixed-4

|경로|기본 계획 신규 update|기본 최종 Adam|단계별 update|별도 발화 / 배치 진단 update|독립 방향·quiet|
|---|---:|---:|---|---|---|
|single|432|3400|four 128, levels 304|128 / 32|선택 시점 미도달|
|paired|432|3400|four 128, levels 304|128 / 32|선택 시점 미도달|
|corrected|420|3388|four 128, levels 292|128 / 32|선택 시점 미도달|

|경로·단계·step|조건|enrollment|방향 전환|대상 SI-SNRi dB|올바른 목표 선택|quiet 선택|최대 에너지 선택|loss|
|---|---|---|---:|---:|---:|---:|---:|---:|
|corrected/four/128|train_equal|same_enrollment|4/4|9.31|8/8|0/0|0/0|0.0841|
|corrected/four/128|train_equal|matching_enrollment|4/4|9.31|8/8|0/0|0/0|0.1998|
|corrected/four/128|A_same_speakers_new_speech|same_enrollment|4/4|-0.55|8/8|0/0|0/0|0.3336|
|corrected/four/128|A_same_speakers_new_speech|matching_enrollment|4/4|-0.55|8/8|0/0|0/0|0.3150|
|corrected/four/128|B_swapped_bearings|same_enrollment|0/1|-13.75|0/2|0/0|0/0|0.7220|
|corrected/four/128|B_swapped_bearings|matching_enrollment|0/1|-13.75|0/2|0/0|0/0|0.7449|
|corrected/four/128|E_replaced_speaker_at_fixed_bearing|same_enrollment|1/1|1.04|2/2|0/0|0/0|0.3149|
|corrected/four/128|E_replaced_speaker_at_fixed_bearing|matching_enrollment|1/1|1.04|2/2|0/0|0/0|0.3771|
|corrected/four/128|E_dev_equal|same_enrollment|2/16|-4.12|15/32|0/0|0/0|0.3538|
|corrected/four/128|E_dev_equal|matching_enrollment|2/16|-4.12|15/32|0/0|0/0|0.3809|
|corrected/four/128|D_dev_quiet_first|same_enrollment|0/16|-5.43|15/32|1/16|29/32|0.6426|
|corrected/four/128|D_dev_quiet_first|matching_enrollment|0/16|-5.43|15/32|1/16|29/32|0.6328|
|corrected/four/128|D_dev_quiet_second|same_enrollment|0/16|-5.35|16/32|0/16|32/32|0.2773|
|corrected/four/128|D_dev_quiet_second|matching_enrollment|0/16|-5.35|16/32|0/16|32/32|0.3320|
|corrected/four/128|F_dev_three_equal|same_enrollment|1/16|-3.57|9/32|0/0|0/0|0.4481|
|corrected/four/128|F_dev_three_equal|matching_enrollment|1/16|-3.57|9/32|0/0|0/0|0.4845|
|corrected/four/128|G_dev_three_natural|same_enrollment|2/16|-3.33|10/32|4/23|22/32|0.4557|
|corrected/four/128|G_dev_three_natural|matching_enrollment|2/16|-3.33|10/32|4/23|22/32|0.4915|
|corrected/levels/128|train_equal|same_enrollment|4/4|8.31|8/8|0/0|0/0|0.1239|
|corrected/levels/128|train_equal|matching_enrollment|4/4|8.31|8/8|0/0|0/0|0.2002|
|corrected/levels/128|A_same_speakers_new_speech|same_enrollment|4/4|-1.45|8/8|0/0|0/0|0.3630|
|corrected/levels/128|A_same_speakers_new_speech|matching_enrollment|4/4|-1.45|8/8|0/0|0/0|0.3261|
|corrected/levels/128|B_swapped_bearings|same_enrollment|0/1|-10.78|0/2|0/0|0/0|0.6933|
|corrected/levels/128|B_swapped_bearings|matching_enrollment|0/1|-10.78|0/2|0/0|0/0|0.7065|
|corrected/levels/128|E_replaced_speaker_at_fixed_bearing|same_enrollment|1/1|1.15|2/2|0/0|0/0|0.3206|
|corrected/levels/128|E_replaced_speaker_at_fixed_bearing|matching_enrollment|1/1|1.15|2/2|0/0|0/0|0.3808|
|corrected/levels/128|E_dev_equal|same_enrollment|1/16|-3.95|14/32|0/0|0/0|0.3436|
|corrected/levels/128|E_dev_equal|matching_enrollment|1/16|-3.95|14/32|0/0|0/0|0.3614|
|corrected/levels/128|D_dev_quiet_first|same_enrollment|1/16|-4.90|17/32|1/16|31/32|0.6025|
|corrected/levels/128|D_dev_quiet_first|matching_enrollment|1/16|-4.90|17/32|1/16|31/32|0.6071|
|corrected/levels/128|D_dev_quiet_second|same_enrollment|0/16|-5.38|16/32|0/16|32/32|0.2720|
|corrected/levels/128|D_dev_quiet_second|matching_enrollment|0/16|-5.38|16/32|0/16|32/32|0.2982|
|corrected/levels/128|F_dev_three_equal|same_enrollment|1/16|-3.38|10/32|0/0|0/0|0.4388|
|corrected/levels/128|F_dev_three_equal|matching_enrollment|1/16|-3.38|10/32|0/0|0/0|0.4625|
|corrected/levels/128|G_dev_three_natural|same_enrollment|0/16|-3.27|6/32|3/23|18/32|0.4431|
|corrected/levels/128|G_dev_three_natural|matching_enrollment|0/16|-3.27|6/32|3/23|18/32|0.4686|
|paired/four/128 (부분 34/90)|A_same_speakers_new_speech|same_enrollment|3/4|-1.39|7/8|0/0|0/0|0.3111|
|paired/four/128 (부분 34/90)|A_same_speakers_new_speech|matching_enrollment|3/4|-1.39|7/8|0/0|0/0|0.3112|
|paired/four/128 (부분 34/90)|B_swapped_bearings|same_enrollment|0/1|-14.60|0/2|0/0|0/0|0.7088|
|paired/four/128 (부분 34/90)|B_swapped_bearings|matching_enrollment|0/1|-14.60|0/2|0/0|0/0|0.7078|
|paired/four/128 (부분 34/90)|D_dev_quiet_first|same_enrollment|0/5|-6.52|4/10|0/5|9/10|0.5376|
|paired/four/128 (부분 34/90)|D_dev_quiet_first|matching_enrollment|0/5|-6.52|4/10|0/5|9/10|0.5362|
|paired/four/128 (부분 34/90)|D_dev_quiet_second|same_enrollment|0/5|-5.81|5/10|0/5|10/10|0.2465|
|paired/four/128 (부분 34/90)|D_dev_quiet_second|matching_enrollment|0/5|-5.81|5/10|0/5|10/10|0.2472|
|paired/four/128 (부분 34/90)|E_dev_equal|same_enrollment|0/5|-4.75|3/10|0/0|0/0|0.2966|
|paired/four/128 (부분 34/90)|E_dev_equal|matching_enrollment|0/5|-4.75|3/10|0/0|0/0|0.2961|
|paired/four/128 (부분 34/90)|E_replaced_speaker_at_fixed_bearing|same_enrollment|1/1|-0.44|2/2|0/0|0/0|0.3519|
|paired/four/128 (부분 34/90)|E_replaced_speaker_at_fixed_bearing|matching_enrollment|1/1|-0.44|2/2|0/0|0/0|0.3529|
|paired/four/128 (부분 34/90)|F_dev_three_equal|same_enrollment|0/5|-3.98|2/10|0/0|0/0|0.3712|
|paired/four/128 (부분 34/90)|F_dev_three_equal|matching_enrollment|0/5|-3.98|2/10|0/0|0/0|0.3701|
|paired/four/128 (부분 34/90)|G_dev_three_natural|same_enrollment|0/4|-3.47|3/8|2/5|4/8|0.4277|
|paired/four/128 (부분 34/90)|G_dev_three_natural|matching_enrollment|0/4|-3.47|3/8|2/5|4/8|0.4259|
|paired/four/128 (부분 34/90)|train_equal|same_enrollment|4/4|9.42|8/8|0/0|0/0|0.1025|
|paired/four/128 (부분 34/90)|train_equal|matching_enrollment|4/4|9.42|8/8|0/0|0/0|0.1003|
|single/four/128|train_equal|same_enrollment|4/4|9.41|8/8|0/0|0/0|0.1356|
|single/four/128|train_equal|matching_enrollment|4/4|9.41|8/8|0/0|0/0|0.1402|
|single/four/128|A_same_speakers_new_speech|same_enrollment|3/4|-1.22|7/8|0/0|0/0|0.3363|
|single/four/128|A_same_speakers_new_speech|matching_enrollment|3/4|-1.22|7/8|0/0|0/0|0.3431|
|single/four/128|B_swapped_bearings|same_enrollment|0/1|-14.37|0/2|0/0|0/0|0.7228|
|single/four/128|B_swapped_bearings|matching_enrollment|0/1|-14.37|0/2|0/0|0/0|0.7613|
|single/four/128|E_replaced_speaker_at_fixed_bearing|same_enrollment|1/1|-0.41|2/2|0/0|0/0|0.4121|
|single/four/128|E_replaced_speaker_at_fixed_bearing|matching_enrollment|1/1|-0.41|2/2|0/0|0/0|0.4176|
|single/four/128|E_dev_equal|same_enrollment|2/16|-4.41|15/32|0/0|0/0|0.3986|
|single/four/128|E_dev_equal|matching_enrollment|2/16|-4.41|15/32|0/0|0/0|0.3964|
|single/four/128|D_dev_quiet_first|same_enrollment|2/16|-5.91|17/32|2/16|29/32|0.6668|
|single/four/128|D_dev_quiet_first|matching_enrollment|2/16|-5.91|17/32|2/16|29/32|0.6618|
|single/four/128|D_dev_quiet_second|same_enrollment|0/16|-5.66|16/32|0/16|32/32|0.3410|
|single/four/128|D_dev_quiet_second|matching_enrollment|0/16|-5.66|16/32|0/16|32/32|0.3454|
|single/four/128|F_dev_three_equal|same_enrollment|0/16|-3.75|12/32|0/0|0/0|0.4843|
|single/four/128|F_dev_three_equal|matching_enrollment|0/16|-3.75|12/32|0/0|0/0|0.4782|
|single/four/128|G_dev_three_natural|same_enrollment|2/16|-3.55|11/32|5/23|22/32|0.4888|
|single/four/128|G_dev_three_natural|matching_enrollment|2/16|-3.55|11/32|5/23|22/32|0.4833|

corrected Adam 3,096, enrollment 고정. 원 훈련 장면 / 같은 화자의 새 발화 / 같은 방에서 물리적 방위 교체 / 동일 방위의 화자 교체에서 양방향 목표 선택 4/4 · 4/4 · 0/1 · 1/1. 방위와 화자 교체 대조의 분모는 각각 한 장면이다.

paired Adam 3,096, enrollment 고정. 원 훈련 장면 / 같은 화자의 새 발화 / 같은 방에서 물리적 방위 교체 / 동일 방위의 화자 교체에서 양방향 목표 선택 4/4 · 3/4 · 0/1 · 1/1. 방위와 화자 교체 대조의 분모는 각각 한 장면이다.

single Adam 3,096, enrollment 고정. 원 훈련 장면 / 같은 화자의 새 발화 / 같은 방에서 물리적 방위 교체 / 동일 방위의 화자 교체에서 양방향 목표 선택 4/4 · 3/4 · 0/1 · 1/1. 방위와 화자 교체 대조의 분모는 각각 한 장면이다.

single / four / 128. rows 방향 4/4, quiet 0/0, SI-SNRi 9.41 dB

single / levels / 128. rows 방향 48/48, quiet 32/32, SI-SNRi 6.84 dB · validation 방향 7/48, quiet 3/32, SI-SNRi -5.72 dB

같은 장면에서 음량 우위를 뒤집은 뒤 두 방향 요청이 모두 큰 화자를 따르는 패턴은 single step 128에서 훈련 0/16장면, 개발 13/16장면이었다. 두 음량 모두에서 양방향 추출에 성공한 개발 장면은 0개였다.

paired / four / 128. rows 방향 4/4, quiet 0/0, SI-SNRi 9.42 dB

paired / levels / 128. rows 방향 48/48, quiet 32/32, SI-SNRi 7.20 dB · validation 방향 6/48, quiet 2/32, SI-SNRi -5.94 dB

같은 장면에서 음량 우위를 뒤집은 뒤 두 방향 요청이 모두 큰 화자를 따르는 패턴은 paired step 128에서 훈련 0/16장면, 개발 13/16장면이었다. 두 음량 모두에서 양방향 추출에 성공한 개발 장면은 0개였다.

corrected / four / 128. rows 방향 4/4, quiet 0/0, SI-SNRi 9.31 dB

corrected / levels / 128. rows 방향 48/48, quiet 32/32, SI-SNRi 6.53 dB · validation 방향 2/48, quiet 1/32, SI-SNRi -4.74 dB

같은 장면에서 음량 우위를 뒤집은 뒤 두 방향 요청이 모두 큰 화자를 따르는 패턴은 corrected step 128에서 훈련 0/16장면, 개발 15/16장면이었다. 두 음량 모두에서 양방향 추출에 성공한 개발 장면은 0개였다.

corrected 단일 요인 진단. Adam 3352, 신규 128, 마지막 훈련 loss 0.4043. fixed-dev-dev 전체 방향 2/48, 동음량 방향 1/16, quiet 1/32, 최대 음량 선택 63/64, SI-SNRi -5.03 dB, 개발 loss 미측정 · new-speech-dev 전체 방향 4/48, 동음량 방향 3/16, quiet 1/32, 최대 음량 선택 61/64, SI-SNRi -3.72 dB, 개발 loss 미측정

개발 corrected/fixed-dev-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 15/16개였다.

개발 corrected/new-speech-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 13/16개였다.

paired 단일 요인 진단. Adam 3352, 신규 128, 마지막 훈련 loss 0.4100. fixed-dev-dev 전체 방향 5/48, 동음량 방향 4/16, quiet 1/32, 최대 음량 선택 63/64, SI-SNRi -4.63 dB, 개발 loss 미측정 · new-speech-dev 전체 방향 4/48, 동음량 방향 2/16, quiet 2/32, 최대 음량 선택 60/64, SI-SNRi -4.24 dB, 개발 loss 미측정

개발 paired/fixed-dev-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 15/16개였다.

개발 paired/new-speech-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 12/16개였다.

single 단일 요인 진단. Adam 3352, 신규 128, 마지막 훈련 loss 0.4140. fixed-dev-dev 전체 방향 10/48, 동음량 방향 4/16, quiet 6/32, 최대 음량 선택 58/64, SI-SNRi -6.26 dB, 개발 loss 미측정 · new-speech-dev 전체 방향 4/48, 동음량 방향 3/16, quiet 1/32, 최대 음량 선택 60/64, SI-SNRi -4.60 dB, 개발 loss 미측정

개발 single/fixed-dev-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 10/16개였다.

개발 single/new-speech-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 12/16개였다.

bearing-swap/corrected 단일 요인 진단. Adam 3384, 신규 32, 마지막 훈련 loss 0.6034. fixed-placement-dev 전체 방향 2/48, 동음량 방향 1/16, quiet 1/32, 최대 음량 선택 62/64, SI-SNRi -4.92 dB, 개발 loss 0.4213 · swapped-placement-dev 전체 방향 3/48, 동음량 방향 3/16, quiet 0/32, 최대 음량 선택 64/64, SI-SNRi -1.21 dB, 개발 loss 0.3632

개발 bearing-swap/corrected/fixed-placement-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 14/16개였다.

개발 bearing-swap/corrected/swapped-placement-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 16/16개였다.

bearing-swap/corrected/fixed-placement-train-placements. 같은 화자·음량·발화·방의 훈련 장면에서 방위 배치별 양방향 추출 original 16/16, exchanged 0/16.

bearing-swap/corrected/swapped-placement-train-placements. 같은 화자·음량·발화·방의 훈련 장면에서 방위 배치별 양방향 추출 original 12/16, exchanged 0/16.

bearing-swap/paired 단일 요인 진단. Adam 3384, 신규 32, 마지막 훈련 loss 0.6039. fixed-placement-dev 전체 방향 4/48, 동음량 방향 3/16, quiet 1/32, 최대 음량 선택 63/64, SI-SNRi -4.65 dB, 개발 loss 0.3932 · swapped-placement-dev 전체 방향 2/48, 동음량 방향 2/16, quiet 0/32, 최대 음량 선택 64/64, SI-SNRi -1.00 dB, 개발 loss 0.3562

개발 bearing-swap/paired/fixed-placement-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 15/16개였다.

개발 bearing-swap/paired/swapped-placement-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 16/16개였다.

bearing-swap/paired/fixed-placement-train-placements. 같은 화자·음량·발화·방의 훈련 장면에서 방위 배치별 양방향 추출 original 16/16, exchanged 0/16.

bearing-swap/paired/swapped-placement-train-placements. 같은 화자·음량·발화·방의 훈련 장면에서 방위 배치별 양방향 추출 original 9/16, exchanged 1/16.

bearing-swap/single 단일 요인 진단. Adam 3384, 신규 32, 마지막 훈련 loss 0.6117. fixed-placement-dev 전체 방향 2/48, 동음량 방향 2/16, quiet 0/32, 최대 음량 선택 64/64, SI-SNRi -3.51 dB, 개발 loss 0.3775 · swapped-placement-dev 전체 방향 3/48, 동음량 방향 3/16, quiet 0/32, 최대 음량 선택 64/64, SI-SNRi -1.06 dB, 개발 loss 0.3565

개발 bearing-swap/single/fixed-placement-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 16/16개였다.

개발 bearing-swap/single/swapped-placement-dev. 같은 방에서 두 번의 음량 조건과 두 방향 요청 모두 큰 화자를 따른 장면은 16/16개였다.

bearing-swap/single/fixed-placement-train-placements. 같은 화자·음량·발화·방의 훈련 장면에서 방위 배치별 양방향 추출 original 16/16, exchanged 0/16.

bearing-swap/single/swapped-placement-train-placements. 같은 화자·음량·발화·방의 훈련 장면에서 방위 배치별 양방향 추출 original 11/16, exchanged 1/16.

single/adam3384/fixed-placement-dev 개발에서 SI-SNR(A) − SI-SNR(B)가 방향 요청에 맞게 움직인 장면은 −9/0/+9 dB 순서로 7/16 / 6/16 / 9/16였다. 해당 cue 효과 중앙값 -0.59 / -0.96 / 0.18 dB, 두 방향 요청의 평균으로 측정한 음량 반전 효과 절댓값 중앙값 22.60 dB. [같은 파형·enrollment 대조](spx-cue-margins.json)

paired/adam3384/fixed-placement-dev 개발에서 SI-SNR(A) − SI-SNR(B)가 방향 요청에 맞게 움직인 장면은 −9/0/+9 dB 순서로 9/16 / 9/16 / 8/16였다. 해당 cue 효과 중앙값 0.86 / 0.78 / -0.21 dB, 두 방향 요청의 평균으로 측정한 음량 반전 효과 절댓값 중앙값 18.41 dB. [같은 파형·enrollment 대조](spx-cue-margins.json)

corrected/adam3384/fixed-placement-dev 개발에서 SI-SNR(A) − SI-SNR(B)가 방향 요청에 맞게 움직인 장면은 −9/0/+9 dB 순서로 8/16 / 9/16 / 8/16였다. 해당 cue 효과 중앙값 0.10 / 0.82 / 0.91 dB, 두 방향 요청의 평균으로 측정한 음량 반전 효과 절댓값 중앙값 17.08 dB. [같은 파형·enrollment 대조](spx-cue-margins.json)

발화 교체 대조 16개 방에서 요청 방위와 실제 배치 방위의 최대 차이는 2.8e-14°였다.

개발 16개 장면의 첫 두 화자에 대해 native renderer가 실제 배치한 위치와 목표 방위를 비교했다. 최대 오차 0.00000°, 0.01°를 넘은 화자 0/32명. [배치된 좌표](spx-dev-placement.json)

Gate 3 직전 등록 결과 7/16, 기준 12/16. 이번 native 판정은 미도달이다. 학습 완료 97.pt는 미확보다. 공개 85.pt는 fixed-4에 사용하지 않았다.

## PhaseCoder 1.5M

정상 연속 회전 Adam 98,656의 모델·optimizer에서 시작하며, 복원한 두 sampler의 후속 상태는 기존 Adam 122,656의 보존 상태와 일치했다. 첫 번째 optimizer·배열 대조의 effective batch는 128, 공식 global batch는 512다. 별도 batch-512 훈련 결과는 아래에 표시했다.

|분기|신규 update|훈련 표본 노출|최초 단일 클래스 batch|동일 unseen-array MAE °|Acc@10 %|
|---|---:|---:|---|---:|---:|
|carry|4000|512,000|2503 / class 3|94.29|3.52|
|deform_ordered_3d|4000|512,000|관측 없음|91.64|5.08|
|jitter|4000|512,000|관측 없음|90.87|4.10|
|low_lr|4000|512,000|관측 없음|93.68|4.69|
|moments_zero|4000|512,000|136 / class 3|93.99|3.52|
|ordered_3d|4000|512,000|1184 / class 20|94.34|3.32|
|paper_lr|4000|512,000|2505 / class 3|94.31|3.52|
|planar|4000|512,000|2385 / class 8|93.81|3.91|
|rehearse|4000|512,000|관측 없음|91.56|4.88|
|rehearse_low_lr|4000|512,000|관측 없음|89.07|5.27|
|spacing|4000|512,000|관측 없음|92.68|5.86|
|two_topologies|4000|512,000|관측 없음|94.26|3.32|
|yaw|4000|512,000|관측 없음|91.17|4.10|

carry 동종 geometry 개발 Acc@10 7.03 → 4.88%, MAE 87.13 → 92.82°.

deform_ordered_3d 동종 geometry 개발 Acc@10 6.05 → 9.77%, MAE 91.15 → 72.63°.

jitter 동종 geometry 개발 Acc@10 60.55 → 67.38%, MAE 33.48 → 32.76°.

low_lr 동종 geometry 개발 Acc@10 7.03 → 6.64%, MAE 87.13 → 88.18°.

moments_zero 동종 geometry 개발 Acc@10 7.03 → 5.08%, MAE 87.13 → 92.77°.

ordered_3d 동종 geometry 개발 Acc@10 6.05 → 4.88%, MAE 91.15 → 92.36°.

paper_lr 동종 geometry 개발 Acc@10 7.03 → 4.88%, MAE 87.13 → 92.82°.

planar 동종 geometry 개발 Acc@10 6.64 → 4.49%, MAE 87.37 → 92.66°.

rehearse 동종 geometry 개발 Acc@10 7.03 → 5.08%, MAE 87.13 → 91.52°.

rehearse_low_lr 동종 geometry 개발 Acc@10 7.03 → 5.86%, MAE 87.13 → 91.55°.

spacing 동종 geometry 개발 Acc@10 29.88 → 50.78%, MAE 68.31 → 41.57°.

two_topologies 동종 geometry 개발 Acc@10 47.27 → 67.77%, MAE 38.99 → 22.73°.

yaw 동종 geometry 개발 Acc@10 81.64 → 86.33%, MAE 18.23 → 16.35°.

|Adam 조건|update|최다 클래스 비율|정답 logit|최다 클래스 logit|방위 gradient L2|1차 moment L2|2차 moment L2|방위 가중치 변화 L2|loss|좌표 교란 logit 평균 절대차|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|carry|1|0.06250|-14.36805|-15.03885|6.14164|0.91442|0.21930|0.00344|10.09164|5.96391|
|carry|2503|1.00000|-2.43646|-2.09802|1.05500|0.22148|0.06262|0.00074|4.30232|0.09062|
|low_lr|1|0.06250|-14.64417|-14.99888|6.14164|0.91442|0.21930|0.00034|10.09164|6.05860|
|low_lr|4000|0.15625|-4.95131|-4.81490|1.94132|0.40058|0.09773|0.00011|4.28818|0.26882|
|moments_zero|1|0.07031|-12.69322|-14.45582|6.14164|0.61416|0.00126|0.02987|10.09164|5.00917|
|moments_zero|136|1.00000|-3.62806|-3.10549|1.29177|0.25007|0.01525|0.00173|4.31343|0.07294|
|paper_lr|1|0.06250|-14.37016|-15.03958|6.14164|0.91442|0.21930|0.00341|10.09164|5.96446|
|paper_lr|2505|1.00000|-2.56351|-2.24702|0.95592|0.21953|0.06691|0.00071|4.26727|0.08405|

평면 배열 개발 대조 128개에서 정답 거리와 무잡음 채널 간 도달 시간으로 계산한 방위 MAE는 0.26°, Acc@10은 100.00%였다. 해당 합성 조건의 단일 클래스 출력을 물리적 방위 모호성만으로 설명하기 어렵다.

Spacing endpoint 후속 geometry curriculum 16000 update, Adam 118656, checkpoint audit/final-20261206/phase/geometry-curriculum/state-0.npz.

radii. 개발 동종 배열 MAE 56.96°, Acc@10 13.09%. 원래 임의 3D 배열 개발 MAE 90.45°, Acc@10 4.88%.

bearings. 개발 동종 배열 MAE 70.32°, Acc@10 8.59%. 원래 임의 3D 배열 개발 MAE 91.47°, Acc@10 6.25%.

heights. 개발 동종 배열 MAE 62.65°, Acc@10 12.70%. 원래 임의 3D 배열 개발 MAE 61.10°, Acc@10 11.72%.

channel_order. 개발 동종 배열 MAE 57.08°, Acc@10 18.95%. 원래 임의 3D 배열 개발 MAE 57.08°, Acc@10 18.95%.

동일 독립 임의 배열 512개에서 MAE 85.10° → 57.49°, Acc@10 5.27% → 21.68%, 좌표 permutation 시 출력 클래스 변화 484/512. 이 비교는 합성 임의 배열이며 RSL dev의 논문 조건은 별도다.

동일 임의 3D 스트림에서 기존 Adam과 논문 LR 대조 모두 단일 클래스에 수렴했다. Moment만 지우면 붕괴가 더 빨랐다. 고정 topology의 회전·간격·작은 위치 변화에서 유지되던 방향 분별력이 연속 임의 평면 배열에서 먼저 무너졌다. 독립적으로 마이크 반경, 평면각, 높이, 채널 순서를 도입한 curriculum에서는 임의 3D 개발 성능도 개선됐다.

기존 붕괴 분기와 같은 Adam 122,656, 전환 후 24,000 update 및 3,072,000 표본 노출에서 독립 MAE 56.76°, Acc@10 21.88%, geometry 순서 변경에 반응한 예측 491/512. [동일 예산 endpoint](phase/matched-transfer-24k/comparison.json)

정상 Adam 98,656 좌표만 순서 변경. Encoder CLS 평균 절대 차이 0.986960, raw logit 차이 5.878018, argmax 변화 125/128. [입력·표현·logit 대조](phase/geometry-carry-initial.json)

붕괴 Adam 122,656 좌표만 순서 변경. Encoder CLS 평균 절대 차이 0.002028, raw logit 차이 0.000471, argmax 변화 0/128. [입력·표현·logit 대조](phase/collapsed-geometry.json)

공개 6M 좌표만 순서 변경. Encoder CLS 평균 절대 차이 0.139378, raw logit 차이 3.634438, argmax 변화 34/128. [입력·표현·logit 대조](phase/6m-control.json)

등록 Gate 4 repeat. 신규 6,000/6,000 update, 3,072,000 표본 노출, Adam 6,000. 마지막 평가 step 6000, 개발 Acc@10 4.81%, 클래스 수 11, 최다 클래스 비율 0.5230, 좌표 교란 Acc@10 5.15%. 판정 FAIL {"wilson":false,"improvement":false,"classes":false,"misaligned_drop":false}. 보존 상태 audit/final-20261206/phase/registered-gate4/repeat/state-1.npz.

등록 Gate 4 repeat-acoustic. 신규 6,000/6,000 update, 3,072,000 표본 노출, Adam 124,656. 마지막 평가 step 6000, 개발 Acc@10 5.39%, 클래스 수 11, 최다 클래스 비율 0.5587, 좌표 교란 Acc@10 5.46%. 판정 FAIL {"wilson":false,"improvement":false,"classes":false,"misaligned_drop":false}. 보존 상태 audit/final-20261206/phase/registered-gate4/repeat-acoustic/state-1.npz.

같은 4채널 개발 발화의 직접음 / 잔향 Acc@10. step 1000 5.17 / 5.79% · step 2000 5.58 / 4.55% · step 3000 4.75 / 5.58% · step 4000 5.37 / 4.96% · step 5000 5.79 / 5.17% · step 6000 3.93 / 4.34%.

등록 Gate 4 repeat-acoustic-routed. 신규 6,000/6,000 update, 3,072,000 표본 노출, Adam 125,656. 마지막 평가 step 6000, 개발 Acc@10 5.25%, 클래스 수 8, 최다 클래스 비율 0.4619, 좌표 교란 Acc@10 5.29%. 판정 FAIL {"wilson":false,"improvement":false,"classes":false,"misaligned_drop":false}. 보존 상태 audit/final-20261206/phase/registered-gate4/repeat-acoustic-routed/state.npz.

같은 4채널 개발 발화의 직접음 / 잔향 Acc@10. step 1000 16.74 / 8.88% · step 2000 11.98 / 8.88% · step 3000 11.16 / 7.44% · step 4000 12.40 / 7.44% · step 5000 5.37 / 5.17% · step 6000 4.13 / 4.34%.

등록 Gate 4 repeat-recovered. 신규 6,000/6,000 update, 3,072,000 표본 노출, Adam 124,656. 마지막 평가 step 6000, 개발 Acc@10 5.67%, 클래스 수 4, 최다 클래스 비율 0.9986, 좌표 교란 Acc@10 5.67%. 판정 FAIL {"wilson":false,"improvement":false,"classes":false,"misaligned_drop":false}. 보존 상태 audit/final-20261206/phase/registered-gate4/repeat-recovered/state-1.npz.

등록 Gate 4 tile. 신규 6,000/6,000 update, 3,072,000 표본 노출, Adam 6,000. 마지막 평가 step 6000, 개발 Acc@10 4.60%, 클래스 수 12, 최다 클래스 비율 0.3884, 좌표 교란 Acc@10 4.95%. 판정 FAIL {"wilson":false,"improvement":false,"classes":false,"misaligned_drop":false}. 보존 상태 audit/final-20261206/phase/registered-gate4/tile/state-1.npz.

G4 개발 데이터의 발화·배열·방위를 고정한 초기 Adam 118,656 대조. direct Acc@10 6.22% (2912개) · flat_elevation_direct Acc@10 7.59% (2912개) · direct_at_native_rms Acc@10 6.42% (2912개) · reverberant_at_direct_rms Acc@10 5.80% (2912개) · native_reverberant Acc@10 6.22% (2912개). [마이크 수별 직접음·잔향 대조](phase/registered-gate4/repeat-acoustic/paired-acoustics.json)

동일 파형의 배열 전체 회전 대조 paired. 신규 4000회, Adam 106656, 누적 표본 512000, 독립 MAE 94.30° 및 Acc@10 3.32%.

동일 파형의 배열 전체 회전 대조 unpaired. 신규 4000회, Adam 106656, 누적 표본 512000, 독립 MAE 93.87° 및 Acc@10 4.49%.

4채널 직접음 전환 진단 azimuth-trunk. 신규 1,000/1,000, Adam 119,656, 표본 노출 512,000.

동일 1,000 update의 기준 → azimuth-trunk. 4채널 직접음 Acc@10 5.17 → 16.53%, 4채널 잔향 5.79 → 7.85%. 보존 상태 audit/final-20261206/phase/transition-controls/azimuth-trunk/state.npz.

4채널 직접음 전환 진단 delay-elevation. 신규 1,000/1,000, Adam 119,656, 표본 노출 512,000.

동일 1,000 update의 기준 → delay-elevation. 4채널 직접음 Acc@10 5.17 → 4.96%, 4채널 잔향 5.79 → 4.96%. 보존 상태 audit/final-20261206/phase/transition-controls/delay-elevation/state.npz.

4채널 직접음 전환 진단 ramp-distance-joint. 신규 1,000/1,000, Adam 119,656, 표본 노출 512,000.

동일 1,000 update의 기준 → ramp-distance-joint. 4채널 직접음 Acc@10 5.17 → 4.96%, 4채널 잔향 5.79 → 5.99%. 보존 상태 audit/final-20261206/phase/transition-controls/ramp-distance-joint/state.npz.

4채널 직접음 전환 진단 ramp-distance-routed. 신규 1,000/1,000, Adam 119,656, 표본 노출 512,000.

동일 1,000 update의 기준 → ramp-distance-routed. 4채널 직접음 Acc@10 16.53 → 14.88%, 4채널 잔향 7.85 → 7.44%. 보존 상태 audit/final-20261206/phase/transition-controls/ramp-distance-routed/state.npz.

4채널 직접음 전환 진단 ramp-elevation-joint. 신규 1,000/1,000, Adam 119,656, 표본 노출 512,000.

동일 1,000 update의 기준 → ramp-elevation-joint. 4채널 직접음 Acc@10 5.17 → 5.37%, 4채널 잔향 5.79 → 4.75%. 보존 상태 audit/final-20261206/phase/transition-controls/ramp-elevation-joint/state.npz.

4채널 직접음 전환 진단 ramp-elevation-routed. 신규 1,000/1,000, Adam 119,656, 표본 노출 512,000.

동일 1,000 update의 기준 → ramp-elevation-routed. 4채널 직접음 Acc@10 16.53 → 16.32%, 4채널 잔향 7.85 → 8.26%. 보존 상태 audit/final-20261206/phase/transition-controls/ramp-elevation-routed/state.npz.

4채널 직접음 전환 진단 slower-step. 신규 1,000/1,000, Adam 119,656, 표본 노출 512,000.

동일 1,000 update의 기준 → slower-step. 4채널 직접음 Acc@10 5.17 → 5.58%, 4채널 잔향 5.79 → 3.51%. 보존 상태 audit/final-20261206/phase/transition-controls/slower-step/state.npz.

첫 훈련 microbatch에서 출력 head를 제외한 공유 가중치의 방위·고도 gradient cosine 0.52342, 방위·거리 0.55744. [손실 및 gradient 크기](phase/transition-controls/first-shared-gradients.json)

azimuth-trunk 동일 8채널 direct 개발 장면, 방위는 원 배열 좌표계에 고정. four 8.81% · four_other 9.43% · four_twice 4.40% · four_adjacent_copies 5.24% · eight 6.29% · eight_permuted 5.24% · two_four_views 12.37%. 분모 477, 지표는 음성 frame 강제 방위 Acc@10이다. [채널 중복·순열·독립 4채널 부분집합](phase/channel-count/azimuth-trunk.json)

azimuth-trunk 동일 8채널 room 개발 장면, 방위는 원 배열 좌표계에 고정. four 6.71% · four_other 5.66% · four_twice 4.82% · four_adjacent_copies 5.87% · eight 5.87% · eight_permuted 4.40% · two_four_views 7.97%. 분모 477, 지표는 음성 frame 강제 방위 Acc@10이다. [채널 중복·순열·독립 4채널 부분집합](phase/channel-count/azimuth-trunk.json)

public6m 동일 8채널 direct 개발 장면, 방위는 원 배열 좌표계에 고정. four 75.26% · four_other 74.21% · four_twice 70.65% · four_adjacent_copies 71.07% · eight 95.60% · eight_permuted 93.92% · two_four_views 82.81%. 분모 477, 지표는 음성 frame 강제 방위 Acc@10이다. [채널 중복·순열·독립 4채널 부분집합](phase/channel-count/public6m.json)

public6m 동일 8채널 room 개발 장면, 방위는 원 배열 좌표계에 고정. four 68.34% · four_other 69.81% · four_twice 63.94% · four_adjacent_copies 62.89% · eight 82.39% · eight_permuted 83.86% · two_four_views 76.73%. 분모 477, 지표는 음성 frame 강제 방위 Acc@10이다. [채널 중복·순열·독립 4채널 부분집합](phase/channel-count/public6m.json)

azimuth-trunk direct 첫 4채널의 native 재중심화 후 원래 좌표계 / 부분 배열 좌표계 Acc@10 14.26 / 14.05%. four_twice의 기존 / geometry 위치 / 절대 token 위치 / 두 위치 변경 Acc@10 4.40 / 6.08 / 5.24 / 8.81% · eight의 기존 / geometry 위치 / 절대 token 위치 / 두 위치 변경 Acc@10 6.29 / 5.87 / 5.45 / 7.55%. [동일 조건의 raw logits](phase/channel-positions/azimuth-trunk.json)

azimuth-trunk room 첫 4채널의 native 재중심화 후 원래 좌표계 / 부분 배열 좌표계 Acc@10 9.22 / 9.43%. four_twice의 기존 / geometry 위치 / 절대 token 위치 / 두 위치 변경 Acc@10 4.82 / 5.24 / 5.87 / 6.71% · eight의 기존 / geometry 위치 / 절대 token 위치 / 두 위치 변경 Acc@10 5.87 / 6.08 / 3.98 / 6.08%. [동일 조건의 raw logits](phase/channel-positions/azimuth-trunk.json)

public6m direct 첫 4채널의 native 재중심화 후 원래 좌표계 / 부분 배열 좌표계 Acc@10 74.84 / 74.84%. four_twice의 기존 / geometry 위치 / 절대 token 위치 / 두 위치 변경 Acc@10 70.65 / 4.19 / 2.31 / 78.83% · eight의 기존 / geometry 위치 / 절대 token 위치 / 두 위치 변경 Acc@10 95.60 / 3.77 / 3.35 / 39.41%. [동일 조건의 raw logits](phase/channel-positions/public6m.json)

public6m room 첫 4채널의 native 재중심화 후 원래 좌표계 / 부분 배열 좌표계 Acc@10 67.30 / 66.88%. four_twice의 기존 / geometry 위치 / 절대 token 위치 / 두 위치 변경 Acc@10 63.94 / 3.77 / 4.40 / 68.97% · eight의 기존 / geometry 위치 / 절대 token 위치 / 두 위치 변경 Acc@10 82.39 / 5.45 / 4.61 / 32.70%. [동일 조건의 raw logits](phase/channel-positions/public6m.json)

8채널 native 입력 슬롯을 고정한 all_eight. 신규 2,000/2,000, Adam 121,656, 1,024,000표본. step 0 직접음 8채널 6.29%, 잔향 8채널 5.87%, 잔향 전체 5.73% · step 250 직접음 8채널 6.08%, 잔향 8채널 6.50%, 잔향 전체 5.39% · step 500 직접음 8채널 5.24%, 잔향 8채널 5.87%, 잔향 전체 5.91% · step 1000 직접음 8채널 6.92%, 잔향 8채널 5.45%, 잔향 전체 5.70% · step 1500 직접음 8채널 6.50%, 잔향 8채널 5.03%, 잔향 전체 5.60% · step 2000 직접음 8채널 8.39%, 잔향 8채널 5.87%, 잔향 전체 5.19%. 모델·Adam·sampler audit/final-20261206/phase/eight-training/all_eight/state.npz.

8채널 native 입력 슬롯을 고정한 split_pairs. 신규 2,000/2,000, Adam 121,656, 1,024,000표본. step 0 직접음 8채널 6.29%, 잔향 8채널 5.87%, 잔향 전체 5.73% · step 250 직접음 8채널 5.03%, 잔향 8채널 5.03%, 잔향 전체 5.63% · step 500 직접음 8채널 6.08%, 잔향 8채널 4.61%, 잔향 전체 4.46% · step 1000 직접음 8채널 3.98%, 잔향 8채널 5.66%, 잔향 전체 4.67% · step 1500 직접음 8채널 5.03%, 잔향 8채널 4.40%, 잔향 전체 5.08% · step 2000 직접음 8채널 6.08%, 잔향 8채널 6.71%, 잔향 전체 5.32%. 모델·Adam·sampler audit/final-20261206/phase/eight-training/split_pairs/state.npz.

동일 방·발화·4채널·방위에서 직접음의 거리와 고도만 교차했다. prior_range_and_elevation Acc@10 16.53%, MAE 60.43°, prior_range_native_elevation Acc@10 14.26%, MAE 71.19°, native_range_native_elevation Acc@10 12.60%, MAE 69.96°, native_range_zero_elevation Acc@10 18.60%, MAE 59.89°. [기존 학습 분포 1–3 m와 자연 거리의 대조](phase/source-support.json)

연속 회전 Adam 98,656에서 native 임의 배열로 넘어가며 batch만 128 → 512로 바꾸었다. 신규 4,000회, 표본 2,048,000개, 최초 단일 클래스인 128/512개 훈련 묶음 {"micro128":{"update":3422,"micro":1,"cls":27},"global512":null}. Batch-512의 1,000회에서 batch-128의 4,000회와 source·geometry sampler 동일 True.

Batch-512 step 1,000 개발 MAE 87.99°, Acc@10 4.88%.

Batch-512 step 4,000 개발 MAE 94.15°, Acc@10 4.69%.

미리 정한 batch-512 최종 4,000회의 독립 512개 배열 MAE 89.14°, Acc@10 5.08%. [동일 표본·동일 update 대조](phase/transition-batch512/endpoint.json)

Batch-512 동일 입력 순서에서 paper_lr 한 요인만 변경했다. 신규 4,000/4,000, Adam 102,656, 2,048,000 표본, 첫 단일 출력 {"micro128":{"update":2393,"micro":2,"cls":30},"global512":null}. [모델·Adam·두 sampler](phase/batch512-optimizer/paper_lr/state.npz). 학습 57,303.9 update/h.

paper_lr 고정 종점의 같은 독립 512개 배열 MAE 93.27°, Acc@10 5.47%. [측정](phase/batch512-optimizer/paper_lr/endpoint.json)

Batch-512 동일 입력 순서에서 moments_zero 한 요인만 변경했다. 신규 4,000/4,000, Adam 102,656, 2,048,000 표본, 첫 단일 출력 {"micro128":{"update":579,"micro":1,"cls":17},"global512":{"update":785,"cls":22}}. [모델·Adam·두 sampler](phase/batch512-optimizer/moments_zero/state.npz). 학습 57,242.1 update/h.

moments_zero 고정 종점의 같은 독립 512개 배열 MAE 95.81°, Acc@10 4.30%. [측정](phase/batch512-optimizer/moments_zero/endpoint.json)

동일 파형·거리·샘플 순서에서 첫 마이크의 방위를 10° 단위로 정해 배열과 방위 label을 같은 좌표계로 회전했다. Adam 122,656, 신규 4,000회. 모델·optimizer·sampler는 [state.npz](phase/array-frame/state.npz)에 보존했다. 204,558.8 update/h, 남은 0회.

배열 좌표계 학습의 개발 MAE 54.88°, Acc@10 20.70%, 사전에 고정한 종점에서 원래 좌표계로 환산한 독립 512개 MAE 54.11°, Acc@10 23.63%. [동일 예산 좌표계 대조](phase/array-frame/endpoint.json)

새 방의 동일 파형에서 경로별 원래/국소 좌표계를 교차했다. world/world/room 5.53%, world/world/direct 7.42%, world/local/room 5.56%, world/local/direct 8.24%, local/world/room 5.80%, local/world/direct 7.01%, local/local/room 5.70%, local/local/direct 7.59%. 모든 방위는 세계 좌표계로 복원해 평가했다. [채널 수별 결과](phase/array-frame/rooms.json)

동일 direct 개발 파형에서 GCC-PHAT 지연과 실제 마이크 간격으로 구한 4–8채널 방위 Acc@10은 4채널 81.20%, 5채널 91.19%, 6채널 95.31%, 7채널 96.10%, 8채널 96.23%였다. 3채널은 평면 법선 부호가 정해지지 않아, 두 해 중 정답에 가까운 것을 택하는 oracle 상한만 81.48%로 표시했다. [채널 수·배열 conditioning별 수치](phase/array-frame/physical-development.json)

동일 room 개발 파형에서 GCC-PHAT 지연과 실제 마이크 간격으로 구한 4–8채널 방위 Acc@10은 4채널 50.83%, 5채널 56.35%, 6채널 67.14%, 7채널 71.46%, 8채널 70.23%였다. 3채널은 평면 법선 부호가 정해지지 않아, 두 해 중 정답에 가까운 것을 택하는 oracle 상한만 48.97%로 표시했다. [채널 수·배열 conditioning별 수치](phase/array-frame/physical-development.json)

해당 물리 대조는 채널 수별 분모·적중·MAE가 저장됐다. 부가 frame별 JSON 저장은 NumPy 정수 직렬화에서 중단돼 재개 코드를 수정했다. 이미 저장한 집계를 다시 실행하지 않았다.

첫 128표본의 공유 가중치 gradient L2는 방위·고도·거리 순서로 10.16 / 149.15 / 81.58였다. 발화 121개의 세 CE는 3.26 / 48.00 / 27.51였고, 거리 CE는 1–3 m에서 1.39, 그 밖에서 45.28였다. [거리 구간별 손실](phase/transition-controls/first-label-groups.json)

## PhaseCoder Gemma

Appendix C 표 4와 대조한 다섯 구간은 0–2,000 T1, 2,000–3,500 T1+T3, 3,500–5,000 T1+T2+T3, 5,000–8,000 전체, 8,000–11,000 전체 비중 조정이다. 188개 공간 토큰을 음향 토큰 앞에 배치하고 답변 토큰에 CE를 적용했다. Projector는 256→2048→2048 GELU MLP, LoRA는 rank 8·α 16·dropout 0.1, effective batch는 8이다. [논문 본문과 부록](../../.artifacts/docs/phasecoder-pmlr.pdf) · [데이터의 차이](gemma-data.json) · [160 ms 토큰 정렬 대조](gemma-alignment.json)

원본 mono와 8채널 RIR 공간 토큰을 정렬한 T1-first 재구성 경로에서 1021 update를 커밋했다. 첫·마지막 10 update의 훈련 CE는 0.4165 → 0.1543다. 기존 mixed-task Adam 133은 별도 보존했다.

동일 T1 표본의 재노출을 포함한 누적 8,168개, 고유 질문 2,479개, 저장 Adam 1,021, 마지막 learning rate 1.96e-05.

Step 896의 LoRA 및 projector 실제 파라미터 L2 변화 0.019362 / 0.013247, clipping 전 gradient L2 1.438978 / 27.254246.

동일 개발 4장면 원방향의 8개 발화에서 각 화자 단독 구간에 완전히 들어가는 250 ms 창의 공개 6M 최빈값과 Gemma 자유생성 값을 같은 정답 격자에서 비교했다. azimuth_degrees 6/8 → 5/8 (encoder 최빈 동률 1), elevation_degrees 7/8 → 4/8 (encoder 최빈 동률 0), distance_meters 0/8 → 2/8 (encoder 최빈 동률 2). [발화별 정답·부재·동률](gemma-native-fields.json)

1 / train T1, 동일 renderer 대조 False. CE 0.4566, 정답·대조 log-p -0.4592 / -0.4587, margin -0.00053, teacher-forced pair 0/4, 자유 생성 0/0.

1 / val T1, 동일 renderer 대조 False. CE 0.6229, 정답·대조 log-p -0.6123 / -0.6180, margin 0.00575, teacher-forced pair 1/4, 자유 생성 0/0.

8 / train T1, 동일 renderer 대조 False. CE 0.3102, 정답·대조 log-p -0.3083 / -0.3057, margin -0.00261, teacher-forced pair 0/4, 자유 생성 0/0.

8 / val T1, 동일 renderer 대조 False. CE 0.3210, 정답·대조 log-p -0.3250 / -0.3283, margin 0.00325, teacher-forced pair 0/4, 자유 생성 0/0.

32 / train T1, 동일 renderer 대조 True. CE 0.2980, 정답·대조 log-p -0.2969 / -0.2963, margin -0.00066, teacher-forced pair 0/4, 자유 생성 0/4.

32 / val T1, 동일 renderer 대조 True. CE 0.2765, 정답·대조 log-p -0.2767 / -0.2770, margin 0.00030, teacher-forced pair 0/4, 자유 생성 0/4.

128 / train T1, 동일 renderer 대조 True. CE 0.2699, 정답·대조 log-p -0.2699 / -0.2702, margin 0.00035, teacher-forced pair 0/4, 자유 생성 0/4.

128 / val T1, 동일 renderer 대조 True. CE 0.2741, 정답·대조 log-p -0.2776 / -0.2776, margin -0.00005, teacher-forced pair 0/4, 자유 생성 0/4.

256 / train T1, 동일 renderer 대조 True. CE 0.2719, 정답·대조 log-p -0.2618 / -0.3157, margin 0.05391, teacher-forced pair 4/4, 자유 생성 2/4.

256 / val T1, 동일 renderer 대조 True. CE 0.2801, 정답·대조 log-p -0.2733 / -0.2957, margin 0.02238, teacher-forced pair 2/4, 자유 생성 1/4.

384 / train T1, 동일 renderer 대조 True. CE 0.2296, 정답·대조 log-p -0.2197 / -0.3580, margin 0.13830, teacher-forced pair 4/4, 자유 생성 3/4.

384 / val T1, 동일 renderer 대조 True. CE 0.2366, 정답·대조 log-p -0.2389 / -0.3260, margin 0.08706, teacher-forced pair 4/4, 자유 생성 4/4.

512 / train T1, 동일 renderer 대조 True. CE 0.1707, 정답·대조 log-p -0.1801 / -0.3551, margin 0.17498, teacher-forced pair 4/4, 자유 생성 2/4.

512 / val T1, 동일 renderer 대조 True. CE 0.2453, 정답·대조 log-p -0.2293 / -0.3527, margin 0.12334, teacher-forced pair 4/4, 자유 생성 3/4.

640 / train T1, 동일 renderer 대조 True. CE 0.1582, 정답·대조 log-p -0.1579 / -0.3927, margin 0.23481, teacher-forced pair 4/4, 자유 생성 4/4.

640 / val T1, 동일 renderer 대조 True. CE 0.1781, 정답·대조 log-p -0.1719 / -0.4565, margin 0.28462, teacher-forced pair 4/4, 자유 생성 4/4.

768 / train T1, 동일 renderer 대조 True. CE 0.1362, 정답·대조 log-p -0.1449 / -0.3954, margin 0.25053, teacher-forced pair 4/4, 자유 생성 4/4.

768 / val T1, 동일 renderer 대조 True. CE 0.1807, 정답·대조 log-p -0.1877 / -0.4969, margin 0.30920, teacher-forced pair 4/4, 자유 생성 4/4.

896 / train T1, 동일 renderer 대조 True. CE 0.1253, 정답·대조 log-p -0.1285 / -0.3748, margin 0.24632, teacher-forced pair 4/4, 자유 생성 4/4.

896 / val T1, 동일 renderer 대조 True. CE 0.1787, 정답·대조 log-p -0.1759 / -0.4799, margin 0.30393, teacher-forced pair 4/4, 자유 생성 4/4.

1021 / train T1, 동일 renderer 대조 True. CE 0.1142, 정답·대조 log-p -0.1278 / -0.3667, margin 0.23893, teacher-forced pair 4/4, 자유 생성 4/4.

1021 / val T1, 동일 renderer 대조 True. CE 0.1750, 정답·대조 log-p -0.1775 / -0.4768, margin 0.29939, teacher-forced pair 4/4, 자유 생성 4/4.

T1 train 2,500개 장면의 원래 6M 출력. 단일 발화 구간의 대상 4,806개, 250 ms 창 343,575개에서 방위 출력률 92.38%, 무출력 포함 Acc@10 76.66%. 각 발화의 최빈 방위가 유일하고 정답 ±10°인 비율 94.84%. 거리 정답 bin에 맞은 창은 13.80%였다. [전체 T1 readout](gemma-cohort.json)

T1 val 32개 장면의 원래 6M 출력. 단일 발화 구간의 대상 61개, 250 ms 창 2,216개에서 방위 출력률 93.55%, 무출력 포함 Acc@10 77.84%. 각 발화의 최빈 방위가 유일하고 정답 ±10°인 비율 91.80%. 거리 정답 bin에 맞은 창은 12.64%였다. [전체 T1 readout](gemma-cohort.json)

Step 1021의 train 자유 생성에서 양방향 정답 선호는 4/4쌍, 위치 필드 전체가 정확히 일치한 답변은 0/8개였다. 필드별 정확 일치 개수와 분모는 {"azimuth_degrees":[13,16],"elevation_degrees":[5,16],"distance_meters":[3,16]}다.

최종 T1 train 위치가 달라지는 정답 토큰만의 방향 대조 margin 4.24542 nats/token. 원래 답 대 반대 답 선호 log-p 차이는 정상 0.24804, 다른 방향 -0.22982, zero spatial 0.01067, 시간 shuffle 0.18613다.

Step 1021의 val 자유 생성에서 양방향 정답 선호는 4/4쌍, 위치 필드 전체가 정확히 일치한 답변은 0/8개였다. 필드별 정확 일치 개수와 분모는 {"azimuth_degrees":[11,16],"elevation_degrees":[6,16],"distance_meters":[2,16]}다.

최종 T1 val 위치가 달라지는 정답 토큰만의 방향 대조 margin 4.41841 nats/token. 원래 답 대 반대 답 선호 log-p 차이는 정상 0.35611, 다른 방향 -0.24267, zero spatial 0.00420, 시간 shuffle 0.24298다.

T1-only step 1,021의 train 자유 생성. 발화 순서로 대응시킨 방위·고도 MAE 2.14° / 9.29°, 거리 MAE 0.96 m. 유효 방위 출력 14/14, 정답 방향을 뒤집었을 때 생성 방위 변화량의 평균 절대오차는 4.29° (7 화자쌍)다. 원문의 거리 문자열 단위는 decimeter다. [생성 필드와 분모](gemma-field-errors.json)

T1-only step 1,021의 val 자유 생성. 발화 순서로 대응시킨 방위·고도 MAE 4.38° / 8.75°, 거리 MAE 0.80 m. 유효 방위 출력 16/16, 정답 방향을 뒤집었을 때 생성 방위 변화량의 평균 절대오차는 1.25° (8 화자쌍)다. 원문의 거리 문자열 단위는 decimeter다. [생성 필드와 분모](gemma-field-errors.json)

tasks-1021의 개발 T1–T4 결과. T1 teacher-forced 4/4, 자유 생성 4/4 · T2 teacher-forced 0/4, 자유 생성 0/4 · T3 teacher-forced 4/4, 자유 생성 2/4 · T4 teacher-forced 1/4, 자유 생성 0/4

학습 schedule의 T1 첫 단계는 2,000 update, 전체는 11,000 update다. 원저자의 SFT 데이터가 미공개이며 재구성 데이터의 마지막 단계 T4 고유 표본은 3,000/5,000개다.

로컬 T1-first 1,021/2,000, 전체 계획 1,021/11,000. 검증된 논문 전체 SFT는 미완료이며 독립 24 metric cell 신규 완료는 0이다. 혼합 과제 Adam 133의 기존 G3 0/8과 현 T1 학습 결과를 분리했다.

## 후속 benchmark

**DiCoW.** B target ['sdm_MTG_32346_sc_plaza_0-159', '3'], 실제 partner ['sdm_MTG_32000_sc_meetup_0-0', '0']. Raw token 동일 False, segment 55 → 56, session 채점 {"errors":303,"length":1360,"insertions":57,"deletions":130,"substitutions":116,"cut_id":"sdm_MTG_32346_sc_plaza_0-159","ref_sha256":"bc36ef4a43ce7478ee4f9136bdc0676ccd523837206a2cc32fc563c679d2b318","hyp_sha256":"e5d92cd3b818a915b0c70cab4648fb5b74510c7695544dd344557a950976e069"} → {"errors":302,"length":1360,"insertions":55,"deletions":130,"substitutions":117}. 논문 당시 batch 구성의 동등성은 INCONCLUSIVE다.

attention_mask의 B target 단독/paired shape [1, 36000] / [1, 39000], 전체 텐서 동일 False.

stno_mask의 B target 단독/paired shape [1, 4, 18000] / [1, 4, 19500], 전체 텐서 동일 False.

input_features의 B target 단독/paired shape [1, 128, 36000] / [1, 128, 39000], 전체 텐서 동일 False.

B 최초 변경 raw token 인덱스 260, EOS까지 동일 False, 최초 변경 segment 인덱스 21, 최종 transcript 동일 False. [토큰·경계·전사·채점](dicow/comparison.json)

**SPATEX variable 10ch_unmatch-0.** 단독 / batch 8 / 단독에 batch 8 STFT 주입 / batch 8에 단독 STFT 주입의 dITD는 0.0000 / 0.0000 / 0.0000 / 0.0000 µs다. 동일 STFT에서 최대 차이는 {"stft":0.0,"encoder":0.0,"wave":0.0024317800998687744}와 {"stft":0.0,"encoder":0.0,"wave":0.002431649249047041}다.

**SPATEX variable 10ch_unmatch-1.** 단독 / batch 8 / 단독에 batch 8 STFT 주입 / batch 8에 단독 STFT 주입의 dITD는 2.7778 / 5.5556 / 2.7778 / 5.5556 µs다. 동일 STFT에서 최대 차이는 {"stft":0.0,"encoder":0.0,"wave":0.0026595070958137512}와 {"stft":0.0,"encoder":0.0,"wave":0.0026590917259454727}다.

**SPATEX variable 9ch_unmatch-0.** 단독 / batch 8 / 단독에 batch 8 STFT 주입 / batch 8에 단독 STFT 주입의 dITD는 41.6667 / 45.1389 / 41.6667 / 45.1389 µs다. 동일 STFT에서 최대 차이는 {"stft":0.0,"encoder":0.0,"wave":0.0013160771923139691}와 {"stft":0.0,"encoder":0.0,"wave":0.0013160965172573924}다.

원래 dITD가 달랐던 2개 장면 중 0개는 두 방향 교차 주입 모두에서 dITD가 STFT 제공 쪽을 따랐다. 논문 당시 실행 명령은 미확보다.

9채널 장면에서 동일 입력에 대한 최초의 모듈 출력 차이는 geom_embedding.net.0#0에 있었고, 화자 branch에서도 spk_encoder.fc가 달랐다. B1의 decoder 출력을 B8에 이식한 뒤에도 복원 파형 최대 차이는 0.00131609, dITD는 45.1389 µs였다. [후단별 대조](stft-downstream.json)

동일 장면의 B1 → B8 이식. single 파형 최대 차이 0.00000000, dITD 41.6667 µs, same_analysis 파형 최대 차이 0.00131608, dITD 45.1389 µs, same_inverse_input 파형 최대 차이 0.00131609, dITD 45.1389 µs, same_inverse_output 파형 최대 차이 0.00000000, dITD 41.6667 µs, same_inverse_and_std 파형 최대 차이 0.00000000, dITD 41.6667 µs. 동일 복소 스펙트럼에서 raw iSTFT 출력 최대 차이는 0.011654986였다. [역변환 대조](stft-inverse.json)

동일 복소 입력 repeat_batch_native_stride. 프레임별 inverse FFT·overlap-add·native iSTFT의 B1 대비 최대 차이 0.005846471 / 0.005846471 / 0.011654986, dITD 45.1389 µs. [역변환 분해](stft-fft.json)

동일 복소 입력 zeros_after_target_native_stride. 프레임별 inverse FFT·overlap-add·native iSTFT의 B1 대비 최대 차이 0.005846471 / 0.005846471 / 0.011654986, dITD 45.1389 µs. [역변환 분해](stft-fft.json)

동일 복소 입력 repeat_batch_contiguous. 프레임별 inverse FFT·overlap-add·native iSTFT의 B1 대비 최대 차이 0.005846471 / 0.005846471 / 0.011654986, dITD 45.1389 µs. [역변환 분해](stft-fft.json)

짝수 길이의 C2R 변환에서 DC와 Nyquist의 허수부는 0이어야 한다. NVIDIA는 이 전제를 위반한 입력의 결과를 미정의로 명시한다. [cuFFT 입력 형식](https://docs.nvidia.com/cuda/archive/12.1.1/pdf/CUFFT_Library.pdf#page=12)

9ch_unmatch 장면 0에서 decoder 출력의 DC·Nyquist 허수부를 각각 0으로 두는 진단 수정을 검증했다. 동일 복소 입력 B1/B8의 프레임별 역 FFT 최대 차이는 원본 0.00584647, DC만 0.00284240, Nyquist만 0.00306633, 둘 다 0.00000095였다. 전체 파형 경로 dITD는 원래 B1/B8 41.6667 / 45.1389 µs, 수정 후 41.6667 / 41.6667 µs였다. 두 장면에 대한 인과 진단이며 논문 규모 평가 명령과 Strict 판정은 그대로다. [두 자기켤레 주파수 bin 대조](stft-edges.json)

10ch_unmatch 장면 1에서 decoder 출력의 DC·Nyquist 허수부를 각각 0으로 두는 진단 수정을 검증했다. 동일 복소 입력 B1/B8의 프레임별 역 FFT 최대 차이는 원본 0.01173748, DC만 0.00410604, Nyquist만 0.00936317, 둘 다 0.00000143였다. 전체 파형 경로 dITD는 원래 B1/B8 2.7778 / 5.5556 µs, 수정 후 2.7778 / 2.7778 µs였다. 두 장면에 대한 인과 진단이며 논문 규모 평가 명령과 Strict 판정은 그대로다. [두 자기켤레 주파수 bin 대조](stft-edges.json)

**Nemotron.** 최초 모듈 출력 차이 {"call":12,"name":"encoder.layers.0.ffn.net.1","module":"GELU","inputs_equal":true}, 입력 feature 일치 True, 초기 상태 일치 True, 원본 16개 posterior 일치 {"A":16,"B":16}. 원본 CUDA 24조건에는 승인된 24GB 이상 GPU가 필요하다.

0.32초 실제 경로의 최초 관측 경계에서 입력·출력 수치 차이 {"inputs":{"total":131072,"changed":0,"maximum":0.0,"mean":0.0},"output":{"total":131072,"changed":1605,"maximum":1.52587890625e-05,"mean":1.521667059023457e-08}}. 각 설치의 최초 posterior 16개를 과거 전체 실행과 대조한 후 측정했다. [모듈별 비교 및 수치](nemo/comparison.json)

0.32초 경로 모듈의 (관측, 출력이 달라진 수)는 GELU (31, 31), normalization (64, 61), attention (31, 30), residual_named (0, 0). 단독 residual 모듈은 trace에 없고, 첫 차이보다 뒤의 normalization과 attention 전파는 모듈별로 기록했다.

두 설치의 실제 TransformerBlock forward에서 norm2 입력은 attention residual의 합이고 블록 반환값은 FFN residual의 합이었다. attention 합이 달라진 블록 30/31, 최초 encoder.layers.1, 두 피연산자가 같은데 합이 달라진 블록 0, ffn 합이 달라진 블록 31/31, 최초 encoder.layers.0, 두 피연산자가 같은데 합이 달라진 블록 0. [실제 피연산자·합 대조](nemo/residual-bounds.json)

실제 0.32초 청크의 GELU 131,072개 중 1,605개가 달랐다. 보존된 bfloat16의 입력·A출력·B출력 조합과 대응되지 않은 차이는 0개였다.

실제 0.32초에서 관측된 GELU 입력·출력 7종만 A에서 B 값으로 교체한 all 대조. A 보존 posterior와 0/16, B와 0/16 녹음이 완전히 같았다. B와 다른 posterior 원소는 2014/3,072, 최대 절대 차이는 0.005371094였다. [치환·posterior](nemo/intervention/all/outcome.json)

실제 0.32초에서 관측된 GELU 입력·출력 7종만 A에서 B 값으로 교체한 first 대조. A 보존 posterior와 3/16, B와 0/16 녹음이 완전히 같았다. B와 다른 posterior 원소는 2240/3,072, 최대 절대 차이는 0.017578125였다. [치환·posterior](nemo/intervention/first/outcome.json)

첫 GELU를 B와 일치시킨 뒤 최초 남은 차이는 encoder.layers.0.ffn.net.3 Linear (call 14)였다. 실제 입력 차이 0개, weight 동일 True, bias 동일 True, 출력 차이 11627/32768개, 최대 0.12500000. [두 번째 경계](nemo/linear/comparison.json)

**Dixtral.** 새 raw-token 대조 미완료. 읽기 전용 NTFS를 확인하지 못한 동안 원본 GPU 실행을 보류했다. QA·요약 신규 공식 자산은 미확보다.

**DiariZen.** 신규 4개, 총 17/20개. S_R004S03C01, L_R003S01C02, S_R004S04C01, M_R003S04C01

S_R004S03C01. Segmentation argmax 불일치 0, embedding 기존 비교 0, 활성 clustering 배정 차이 0, RTTM 동일 True, DER A/B 4.819413598562656 / 4.819413598562656%.

L_R003S01C02. Segmentation argmax 불일치 0, embedding 기존 비교 0, 활성 clustering 배정 차이 0, RTTM 동일 True, DER A/B 12.786481503027932 / 12.786481503027932%.

S_R004S04C01. Segmentation argmax 불일치 0, embedding 기존 비교 0, 활성 clustering 배정 차이 0, RTTM 동일 True, DER A/B 5.743228942183364 / 5.743228942183364%.

M_R003S04C01. Segmentation argmax 불일치 0, embedding 기존 비교 0, 활성 clustering 배정 차이 0, RTTM 동일 True, DER A/B 17.234758656820972 / 17.234758656820972%.

전체 20회 측정이 끝나지 않아 2화자·4화자 overlap 전체 불일치의 최초 발생 단계를 확정할 수 없다.

이번 동일 PCM의 PyTorch A/B 실험은 4화자 overlap checkpoint 대상이다. 2화자 checkpoint에는 SoX 렌더가 달라진 선택 회의의 기존 powerset·embedding·VBx 대조가 있다. 전체 A/B의 원인 판정에는 당시 mono 입력과 변환 기록이 필요하다. [2화자 입력 대조](../../evidence/inputs/diarizen-sox-powerset.json) · [4화자 실행 조건](../diarizen-v2-followup/full-meeting/preregistration.json)

**Community-1.** 신규 32개 녹음에서 segmentation·embedding을 고정하고 8월판 cluster renumbering을 적용했다. 전체 기준 0.307953%p가 새로 설명됐고, 이전 확인분 0.006588%p를 포함한 잔여 차이는 0.255188%p다. 처음 22.8%를 기재한 2025-08-14 카드에서 당시 실행 pipeline commit은 특정되지 않는다.

같은 release의 저장 GPU 결과와 CPU 대조 사이의 신규 측정 기여는 -0.000047%p다. 재번호화와 이 실행 경로 차이를 각각 반영한 뒤 남은 전체 차이는 0.255235%p다.

저장된 두 판의 출력에서 오류 구성 요소가 달라진 236개 녹음 중 235개는 UEM 안에서 순간별 발화 화자 수가 끝까지 같았다. 이 녹음들에서 바뀐 오류는 혼동 203.7400초였다. 전체 차이 녹음 중 8월판의 고유 화자 수가 증가한 경우 62개, 감소한 경우 0개다. [기존 예측의 구간 비교](community-segment-changes.json)

정답을 쓰지 않고 두 판의 동시 발화 시간이 최대가 되도록 화자를 일대일 대응했다. 바뀐 236개 모두에서 양의 중첩을 가진 최적 대응은 유일했다. 화자 할당이 달라진 858.184초 중 대응되지 않은 8월 화자가 활성인 시간은 122.990초였다. 대응되지 않은 새 출력 화자 없이도 재번호화만으로 같은 장치의 8월 오류와 일치한 신규 대조는 28개였다. 구간 시간과 DER 기여는 별도 집계다. [출력 화자별 대조](community-track-changes.json)

신규 대조 중 전체 turn까지 비교한 16개에서 화자 이름을 일대일 대응한 후 8월판의 turn이 전부 같은 녹음은 16개였다.

02631의 false alarm은 release GPU 13.567349초, release CPU 13.584224초, 8월 CPU 13.584224초였다.

UEM 안의 순간 화자 수까지 달랐던 02631에서 release clustering에 8월 재번호화를 적용했을 때 8월판과 화자 대응 후 전사 구간 동일 True. 총 오류 차이 0.995625초, 8월판 대비 잔여 0.000000초. [동일 녹음 대조](community/02631.json)

**LS-EEND.** 신규 당시 checkpoint·scorer·회의별 출력 근거 미확보. AMI 전체 재실행과 판정 변경은 없었다.

**PhaseCoder 6M.** LOCATA T1+2 dev/eval 합산에서 음성 522 frame 중 74개에 방향이 있었다. Pooled coverage 14.1762%, 조건부 MAE 5.3034°, 조건부 Acc@10 86.4865%, 전체 음성 Acc@10 12.2605%다. dev/eval 동등 가중 방식에서는 각각 12.1958%, 3.8166°, 92.5877%, 11.1875%다. 공식 recording·mask·분모는 미확보다.

## 실제 자원 사용

Dixtral의 원본 마운트를 처음 확인한 GPU queue 시각은 2026-12-06T22:46:57+09:00였다. 단독 읽기 전용 마운트 대기 루프에서 별도로 계측된 시간은 5,758.5초다. 계측기 도입 이전·다른 모델 실행 중의 마운트 미가용 시간은 이 수치에서 제외했다.

배정 시간은 분, 측정 시간은 초다. admission은 자원 보호기 제출 후 모델 진입까지의 시간이다. 다른 모델을 기다린 직렬 대기 시간은 학습에서 제외했다.

|대상|배정 분|자원·admission 대기 초|초기화 초|훈련 초|inference 초|평가 초|추론·평가 미분리 초|저장 초|자식 실행 초|update|보호중단/OOM|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|SPATEX fixed-4|240|752.7|250.8|12,841.9|306.4|1.2|591.5|222.4|14,379.0|1,764|1/0|
|PhaseCoder 1.5M|210|1,097.9|132.5|6,203.8|0.0|0.0|97.7|24.2|7,299.4|137,000|0/0|
|PhaseCoder Gemma|180|40.8|21.0|9,278.4|509.6|0.0|535.0|221.8|10,607.7|1,021|0/0|
|DiCoW|15|668.8|13.6|0.0|38.5|0.9|0.0|0.0|207.7|0|0/0|
|SPATEX variable|20|839.4|1.3|0.0|54.3|0.6|0.7|0.0|84.3|0|0/0|
|Nemotron|25|850.1|73.7|0.0|8.9|0.0|10.0|0.0|120.2|0|1/0|
|Dixtral|20|0.0|0.0|0.0|0.0|0.0|0.0|0.0|0.0|0|0/0|
|DiariZen CPU|CPU|23,498.1|91.4|0.0|17,937.8|10.1|0.0|0.0|18,097.6|0|6/0|
|Community-1 CPU|CPU|80.1|0.0|0.0|732.0|0.5|349.3|0.0|1,113.4|0|0/0|
|SPATEX 개발 CPU|CPU|506.3|0.0|0.0|8,275.9|0.2|3,225.4|0.0|11,688.1|0|2/0|

핵심 세 구성요소의 배정은 630분, 측정 자식 실행은 538.1분, optimizer에 사용한 학습은 472.1분이다. PhaseCoder의 여러 분기 update 합은 자원 집계에서만 사용했다.

PhaseCoder 1.5M의 210분 배정 중 실제 자식 실행은 121.7분이었다. optimizer 대조는 정해진 4,000회에서 종료했고 등록 Gate 4는 시험한 모든 경로에서 실패했다. 700,000회 공식 훈련으로 넘어가지 않았다. SPATEX와 Gemma의 실제 자식 실행은 각각 239.7분, 176.8분이었다.

|worker|배정 분|자원 보호 대기 초|admission 초|자식 실행 초|훈련 초|신규 update|중단 / OOM|중단 후 재개 대기 초|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|spx6|240|585.2|167.5|14,379.0|12,841.9|1,764|1 / 0|776.2|
|spgate6|0|0.0|0.0|0.0|0.0|0|0 / 0|0.0|
|phase6|210|0.0|40.8|1,020.5|600.4|40,000|0 / 0|0.0|
|pfix6|0|0.0|20.4|556.3|415.3|28,000|0 / 0|0.0|
|pgate6|0|0.0|20.4|1,805.9|1,767.0|22,000|0 / 0|0.0|
|prot6|0|628.0|388.3|3,916.6|3,421.1|47,000|0 / 0|0.0|
|gemma6|180|0.0|40.8|10,607.7|9,278.4|1,021|0 / 0|0.0|
|tail6|15|628.0|40.8|207.7|0.0|0|0 / 0|0.0|
|stft6|20|737.1|102.2|84.3|0.0|0|0 / 0|0.0|
|nemo6|25|748.0|102.1|120.2|0.0|0|1 / 0|174.3|
|dix6|20|0.0|0.0|0.0|0.0|0|0 / 0|0.0|
|c1|CPU|20,585.8|2,912.3|18,097.6|0.0|0|6 / 0|2,969.5|
|c2|CPU|0.0|80.1|1,113.4|0.0|0|0 / 0|0.0|
|fixed-shared-objective|CPU|0.0|506.3|11,688.1|0.0|0|2 / 0|10,387.1|

보호기 자체와 별개로 GPU 배정 프로세스의 import 오류를 고쳐 22:53:45–22:55:12에 재시작했다. DiariZen의 CPU 인계 프로세스도 누락된 import를 고쳐 00:28:55–00:29:56에 재시작했다. 해당 프로세스의 중단 시간은 optimizer 실행 시간에서 제외했다.

단위는 초다. 최초 four 단계는 모델 진입·checkpoint 파일 시각으로 추정했다. 후속 단계의 CUDA forward와 저장은 개별 타이머로 측정했다. 별도 타이머가 없었던 구간은 합산 또는 미분리 열에 남겼다.

DiCoW 첫 시도는 Python 데이터 로더의 UNIX 소켓 경로 길이 제한으로 종료됐다. 짧은 임시 소켓 경로로 재개한 시도의 초기화·추론만 분리 계측했고, 첫 시도 실행 시간은 종료 포함 미분리에 남겼다.

|worker|초기화|훈련|inference|평가|inference·채점 통합|훈련 진단|checkpoint|종료 포함 미분리|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|spx6|250.8|12,841.9|306.4|1.2|591.5|0.0|222.4|56.8|
|fixed-shared-objective|0.0|0.0|8,275.9|0.2|3,225.4|0.0|0.0|186.5|
|phase6|6.6|600.4|0.0|0.0|17.4|316.3|6.0|73.8|
|pfix6|9.7|415.3|0.0|0.0|4.7|94.5|4.1|27.9|
|pgate6|16.5|1,767.0|0.0|0.0|11.5|0.0|3.1|7.9|
|prot6|99.6|3,421.1|0.0|0.0|64.2|143.5|10.9|177.2|
|gemma6|21.0|9,278.4|509.6|0.0|535.0|0.0|221.8|41.9|
|c2|0.0|0.0|732.0|0.5|349.3|0.0|0.0|31.7|
|stft6|1.3|0.0|54.3|0.6|0.7|0.0|0.0|27.4|
|c1|91.4|0.0|17,937.8|10.1|0.0|0.0|0.0|58.3|
|tail6|13.6|0.0|38.5|0.9|0.0|0.0|0.0|154.7|
|nemo6|73.7|0.0|8.9|0.0|10.0|0.0|0.0|27.6|
|spgate6|0.0|0.0|0.0|0.0|0.0|0.0|0.0|0.0|
|dix6|0.0|0.0|0.0|0.0|0.0|0.0|0.0|0.0|

훈련 장면 준비 CPU corrected 21.7초. 이 시간과 optimizer 학습 시간을 분리했다.

훈련 장면 준비 CPU paired 21.7초. 이 시간과 optimizer 학습 시간을 분리했다.

훈련 장면 준비 CPU single 21.4초. 이 시간과 optimizer 학습 시간을 분리했다.

훈련 장면 준비 CPU bearing-swap/corrected 14.6초. 이 시간과 optimizer 학습 시간을 분리했다.

훈련 장면 준비 CPU bearing-swap/paired 14.5초. 이 시간과 optimizer 학습 시간을 분리했다.

훈련 장면 준비 CPU bearing-swap/single 13.9초. 이 시간과 optimizer 학습 시간을 분리했다.

저장된 tensor·전사·점수만 읽은 별도 CPU 분석 중 타이머가 있는 구간은 SPATEX fixed-4 0.00초, Gemma 0.63초, Community-1 0.08초였다. GPU 자식 시간과 분리했다.

DiariZen 실행 중 파일시스템 여유 공간이 43.50 GB 아래로 순간 하락해 보호기가 중단한 시각·실측값은 00:48:52 43.496 GB, 03:10:09 43.494 GB, 03:10:39 43.456 GB, 03:11:51 43.437 GB, 04:00:09 43.495 GB. 복구 시 재개 가능한 segmentation·embedding 배치를 보존했다. native 배열 직렬화가 앞선 동일 설치의 저장본과 바이트 단위로 일치하면 경로로 연결하고, 활동 배열도 쓰기 완료 후 무손실 저장했다. [재개 시 저장 경로](diarizen_capture.py). DiariZen inference에는 native 경로의 캐시 복원시간이 포함된다.

DiariZen의 46 GiB 입장을 위해 영구본과 바이트가 같은 입력 RAM 캐시 11.287 GB의 논리 경로를 영구본으로 임시 연결했다. 마감 복원 영수증 True. 디스크의 입력·이전 모델 체크포인트는 보존했다.

시스템 Snap 갱신 후 디스크 여유가 축소됐다. 43.50 GB 기준을 유지하면서 기존 패키지 바이트코드 백업 237.7 MB 및 재생성 가능한 빌드 캐시 267.5 MB를 무손실 재포장했다. 공개 wheel 캐시 200.3 MB의 대체 원본 URL과 SHA-256은 [installer-cache.jsonl](installer-cache.jsonl)에 보존했다. bytecode 복구 명령은 `python3 -IB audit/final-20261206/bytecode_backups.py restore NAME`이다.

로컬 설치 ELF 파일의 연속 영 블록을 sparse extent로 표현해 165.6 MB를 확보했다. 파일 내용과 개별 inode는 유지했다.

프로젝트 훈련 캐시·설치용 아카이브의 영 블록에서 1.6 MB를 추가 확보했다. 이 저장소의 설치 캐시·빌드 scratch·바이트코드 manifest의 원본 경로와 영구 무손실 백업을 보존해 192.9 MB를 확보했다. 재부팅 뒤 설치 캐시 복원은 `python3 -IB audit/final-20261206/installer_storage.py hydrate`다.

Nemotron 수치 대조에서 재생성된 Python 설치 캐시 3,417개를 기존 저장소 도구로 무손실 보존해 65.5 MB를 확보했다. 복원은 `python3 -IB audit/final-20261206/bytecode_recent.py restore`다.

이번 실행의 PhaseCoder 진단 곡선 255개는 원문 바이트 그대로 [zstd 저장소](phase-trace-storage)에 보존했다. 재부팅 뒤 원래 경로 복원은 `python3 -IB audit/final-20261206/phase_trace_storage.py hydrate`다. 개발 입력의 연속된 영 블록을 sparse extent로 바꿔 디스크 블록만 20,291,584바이트 줄였다.

신규 DiariZen side의 중간 배열 1836개는 [무손실 저장소](diarizen-storage)에 보존했다. 재부팅 후 `.artifacts/env/community/bin/python -IB audit/final-20261206/c1_storage.py hydrate`로 원래 경로에서 읽는다.

## 재개 지점

저장소 루트에서 python3 audit/final-20261206/resume.py JOB --minutes 30 으로 해당 worker를 재개한다. 30분은 별도 승인된 다음 창에 사용할 예시다. 보호기는 메모리·디스크·CUDA 점유를 재확인한다.

spx6 / single. .artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision/single/levels/checkpoint.pt, levels Adam 3400, optimizer·scheduler·scaler·RNG 저장. 494.5 train update/h.

spx6 / paired. .artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision/paired/levels/checkpoint.pt, levels Adam 3400, optimizer·scheduler·scaler·RNG 저장. 495.0 train update/h.

spx6 / corrected. .artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision/corrected/levels/checkpoint.pt, levels Adam 3388, optimizer·scheduler·scaler·RNG 저장. 496.0 train update/h.

phase6 / carry. audit/final-20261206/phase/carry/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/carry/cursor.json, 241,223.9 train update/h, 4,000까지 0회.

phase6 / deform_ordered_3d. audit/final-20261206/phase/deform_ordered_3d/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/deform_ordered_3d/cursor.json, 241,938.5 train update/h, 4,000까지 0회.

phase6 / jitter. audit/final-20261206/phase/jitter/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/jitter/cursor.json, 239,829.0 train update/h, 4,000까지 0회.

phase6 / low_lr. audit/final-20261206/phase/low_lr/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/low_lr/cursor.json, 246,207.5 train update/h, 4,000까지 0회.

phase6 / moments_zero. audit/final-20261206/phase/moments_zero/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/moments_zero/cursor.json, 237,658.9 train update/h, 4,000까지 0회.

phase6 / ordered_3d. audit/final-20261206/phase/ordered_3d/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/ordered_3d/cursor.json, 239,529.0 train update/h, 4,000까지 0회.

phase6 / paper_lr. audit/final-20261206/phase/paper_lr/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/paper_lr/cursor.json, 240,744.6 train update/h, 4,000까지 0회.

phase6 / planar. audit/final-20261206/phase/planar/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/planar/cursor.json, 238,707.9 train update/h, 4,000까지 0회.

phase6 / rehearse. audit/final-20261206/phase/rehearse/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/rehearse/cursor.json, 242,727.8 train update/h, 4,000까지 0회.

phase6 / rehearse_low_lr. audit/final-20261206/phase/rehearse_low_lr/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/rehearse_low_lr/cursor.json, 242,701.5 train update/h, 4,000까지 0회.

phase6 / spacing. audit/final-20261206/phase/spacing/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/spacing/cursor.json, 239,630.6 train update/h, 4,000까지 0회.

phase6 / two_topologies. audit/final-20261206/phase/two_topologies/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/two_topologies/cursor.json, 239,482.8 train update/h, 4,000까지 0회.

phase6 / yaw. audit/final-20261206/phase/yaw/state-0.npz, Adam 102656, sampler audit/final-20261206/phase/yaw/cursor.json, 239,610.6 train update/h, 4,000까지 0회.

spx6 / corrected 진단. /home/yereum/proj/multi-speaker/own/baseline/audit/final-20261206/diverse/corrected/resume.pt, Adam 3352, 대조 종료까지 0회. 학습 495.6 update/h.

spx6 / paired 진단. /home/yereum/proj/multi-speaker/own/baseline/audit/final-20261206/diverse/paired/resume.pt, Adam 3352, 대조 종료까지 0회. 학습 496.7 update/h.

spx6 / single 진단. /home/yereum/proj/multi-speaker/own/baseline/audit/final-20261206/diverse/single/resume.pt, Adam 3352, 대조 종료까지 0회. 학습 497.9 update/h.

spx6 / bearing-swap/corrected 진단. /home/yereum/proj/multi-speaker/own/baseline/audit/final-20261206/bearing-swap/corrected/resume.pt, Adam 3384, 대조 종료까지 0회. 학습 492.6 update/h.

spx6 / bearing-swap/paired 진단. /home/yereum/proj/multi-speaker/own/baseline/audit/final-20261206/bearing-swap/paired/resume.pt, Adam 3384, 대조 종료까지 0회. 학습 493.1 update/h.

spx6 / bearing-swap/single 진단. /home/yereum/proj/multi-speaker/own/baseline/audit/final-20261206/bearing-swap/single/resume.pt, Adam 3384, 대조 종료까지 0회. 학습 492.0 update/h.

spx6 / single의 현재 levels 단계에서 등록된 최대 1,896회까지 1,592회가 남았다.

spx6 / paired의 현재 levels 단계에서 등록된 최대 1,896회까지 1,592회가 남았다.

spx6 / corrected의 현재 levels 단계에서 등록된 최대 1,896회까지 1,604회가 남았다.

SPATEX fixed-4 논문 규모 0/125,000. PhaseCoder 1.5M은 기존 103,433회 축소 재학습 및 이번 제한된 분기와 별도로 700,000회 공식 경로가 미착수 상태다.

gemma6. audit/final-20261206/gemma/resume.pt, Adam 1021, T1 남은 979회, 전체 남은 9,979회.

pfix6. 최종 Adam 118,656, 학습 중 241,873.6 update/h. 모델·Adam·3개 난수 상태 및 geometry 단계는 [cursor](phase/geometry-curriculum/cursor.json)에 보존했다.

pgate6 / repeat. 단계 남은 0회, 모델·Adam·sampler audit/final-20261206/phase/registered-gate4/repeat/state-1.npz, 37,702.2 update/h.

prot6 / repeat-acoustic. 단계 남은 0회, 모델·Adam·sampler audit/final-20261206/phase/registered-gate4/repeat-acoustic/state-1.npz, 41,624.6 update/h.

prot6 / repeat-acoustic-routed. 단계 남은 0회, 모델·Adam·sampler audit/final-20261206/phase/registered-gate4/repeat-acoustic-routed/state.npz, 29,093.9 update/h.

pgate6 / repeat-recovered. 단계 남은 0회, 모델·Adam·sampler audit/final-20261206/phase/registered-gate4/repeat-recovered/state-1.npz, 37,869.9 update/h.

pgate6 / tile. 단계 남은 0회, 모델·Adam·sampler audit/final-20261206/phase/registered-gate4/tile/state-1.npz, 38,173.1 update/h.

prot6 / all_eight. Adam 121,656. 샘플러·optimizer 포함 audit/final-20261206/phase/eight-training/all_eight/state.npz, 잔여 0회. 20,864.5 update/h.

prot6 / split_pairs. Adam 121,656. 샘플러·optimizer 포함 audit/final-20261206/phase/eight-training/split_pairs/state.npz, 잔여 0회. 20,900.3 update/h.

prot6 / paired. Adam 106,656, 모델·optimizer audit/final-20261206/phase/rotation-pairs/paired/state.npz, sampler·회전 RNG는 phase/rotation-pairs/paired/cursor.json, 남은 0회. 237,382.8 train update/h.

prot6 / unpaired. Adam 106,656, 모델·optimizer audit/final-20261206/phase/rotation-pairs/unpaired/state.npz, sampler·회전 RNG는 phase/rotation-pairs/unpaired/cursor.json, 남은 0회. 231,073.7 train update/h.

gemma6 실제 학습 396.1 update/h. [checkpoint](gemma/resume.pt)에 LoRA·projector·Adam·RNG·다음 샘플 및 사용한 학습 ID를 보존했다.

prot6 / transition-batch512. Adam 102,656, 모델·optimizer·두 샘플러 [state.npz](phase/transition-batch512/state.npz), 남은 0회. 57,651.9 update/h.

다음 승인 창에서 저장소 루트로부터 실행할 수 있는 미완료 작업별 명령이다.

|남은 작업|재개 명령|
|---|---|
|SPATEX fixed-4 공통 개발 구간|`python3 -IB audit/final-20261206/resume.py spx6 --minutes 60`|
|Gemma T1-first|`python3 -IB audit/final-20261206/resume.py gemma6 --minutes 180`|
|Dixtral 읽기 전용 마운트 후|`python3 -IB audit/final-20261206/resume.py dix6 --minutes 20`|
|DiariZen 잔여 회의|`python3 -IB audit/final-20261206/resume.py c1 --minutes 180`|
|Community-1 미분석 녹음|`python3 -IB audit/final-20261206/resume.py c2 --minutes 30`|

## 전체 KPI

126조건 원장 기준 Strict PASS 35/126 → 35/126, 승인 범위 27/35 → 27/35.

신규 정식 Gate 통과 0건. 등록 논문 benchmark 신규 완료 0건. 대표 공개 inference 8/8, 필수 구성요소 구현 6/8 → 6/8, 승인 범위 Strict READY 4/8, 논문 전체 조건 Strict 0/8 → 0/8. 사후 등록 제외 전체 29/126, 승인 범위 21/35.

[외부 자산과 기존 38개 condition ID](../../evidence/ACCESS.md) · [사용자 조치가 필요한 항목](../../BLOCKED.md)

[세부 자원·평가 수치](accounting.json) · [GPU 작업과 종료](dispatch.jsonl) · [모델 프로세스](processes.jsonl) · [조건 원장](../completion-20261203/conditions.csv)
