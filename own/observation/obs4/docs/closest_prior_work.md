# 가장 가까운 선행연구와 비교 가능한 범위

숫자는 각 원 논문의 보고값이다. OBS4에서 재측정한 성능은 포함하지 않는다. 특히 소리가 작은 화자, 전체 발화 시간이 짧은 화자, 전체 회의 동안 출력되지 않은 화자, 짧은 중첩에서 한 번 놓친 화자를 분리한다.

## 1. Nemotron에서 저활동 화자 누락을 분석한 연구

Fumiaki Yamaguchi의 [Why Do Low-Activity Speakers Disappear in Speaker Diarization?](https://arxiv.org/pdf/2611.19160) v1(2026-11-14) §3–7, 표 1–3을 대조했다. 8슬롯 Nemotron-3을 NeMo 3.1.0, **30.4초 입력 버퍼**, 임계값 0.5로 한 번 실행한다. ICSI 75, AMI test 16, VoxConverse test 232, MSDWild many 177과 few 490으로 총 990개 녹음이다. 파일명 MD5로 calib 309와 eval 681을 나눈다. 동일 인물과 동일 방의 분리 보장은 없다. 전체 분류는 990개, 방법 간 비교는 681개다. 30분 게이트 조건은 저자도 eval 관찰 후 결정했다고 밝힌다.

* 한 녹음에서 DER 최적 일대일 매핑에 의한 화자별 recall이 0이면 lost, 0.5 이상이면 detected다. low-activity는 해당 회의의 발화 합계 10초 미만이다. 추가로 매핑되지 않은 출력 ID 수인 extra는 시간 기준 FA와 구분한다.
* recall 0.5 미만이면 전체 발화의 절반 이상이 다른 화자와 겹칠 때 overlap으로 먼저 분류한다. 다음으로 단독 발화의 절반 이상에서 전체 무출력이면 miss, 한 타인 슬롯에 할당되면 merge, 나머지는 split이다. 검사 순서가 overlap 분율을 높일 수 있다.
* 4,362개 참조 화자·녹음 쌍 중 8인 이하 909녹음에서는 3,468명 중 485명(14.0%)이 lost다. 그중 425명이 10초 미만이고 296명이 overlap 유형이다. 발화 합계 2초 미만은 252명 중 181명, 60초 이상은 921명 중 4명이 lost다. 9인 이상 81녹음에서는 894명 중 313명이 lost이고 이 중 209명이 merge 또는 miss다. 일부 비언어 라벨과 혼합 소음도 포함된다. 이 수치로 낮은 상대 음압이 원인이라는 인과관계를 정할 수 없다.

|eval 범위|기준 → 전역 재할당 DER %|lost|저활동 detected|extra|
|---|---|---|---|---|
|전체 681|16.56 → 15.57|546 → 417|516 → 560|50 → 100|
|8인 이하 623|15.74 → 15.71|318 → 316|448 → 449|45 → 50|
|9인 이상 58|20.10 → 14.99|228 → 101|68 → 111|5 → 50|

기본 평가는 overlap 포함 collar 0으로 참조 화자 시간에 합산한 DER다. RTFx는 파일·모델 로드를 뺀 역수 처리량이다. 전체 녹음에서 8슬롯 포화를 본 뒤 일부 녹음을 윈도로 재실행하고 전역 정합한다. 따라서 **OFFLINE DIAGNOSTIC**과 오프라인 재처리 결과다. [voxmap](https://github.com/panchorange/voxmap)은 논문에서 사용한 라이브러리다. OBS4는 8인 이내에서 이미 옳은 한 슬롯을 살린 채 같은 시점에 놓친 나머지 슬롯의 정답성을 평가해야 한다. 재배정 후 DER만 보면 추가 ID 오경보의 비용을 놓친다.

## 2. 기존 출력 보존과 숨은 신호 활용

Wenxuan He 외의 [When the Output Goes Silent](https://arxiv.org/pdf/2612.05889) v1(2026-12-03) §2–4는 이미 동결 Streaming Sortformer v2.1의 헤드 직전 192차원 표현을 64차원으로 투영하고 단방향 GRU를 학습한다. HTR은 전 슬롯이 비활성일 때 음성 존재를 판정해서 기존 최고 순위 슬롯을 복원한다. 원래 활성 슬롯의 확정 출력을 유지한다. 415녹음으로 학습하고 별도 35녹음으로 체크포인트와 임계값을 선정한다. 기존 설정에 **추가 결정 대기 480 ms**가 든다.

AISHELL-4는 4인 제한 때문에 17개 회의에서 다섯 번째 화자 등장 직전까지의 비중복 31구간으로 제한했다. 이 구간 구성에는 GT가 쓰였다. AliMeeting, AMI SDM과 합산한 표 1의 0.32초 설정 DER은 원본 23.41, 전역 임계값 22.22, 동일 추가 지연의 Temporal-Logits 21.71, HTR 19.33%다. DiPCo, CHiME-6, RAMC까지 6개 코퍼스를 따로 평가한다. zero collar, overlap 포함, 원 회의별 매핑과 코퍼스 층화 bootstrap 10,000회다. OBS4의 Nemotron 8슬롯·연속 replay와 GT로 범위를 정한 4슬롯 표를 직접 순위화할 수 없다. 전체 무출력에서 얻은 이득과 이미 한 명을 옳게 검출한 프레임에서 얻은 추가 ID 이득을 분리해야 한다.

## 3. 다채널 표적 화자 추적과 공간 기반 후처리

* Hongyu Zhang 외의 [SCA-TSVAD 학회본](https://www.isca-archive.org/interspeech_2025/zhang25p_interspeech.pdf)과 [저자 공개본](https://sites.duke.edu/dkusmiip/files/2025/05/update-Selective-Channel-Attention-based-Target-Speaker-Voice-Activity-Detection-for-Speaker-Diarization-under-AD-HOC-Microphone-Array-Settings.pdf)은 각 채널의 프레임 특징과 목표 화자 벡터를 결합하고 채널 유효성 마스크와 attention을 사용한다. SonicSim과 변형 AliMeeting, 1·2·4·6·8개 입력과 다양한 배열로 훈련한다. 초기 군집 후 **oracle VAD**로 무음을 제거하고 16초 창, 4초 이동, 반복 갱신을 사용한다. 표 1의 합성, 250 ms collar DER은 단일 채널 6.50%, 지름 100 mm 원형 8개 4.68%다. 같은 지름 6개는 5.25%다. 가용 마이크 수에 적응하는 attention은 이미 알려져 있다. 비교할 차이는 정밀 처리 전에 어떤 그룹의 관측이 같은 현재 슬롯의 복구에 이로운지 예측하는지다. [DataSimu](https://github.com/SCATSVAD/DataSimu)는 합성 코드다.
* Li Li 외의 [SA-S2SND 학회본](https://www.isca-archive.org/interspeech_2026/li26la_interspeech.pdf) §2–3, 표 2는 [사전공개본](https://arxiv.org/abs/2510.09505)과 대조했다. SRP-DNN은 CRNN으로 상관 특징을 추정하고 지배 방향 및 그 가중치를 반복 추정·제거한다. ResNet, Conformer, 활동과 표상을 상호 조건화하는 두 디코더, 신뢰도 가중 등록 버퍼가 뒤따른다. VoxCeleb2 모사 방향과 AliMeeting 실측 배열 학습을 사용한다. 8채널 Small E3→E4에서 DOA 모델 0.86M 추가 시 AliMeeting DER은 온라인 14.85→12.93%, 오프라인 12.79→10.84%다. oracle VAD 없이 collar 0이다. 명목 지연 0.8초(0.64+0.16), WPE 전처리와 두 번째 패스의 미래 참조 가능성, 실장 E2E 지연은 구분한다. **지배 방향 제거, 온라인 공간 융합, 화자별 메모리를 묶은 선례가 있다.**
* Feng Ma 외의 [SLT-IME](https://sprateam-ustc.github.io/Publications/fengma-2024.pdf) §2–3은 초기 활동에서 cACGMM을 초기화해 긴 구간의 공간 TF 마스크를 구하고 화자별 활동을 반복 보정한다. CHiME-6 dev 표 1에서 기준 → SLT → SLT-IME의 Miss는 25.44 → 16.32 → 19.91%, FA는 1.64 → 13.32 → 2.66%, DER은 29.93 → 32.22 → 26.00%다. 검출 수 증가만으로 DER 향상을 보장할 수 없다는 실제 예다. 실시간 인과 스트리밍을 보고한 결과로 해석하지 않는다.
* David Díaz-Guerra와 José R. Beltrán의 [GCC 음원 제거](https://doi.org/10.1016/j.sigpro.2019.107442) [저자 원문](https://zaguan.unizar.es/record/165789/files/texto_completo.pdf)은 상관함수에서 이미 찾은 방향 성분에 직교하는 부분공간을 이용해 다음 SRP 피크를 찾는다. 2음원, 두 번째 음원 상대 전력 −30~0 dB의 31개 수준에서 각각 1,000회 모사하고 5° 이내 성공률과 실제 반향 환경을 본다. OBS4의 복소 배열 응답 투영은 표현 공간이 다르다. 강한 음원을 먼저 찾아 제거한다는 원리는 겹친다. 이상적 방향을 넣은 결과는 ORACLE이고 추정 방향과 구분한다.

## 4. OBS4의 행동 선택 학습과 직접 충돌하는 부분

[Casebeer 외](https://arxiv.org/pdf/2011.07348)는 통신량과 스펙트럼 손실을 함께 고려해 추가 마이크 요청을 학습한다. [Guo 외](https://arxiv.org/pdf/2610.35344)는 동일한 손상 입력의 각 센서를 복원했을 때 손실이 얼마나 감소하는지 동결 모델에서 측정해 요청 전 가치를 예측한다. LARa의 미관측 피험자와 7개 손상 조건에서 실행 비율을 맞춘 무작위 정책과 비교한다. [Kim과 Choi](https://doi.org/10.3390/math14244606)는 저비용 입력으로 비싼 분기 실행 전 가용 부분집합별 과제 손실 차이를 추정하고 전체 입력 대비 평균 손실이 늘지 않을 것으로 예측한 최소 부분집합을 선택한다. 따라서 미리보기, 동일 상태 재실행, 무행동 포함 효용 예측, 비용 제한을 각각 독창적 방법으로 내세우기 어렵다.

OBS4에서 검증할 좁은 주장은 동결한 **동일 화자 슬롯 대응**에서 관측 변경이 초래하는 정답 추가와 세 종류의 손상 지표를 직접 계산해, 이미 맞게 검출한 화자가 있는 경우에도 동시 누락 ID 복구에 이로운 관측을 선택하는지다. [검증 기준](novelty_matrix.md)과 [동일 실행 시점의 검증셋 교체 실험](adversarial_novelty_review.md)을 함께 본다. 위 선행연구와의 직접 재현 대결이나 최초성은 확인되지 않았다.
