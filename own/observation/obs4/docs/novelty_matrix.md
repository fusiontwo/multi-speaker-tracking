# 무엇이 기존 연구와 겹치고 어떤 주장에 증거가 있는가

**현재 판단**. 새로 검증할 수 있는 부분은 동일한 과거 상태에서 화자별 정답과 손상이 관측에 따라 달라지는 정도를 학습해, 마감 시각까지 얻을 수 있는 정보만으로 고르는 과정이다. 방법의 차이와 성능의 우월성은 별개다. [동일 시점 대조](adversarial_novelty_review.md)와 [두 번째 ID 평가](../reports/strict_second_id.md)에서는 마이크 적응 선택의 독립 이득이 일관되지 않았다. 선행연구 대비 최초성·우월성은 보류한다.

|주장 후보|직접 선례와 중복 범위|OBS4의 구체적인 차이|필수 반증 실험과 해석|
|---|---|---|---|
|약한 화자 누락 발견|[Yamaguchi](https://arxiv.org/abs/2611.19160), [Samarakoon·Zhu](https://arxiv.org/abs/2609.27315)의 저활동 화자 누락·손실 가중|정답 상대 음량과 발화 길이를 별도로 구분하고 8인 이하와 초과를 분리|합성 입력 음량, 실제 주석 발화시간, 실측 에너지 proxy를 섞으면 원인 결론을 보류|
|스피커 헤드 이전의 증거|[HTR](https://arxiv.org/abs/2612.05889)의 hidden readout과 미검출 슬롯 복원|이미 정확한 한 명이 있을 때 비활성 슬롯 중 두 번째 ID를 고른다|전체 무활성 구간을 제외하고 threshold, posterior history, acoustic-only와 비교|
|화자 기억과 방향 결합|[Wang·Li](https://ieeexplore.ieee.org/abstract/document/10768974), [SA-S2SND](https://www.isca-archive.org/interspeech_2026/li26la_interspeech.pdf)의 등록·재학습·방향 결합|공통 방향·음향 기억을 기본 검출로 갱신해 행동별 초기 상태를 고정|기억 제거, 초기 미등록, 장기 이동, 과거 오등록 구간을 분리해야 신원 회복을 입증|
|중간 공간 표현·화자별 방향|[PhaseCoder](https://proceedings.mlr.press/v306/dementyev26a.html), [SpkGuideDOA](https://www.isca-archive.org/interspeech_2026/choi26g_interspeech.pdf)|기성 공간 인코더와 보조 공간 맵을 고정 슬롯에 연결|동일 probe·독립 화자·원본 헤드 대조 필요. 단일 분포의 2위 피크는 두 번째 ID의 증거가 아님|
|강한 음원 제거와 잔여|[Díaz-Guerra·Beltrán](https://doi.org/10.1016/j.sigpro.2019.107442), [SA-S2SND](https://www.isca-archive.org/interspeech_2026/li26la_interspeech.pdf), [SLT-IME](https://sprateam-ustc.github.io/Publications/fengma-2024.pdf)|원본과 잔여 표현의 선택 효과를 동일 슬롯 기준의 추가 정답·오경보로 환산|추정 방향 대 oracle 방향, 원본만 대 잔여, 동일 그룹과 시점에서 교체. η는 실제 파형 복구율이 아님|
|채널 attention과 선택|[SCA-TSVAD](https://www.isca-archive.org/interspeech_2025/zhang25p_interspeech.pdf), [Ahmed 외](https://doi.org/10.1016/j.csl.2022.101367), [Casebeer 외](https://arxiv.org/abs/2011.07348)|도착 PCM 일부와 공통 상태만으로 두 4채널 그룹 중 정밀 연산할 그룹을 사전에 선택|동일 호출·동일 억제 모드로 고정 그룹, 최고 에너지, 무작위, scout 셔플과 대조. 전 채널 수집과 별도 PhaseCoder 비용 포함|
|M5의 행동별 효용과 보류|[Guo 외](https://arxiv.org/abs/2610.35344)의 동일 손상 창 복원, [COVA-MTL](https://doi.org/10.3390/math14244606)의 실행 전 부분집합 손실 차이|8슬롯 화자 매핑에서 복구, 완전 정답 손상, 거짓 추가, 잉여 추가, 혼동을 분해|검증에서 정한 동일 시점 고정 정책에 이겨야 관측 선택 기여가 남는다. 유리한 시점만 고른 효과는 별도|
|M6의 행동 차이 학습|[비용 민감 분류](https://hunch.net/~jl/projects/reductions/wap/wap.pdf), [특징 획득 연구](https://ijcai.org/proceedings/2026/860)|블록 평균 posterior 순위별 효용을 행동 평균 기준으로 중심화|M5와 동일 시점·같은 행동 분포를 통제해야 한다. 낮은 예측 분산 자체가 불확실성 보정은 아님|
|그룹별 한계효용 대조|[COVA-MTL](https://doi.org/10.3390/math14244606), [가중치 붕괴 진단](https://arxiv.org/abs/2612.00837)|그룹을 바꾸면 부호만 뒤집히는 점수차로 동일 실행·동일 모드에서 그룹만 변경|고정 B와 이득 차이가 없는 경우 그룹 적응 기여를 보류. 동률 tie-break와 미관측 기하 편향 확인|
|비용 제한과 시스템|[MOSEL](https://aclanthology.org/2024.emnlp-main.501/), [TA-MSC](https://doi.org/10.3390/s26196001), [eHALT 초고](difference_from_ehalt.md)|현재 시점에서 기저 출력을 확정하거나 동일 마감 안에서 관측을 바꾼다|호출률 외에 유효 정보 증가가 있어야 한다. aDSP와 eNPU는 별개이며 전력 실측 전 에너지 개선을 주장할 수 없음|

## 구현에 해당하는 인과 범위

[학습 표적](../training/counterfactual.py)은 기본 Nemotron의 화자 매핑과 과거 기억을 고정한다. 240 ms당 24프레임에서 두 그룹과 두 공간 판독 방식의 네 조합을 같은 상태로 다시 실행하고, 각각의 한 프레임 추가 결과에 대해 다음을 계산한다.

* R은 정답 ID 추가, F는 틀린 ID 추가다. D는 원래 완전히 맞던 프레임에서의 F다. E는 원래 가설 수가 정답 수 이상인 프레임에서의 추가다. D는 F 및 E와 겹친다. 혼동 표적은 E를 제외한 F다.
* 고정 매핑과 최대 한 슬롯 추가 조건에서 DER 오류 시간 감소분은 R−E에 해당한다. 학습용 선호도는 24프레임 평균 R−E−0.25D−0.12F다. 패딩은 분자에서 0으로 처리한다. 선호도와 DER의 분모·벌점은 다르다.
* [M5](../models/policy.py)는 후보별 사건 비율을 sigmoid로 추정해 이 식으로 순위를 매긴다. [M6 학습](../training/policy.py)은 전체 슬롯의 블록 평균 posterior 순위 1·2·3·기타별 효용을 네 행동 평균에 대해 중심화하고 가중 회귀한다. 후보 평균 효용과 순위별 편차 합으로 최종 점수를 만든다. 현재 모델의 잠재 누락 위험과 사건 확률, 세 seed의 차이는 검증된 불확실성 구간이나 분포 외 안전 보장이 아니다.
* 보류는 현재 기본 출력 유지다. 네 후보에 같은 0.001 비용을 매기면 강제 실행 때 순위는 변하지 않는다. 선택적으로 실행할 때는 보류 임계값에 흡수된다. 이는 초과 전력이나 지연에 따른 동적 선택의 입증으로 쓰기 어렵다. [VOILA](https://linqs.org/assets/resources/bilgic-aaai07.pdf)의 기대 분류 비용이나 [EIG-Cost](https://arxiv.org/abs/2610.21919)의 정보이득을 직접 계산하지 않는다.
* [그룹 차이 모델](../models/contrast.py)은 공통 입력과 각 후보 9개 통계를 동일한 함수에 넣고 두 점수의 차를 사용한다. [훈련](../training/contrast.py)은 게이트와 처리 모드를 고정한 채 같은 모드의 A−B 실현 효용만 학습한다. 두 그룹 입력의 교환은 점수차의 부호를 바꾸고 동점이면 A를 택한다. 이는 초기 모델과 분리한 후속 진단이다.

보조 행동이 기억을 바꾸지 않으므로 한 블록만 바꾼 반사실적 출력이 직접 재계산된다. 학습 중의 전수 실행 및 정답 매핑은 지도신호다. 검증·테스트의 최고 행동을 정답으로 선택한 값은 ORACLE이다. 순차 경로는 선택 전의 모든 후보 정밀 특징, 미래 발화, 정답에 접근할 수 없다. 이 절차로 행동이 미래 등록 상태나 이후 대화 자체를 바꾸는 장기 효과를 추정할 수는 없다.

## 검증 결과가 허용하는 문장

[검증셋 대조](adversarial_novelty_review.md)에서 실제 회의의 M5 평균 효용은 0.039174, 같은 실행·처리 모드의 B 고정은 0.039281이다. M6도 각각 0.040353, 0.040399이다. [별도 엄격한 ID 분석](../reports/strict_second_id.md)의 N01에서 M5 seed 13의 두 번째 ID 재현율은 8.18%, 동일 실행 시점의 검증 선정 고정 행동은 8.51%다. confirm의 차이는 +0.66%p이지만 신뢰구간에 0이 포함된다. 실측 N01은 단일 회의 재생 진단이며 confirm은 기존 test 화자를 공유한다. **동일한 연산 시점에서의 적응형 관측 우월성을 확인하지 못했다.** 한편 기저 대비 미검출 ID를 추가로 맞히는 사례가 존재한다. 이후 주장은 무음·단독 발화의 추가 오경보까지 함께 계산한 독립 회의 결과에 한정해야 한다.
