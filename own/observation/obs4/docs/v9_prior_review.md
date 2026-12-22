# V9 독립 반론 검토 · 음성 처리와 학습

2026-12-18 KST. 이전 [문헌표](literature_review.md), [기존 기여 대조](novelty_matrix.md), [원본 실험](../reports/final_research_report.md)에 추가한 검토다. V9 평가 결과를 열지 않고 계획된 비교와 동결한 [분할](../v9/configs/split.sha256)을 검토했다. 아래 수치와 데이터는 원 논문 조건이다. N/A는 해당 저자의 완전한 공개 구현이나 가중치를 이 조사에서 확인하지 못한 경우다.

**판정은 기여 미확정이다.** 정규화한 화자별 주파수 응답을 현재 관측에 대조하는 방식에는 직접적인 선례가 있다. 이미 한 명을 맞힌 스트리밍 구간에서 어떤 관측 변경이 다른 특정 ID를 회복할지, 같은 비용으로 고른 결과가 원래 맞은 단독 발화를 얼마나 오염시킬지를 함께 예측하는 좁은 가설만 남는다. 학습 자료를 분리해 교사의 낙관 편향을 줄이는 절차는 실험의 신뢰성을 높인다. 그 절차만으로 독창성이 확보되지는 않는다.

## 선행 방식이 해결한 범위

|논문 및 서지|입력과 처리, 출력|지도와 평가 조건|V9에 제기하는 반론|코드와 가중치|
|---|---|---|---|---|
|Yicheng Hsu, Ssuhan Chen, Mingsian R. Bai. [Spatial-temporal activity-informed diarization and separation](https://doi.org/10.1121/10.0035830), JASA 2025. [공개 원고 §III–V](https://arxiv.org/pdf/2401.16850)|다채널 시간축 whitened relative transfer function(wRTF) coherence를 변형 EEND-EDA에 넣는다. diarization 결과로 화자 우세 구간의 wRTF를 구하고 TF별 유사도와 주파수 평균을 각각 국소·전역 활동 단서로 써서 분리한다.|공개 원고 기준 4마이크 선형, LibriSpeech train-clean-360과 합성 RIR의 12초 혼합 50,000개 학습, 5,000개 검증. 1–4명, 중첩 0–40%, 상대 레벨 ±5 dB. 활동 및 attractor BCE. test-clean과 실측 RIR, 한 화자 활동 5% 조건도 있다. DER·분리 및 ASR 등 평가. 전체 창 처리.|가장 직접적인 선례다. 우세 시점의 공간 템플릿, TF별 일치와 활동 단서라는 설명만으로는 차별화되지 않는다. 우세 화자의 잔여에서 템플릿을 대조하는 것이 원본에서의 직접 대조를 이겨야 한다.|N/A|
|Aviad Eisenberg, Sharon Gannot, Shlomo E. Chazan. [End-to-End Multi-Microphone Speaker Extraction Using Relative Transfer Functions](https://arxiv.org/pdf/2502.06285), arXiv 2025 §III–IV|목표와 같은 위치의 사전 등록 음성을 이용해 instantaneous RTF를 얻고, 혼합과 등록을 별도 인코더로 처리하여 목표 잔향 파형을 추출한다.|LibriSpeech 2인, 4채널 합성 RIR, 방향성 잡음. 학습 40,000개, 검증 5,000개, 시험 300개. SI-SDR 학습과 SI-SDR·STOI 평가. oracle DOA와 MVDR 대조. 스트리밍 확정 마감 N/A.|공간 응답은 위치를 식별할 수 있다. 사람이 자리를 바꾼 뒤에도 동일 신원임을 보이려면 좌석 기억과 음향 신원 기억을 분리해야 한다.|N/A|
|Adrian Meise, Tobias Cord-Landwehr 외. [Loose coupling of spectral and spatial models for multi-channel diarization and enhancement of meetings in dynamic environments](https://arxiv.org/pdf/2601.16077), arXiv 2026 §2–4|화자 임베딩의 vMF 혼합과 공간 cACG 혼합에서 화자와 위치를 별도 잠재변수로 두고 관계를 EM으로 추정한다. 화자별 마스크와 전사에 연결한다.|LibriCSS 8인, 중첩 0–40%, 약 50초 분절 및 동세션 약 75초 연결. 후반 외곽 채널을 두 칸 회전시켜 120도 재배치를 모사했다. oracle·비oracle 초기화, cpWER. 전체 구간 처리.|좌석과 사람의 대응을 고정하면 이동 시 오류를 정상 활동으로 오해할 수 있다. 인위적 마이크 회전은 실제 이동 검증과 구분한다.|[분절 자료](https://zenodo.org/records/17121135), 전체 구현·가중치 N/A|
|Yichi Wang, Junzhe Chen, Wangjin Zhou, Tatsuya Kawahara. [Position-Aware Target Speaker Extraction for Long-Form Multi-Party Conversations](https://arxiv.org/pdf/2606.29497), Interspeech 2026 [저자본](https://sap.ist.i.kyoto-u.ac.jp/EN/bib/intl/WAN-INTERSP26.pdf)|4채널 혼합과 사전 목표 방향을 받아 공간 인코더로 분리기를 조건화하고 화자별 출력에 VAD를 적용한다.|합성 RIR 대화 50 h 학습, 6 h 검증. 목표 파형 및 활동 조건에 따른 학습. 4초 창, 2초 중첩. LibriReplay-DOA 원 대화 114개 × 4각도 조건과 TEIDAN, WER 등 평가.|알려진 위치에 대한 분리와 VAD는 강한 경쟁 설명이다. 방향 GT가 없는 V9와 수치를 직접 비교하면 안 된다. 재생 조건 수를 새 화자 수로 세면 안 된다.|[데이터](https://huggingface.co/datasets/real-recordings/LibriReplay-DOA), [시연](https://exp-demos.github.io/PATSE-audio-demo), 모델 N/A|
|Sicheng Mao, Mathieu Fontaine, Anthony Larcher, Roland Badeau. [Neural Multichannel Distant Speaker Diarization and Source Separation with Beta Speaker Activity Prior](https://www.isca-archive.org/interspeech_2026/mao26_interspeech.pdf), Interspeech 2026 §3–4|다채널 WPE·STFT와 neural FCASA의 화자별 연속 활동 점수에 beta prior를 사용한다. 화자 5개와 잡음 1개 채널을 둔다.|AMI 8채널 80.7/9.7/9.1 h. 참조 활동을 쓰는 학습, 변분 목적, 시험 시 10초 구간과 11프레임 median. DER·JER, collar 및 중첩 포함 여부별 보고.|복구에 유리한 활동 사전분포와 점수 보정 자체가 비교 대상이다. 모델의 공간 선택 이득은 posterior 재보정 효과와 분리해야 한다.|[저자 저장소](https://github.com/alephpi/neural-fcasa)에 학습 및 추론 코드가 있다. README는 가중치 추후 공개를 명시한다.|
|Wenxuan He 외. [When the Output Goes Silent](https://arxiv.org/pdf/2612.05889), arXiv 2026 §3–4|동결 Sortformer v2.1의 head 직전 상태, 64차원 GRU와 시간 이력으로 전 슬롯 비활성 중 발화 여부를 검출하고 최고 순위 슬롯을 올린다.|415녹음 학습, 35녹음 dev. 0.32·1.04·10초 설정에 480 ms 추가 결정 지연. 여섯 corpus DER, AISHELL-4는 참조상 5번째 화자 이전까지 17회의 31구간.|기저 무출력 복원과 한 명은 이미 맞은 프레임의 추가 ID 복원을 구분해야 한다. 같은 시간 문맥의 음향 전용 독자가 중요하다.|V9 동등 조건의 저자 패키지 N/A|
|Shirong Guo 외. [Uncertainty-Guided Counterfactual Sensor Selection and Safety-Gated Recognition for Autonomous Sensing Agents in IoT Systems](https://arxiv.org/pdf/2610.35344), arXiv 2026|동일한 손상 관측 창에서 후보 센서를 복원했을 때 동결 분류기의 손실 감소를 구하고 재요청 전 효용을 예측한다.|Logistic Activity Recognition Challenge, 참가자 분리, 사전 정의한 일곱 손상 조건. 동일 행동률 무작위 정책, 위험한 수용과 비용, 분류 성능을 비교한다.|동일 관측에서 사후 정답 효용을 만들고 온라인에선 요청 전 예측하는 방법에도 선례가 있다. V9의 차이는 회의 속 동일 ID의 한계효과에 달렸다.|N/A|

## 논문 심사에서 요구할 반증

1. **실제 활성 ID를 구별하는가.** 기저가 정확한 한 명만 출력하고 참조가 두 명인 시점에서 두 번째 ID를 찾은 시간과 오류를 별도로 본다. 이전 기저에서 나타난 적이 있는 슬롯, 신뢰도 높은 단독 등록이 끝난 슬롯, 처음 등장하는 슬롯을 나눈다. 미사용 슬롯의 Hungarian 동률로 얻은 ID는 신원 보존의 강한 근거가 아니다.
2. **잔여 증거를 읽는가.** 정확히 같은 후보, 마이크, 창 및 모델 폭에서 원본 TF 템플릿 일치, 잔여 일치, 둘의 결합을 비교한다. 과거에 등록된 비활성 후보가 둘 이상인 블록에 한해 후보 간 템플릿을 교환하고 이력·후보 수·호출을 고정한다. 변화가 없으면 에너지나 음향 이력만으로 설명될 수 있다.
3. **선택 전에 이득을 아는가.** 비교 정책이 정밀 연산을 실행한 시점을 동결하고 선택한 그룹만 교체한다. 행동 사이의 실현 효용이 다른 블록의 비율, 고정 대비 승패와 효용 크기, 그 시점에서 가능한 ORACLE을 따로 보고한다. 잘못된 시점의 실행 탓에 ORACLE도 손해라면 관측 선택만으로 만회할 수 없다. 정밀 연산을 모두 마친 뒤 선택하면 같은 비용의 정책이 아니다.
4. **교차 적합의 독립 단위가 타당한가.** 실제 [train](../v9/configs/train.json)은 75회의 전부 Rachel 별칭을 포함하고 [dev](../v9/configs/dev.json)는 4회의가 같은 네 별칭이다. [test](../v9/configs/test.json) 13회의에서 Bert와 Olivia는 각각 9회 등장한다. train의 회의·방 기준 교차 적합으로 동일 화자 노출을 제거할 수 없다. 검증과 시험의 별칭 분리를 별도로 명시하고, 방별 짝지은 민감도, 반복 화자 제외 민감도와 원분자를 보인다. 익명 별칭이 실제 고유 인물을 보장하지 않는다.
5. **비용과 손상을 공정하게 비교하는가.** 후보별 과거 템플릿을 모든 채널에서 유지하면 갱신 비용과 전송량을 포함한다. 기존 정답 슬롯을 그대로 두더라도 단독·무음에서 다른 ID 추가가 손상이다. 무음 오경보와 정상 단독 발화 오경보를 분리한다. 주 비교의 보류 기준은 dev에서 동결하고, 시험에서 오답 수를 맞춘 곡선은 사후 분석으로 표시한다.

서지 확인과 원문 비교를 수행했으며 외부 모델의 OBS4 데이터 직접 추론은 이 검토 범위에 포함되지 않는다. 동일한 전체 알고리즘을 찾지 못했다는 사실은 최초성 증명이 아니다. [기존 대조](adversarial_novelty_review.md)의 고정 그룹 결과를 이기지 못하거나 정합 템플릿 교환에도 성능이 유지된다면 관측 선택 기여를 보류한다.

## 구현 반례 · TF 침묵이 B의 증거가 될 수 있다

[v9/features.py](../v9/features.py)의 초기 spatial 함수는 관측 x와 후보 t 양쪽에서 우세 템플릿 a를 뺀다. 해당 주파수에서 x=0이고 B가 미등록이라 t=0이면 정합 강도는 q/(0.08+q)다. q는 쌍별 |a|²의 평균이다. q>0.04308이면 관측이 없는데도 0.35를 넘는다. CPU에서 아래 벡터로 확인한 강도는 0.925926, projected는 0.857339, 기준을 넘긴 주파수 비율은 1이다. 모든 미등록 후보가 동일한 증거를 받는다. 신경망에는 별도 등록 정보가 있어 이 결과만으로 최종 오검출 발생을 단정할 수 없다.

```bash
source env.sh
python - <<'PY'
import numpy as np
from v9.features import spatial
m=np.zeros((1,8,20,6),'complex64')
m[:,0]=1
x=np.zeros((1,3,20,6),'complex64')
print(spatial(x,m,np.array([0]))[0,0,1])
PY
```

등록된 두 템플릿과 유효 관측이 모두 있을 때만 이 공간 기여를 허용하는 대조가 필요하다. 미등록 화자 경로는 음향 또는 원 관측으로 따로 평가한다. 대안으로 두 벡터를 a에 직교하는 부분공간에 각각 투영한 후 정합하면 영벡터에서 점수가 0이 된다. 이는 위상 통계의 잠재 표현 연산이며 실제 음원 상쇄를 보장하지 않는다.
