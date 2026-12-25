# 스트리밍 화자 구분과 단어 귀속 실험

**결론**  개발용 MTSD dis와 시간별 정답이 없는 wolf_4를 제외한 16개 파일에서 녹음별 평균 DER은 Spatial Model (PhaseCoder) 44.01%, Acoustic Model (Nemotron) 66.08%, Context Model (Nemotron) 21.57%였다. 파일 길이와 화자 수의 영향을 받는 누적 화자 시간 기준으로는 각각 47.89%, 70.16%, 32.22%였다. 이는 공통 ASR을 쓰는 화자 구분 실험이다. 개별 화자 음원을 복원하거나 텍스트로 화자를 추론하지 않았다.

## 핵심 관찰 세 가지

1. **임베딩과 최종 화자 할당의 순위가 다르다.** LibriCSS OV20_session0에서 Spatial Model (PhaseCoder)은 28쌍 평균 AUC 0.967로 Context Model (Nemotron)의 0.834보다 높지만 DER은 30.40%와 16.03%였다. Acoustic Model (Nemotron)은 AUC 0.574, 혼동 51.20%, DER 71.60%였다. 짧은 독립 구간에서 화자 구별력이 낮고 장시간 ID 혼동도 컸지만 두 값의 인과관계는 분리되지 않았다.
2. **중첩에서는 출력 구조가 성능을 제한한다.** MTG_32110과 task6_recording1의 단일 출력 최소 누락률은 각각 51.40%, 42.02%다. 반대로 12명이 나오는 두 합성 녹음에서는 Context Model (Nemotron)의 ID가 8개로 제한된다. 전체 화자를 일대일 대응시키면 적어도 4명은 대응될 수 없다. 이 차이와 주석 밀도를 고려해야 한다.
3. **단독 발화에서 보완할 기회가 있다.** 개발 파일을 뺀 기존 녹음에서 Spatial Model (PhaseCoder)만 맞히고 Context Model (Nemotron)이 틀린 구간은 700.50초, 역방향은 923.44초였다. 확장 표본에서도 양방향 모두 관측됐다. 특히 0L_session1에서는 두 모델의 DER이 각각 17.58%, 21.16%였다. 단일 화자 출력을 그대로 선택하는 방식으로는 중첩의 공동 오류를 해결할 수 없다.

## 변경 근거와 재현

기준은 `baseline-community-ready`의 `c0a8f00009855dad742e932a5d42d8a79fb4e7cb`이다. 기존 기본 실행과 대조 실험에서는 같은 체크포인트에 서로 다른 메모리 크기와 화자 번호 처리 규칙을 적용하고 있었다. 이 때문에 대조 실험의 수치를 기본 실행의 근거로 쓸 수 없었다. 이번에는 [기본 실행](main.py)과 [인코더](encoder/context_encoder.py)를 변경한 후 고정한 [목록](study/manifest.json)으로 18개 녹음, 57676개 청크, 총 3.845시간을 RTX 5080에서 다시 실행했다. 정답이 있는 17개의 처리 시간 합은 3.612시간이다. [실행 로그와 해시](logs/three_models/analysis/recordings.csv)에서 입력과 실행 기록을 추적할 수 있다.

- **Spatial Model (PhaseCoder)** 는 사전학습 가중치의 PyTorch 이식판이다. 현재 240 ms와 직전 10 ms의 크기·위상, 좌표·프레임·순서 인코딩과 CLS를 사용한다. dense 2 ReLU 이후 256차원을 뽑는다. GCC-PHAT을 연결하지 않았다. 원본의 마이크별 33회 반복과 시간 우선 패치 순서를 유지했다. 두 순서가 자연스럽게 일치한다고 가정할 수 없어 위치 해석에 주의가 필요하다. 별도 delay-and-sum과 Silero VAD, 최대 네 벡터 평활화와 자체 온라인 군집화(0.85)를 적용한다.
- **Acoustic Model (Nemotron)** 은 마이크 1의 과거 프레임을 포함해 최대 1.44초를 재계산한다. 화자 캐시를 넘기지 않는다. 15번째 블록 3–18개 토큰의 평균 512차원이 ID의 근거다. 최신 24프레임의 활동 헤드로 발화를 판정하고 자체 온라인 군집화(0.976)를 쓴다. 앞의 두 구성은 청크당 한 ID, 최대 24개 프로토타입을 사용한다. 이 결과는 원저자들의 공식 벤치마크가 아니다.
- **Context Model (Nemotron)** 은 같은 체크포인트의 별도 스트림이다. [실제 설정](study/streaming_config.json)의 AOSC와 FIFO 용량은 각각 264토큰이다. 80 ms 토큰 세 개를 추가하고 FIFO 초과 시 222개를 옮긴다. AOSC 초과 시 공식 점수화와 선별·압축을 적용한다. 222는 매번 경과 시간을 재는 타이머가 아니다. 31개 블록과 최종 정규화 후 전체 활동 헤드를 통과하고 현재 24×8의 sigmoid 출력에서 0.5 이상인 열을 그대로 S1–S8로 읽는다. 메모리는 녹음 시작부터 끝까지 이어진다. 별도 ID 할당기를 거치지 않는다. [상태별 실측](logs/three_models/shape_states.csv)과 [레이어 기록](logs/three_models/layers.csv)을 함께 남겼다.
- 16 kHz, 240 ms 단위, lookback/lookahead 인수 0을 유지했다. 현재 청크 안의 양방향 attention과 과거 메모리는 허용한다. 미래 청크는 사용하지 않는다. 공통 FastConformer 및 RNN-T가 낸 첫 단어 조각의 방출 격자에서 400 ms를 뺀 지점까지 직전 최대 240 ms 동안 0.5 이상인 활동 점수를 합산한다. 시작부는 첫 프레임으로 제한하며 합이 0이면 UNK다. 400 ms는 발화 시작 시각의 실측값이 아니다.

### 회귀 검증

[검증 결과](logs/three_models/analysis/regression.csv)에서 세 경로의 프레임 활동, 공통 ASR 단어 30744개와 10 ms 방출 시각, 각 단어의 ID 차이는 모두 0이다. Context Model (Nemotron)의 8열 확률과 최종층 벡터, Spatial Model (PhaseCoder)의 벡터는 저장 대조군과 SHA-256이 일치한다. Acoustic Model (Nemotron)의 온라인 텐서가 남은 기존 표본은 그 해시까지 대조했다. 독립 240 ms 입력도 별도로 [재실행](logs/three_models/isolated_verification.csv)했다. 대용량 벡터의 중복 저장은 생략했고, 해시가 일치하는 보관 배열에서 ROC와 EER을 다시 계산했다.

`context_log.csv` 중 16개는 줄 단위로 다르다. 기존 오프라인 CSV 작성 시각은 이미 반올림된 값이고 새 온라인 출력은 원시 방출 시각을 사용한다. 같은 화자의 1.2초 공백 경계에서 행이 달라질 수 있다. 비공백 문자별 ID와 단어 단위 ID를 별개로 대조했다. 원본 행을 맞추기 위해 문장을 재작성하지 않았다.

| Recording | Float DER (%) | Decimal DER (%) | Δ (pp) | Changed frames |
| --- | --- | --- | --- | --- |
| 01_00015_dis | 41.368947 | 41.369489 | 0.000541 | 1 |
| 01_00007_pre | 63.176304 | 63.176027 | -0.000277 | 2 |
| ES2004a | 39.714976 | 39.714976 | 0.000000 | 0 |
| MTG_32110 | 34.842530 | 34.842530 | 0.000000 | 0 |
| OV20_session0 | 16.031667 | 16.031667 | 0.000000 | 0 |
| task6_recording1 | 6.113256 | 6.113256 | 0.000000 | 0 |

표는 Context Model (Nemotron)의 기존 여섯 건이다. 동일한 부동소수점 채점으로 기준값을 재현했다. 논문 표는 RTTM 문자열을 십진수로 읽어 경계가 정확히 중심에 놓이는 경우를 처리한다. 달라진 정답 프레임은 3개, 모든 경로의 최대 차이는 0.000895%p다. [이중 채점](logs/three_models/analysis/reproduction.csv)에서 같은 이진 정답에 대한 행렬곱 구현과 구간 누적합 구현의 오류 수가 일치한다. 임계값 조정은 없었다.

[세 모델의 구조도](figures/README.md#architecture-diagrams)에서 입력 차원, 특징 추출, 활동 판정, 단어 귀속을 구분했다. 7·8채널 모두 0부터 센 88번째 청크에서 FIFO 264에 새 토큰 세 개를 추가하면서 222개가 이동했다. 162번째 청크에서 AOSC는 222개에서 압축 후 264개가 됐다.

## 표본과 적합성

[Table 1](figures/tables/table1_recordings.pdf) · [녹음별 상세](logs/three_models/analysis/recordings.csv) · [화자별 분포](logs/three_models/analysis/speakers.csv) · [입력 검증](logs/three_models/input_verification.csv)

기준 7개와 추가 11개를 구분한다. 추가분은 가용 세션과 조건 범위를 넓힌 이전 확장 표본을 그대로 재사용했다. 이번 변경 후 새로운 코퍼스를 추가하지 않았다. 별도 대화의 연결이나 성능에 따른 녹음 선별은 없다.

- [Multi-Talker-SD](https://huggingface.co/datasets/yihao005/Multi-Talker-SD)는 test 두 건 모두 LibriSpeech 기반 선형 8채널 array_2다. [생성기](https://github.com/wyhzhen6/MULTI-TALKER-SD/blob/21a8bc2be093972e4035bf913d33b614004f8a7b/src/acoustic/multichannel_rir_room.py#L405-L475)의 합성 RIR로 분류했다. 배포 WAV에 쓰인 정확한 생성기 버전은 미확인이다. dis 일부를 설정 확인에 써서 개발로 분리했다. pre는 46분으로 가장 길지만 실회의 장기 추적을 검증할 수 없다.
- [AMI](https://groups.inf.ed.ac.uk/ami/corpus/meetingrooms.shtml)는 Array1 실회의 두 건이다. 이 저장소 분할에서 ES2008a는 train이므로 노출 가능성을 배제할 수 없다. 양의 길이인 단어를 화자별로 200 ms 이하 간격까지 합쳤다. 전환 경계를 별도로 검사하지 않는다. 두 녹음의 발화 불균형은 화자별 점유율에서 확인할 수 있다.
- [NOTSOFAR-1](https://arxiv.org/abs/2401.08887)은 실제 Rockfall 0 7채널 세 건이다. 좌표는 근사했다. MTG_32110의 478.56초 중 발화 경계 기준 중첩은 298.11초였다. 단어 단위로 바꾸면 271.86초이고 Context Model (Nemotron)의 DER은 34.84%에서 31.03%로 달라졌다. [주석 민감도](logs/three_models/analysis/annotation.csv)는 보조 결과이며 원래 주석을 유지했다.
- [LibriCSS](https://arxiv.org/abs/2001.11482)는 실제 방의 7채널 재생 재수음 일곱 파일이다. session1의 여섯 조건은 서로 연관되어 독립 회의 수로 해석하면 안 된다. meeting_info 발화 경계에 따른 OV20_session0의 중첩률은 11.61%다. 단어별 시각은 제공되지 않는다.
- [LOCATA](https://www.locata.lms.tf.fau.de/tasks/) task 6 세 건은 이동 화자와 이동 어레이 조건이다. DICIT 15채널 중 8개와 해당 VAD를 사용했다. 각각 약 1분, 2인, 한 쌍인 이동 진단이다. 위치 변화에 따른 인과 효과를 추정하지 않았다.
- [WOLF](https://zenodo.org/records/4633635)는 실제 8채널 그룹 녹음이다. 좌석과 방향은 근사치다. 기존 wolf_4는 시간별 화자 주석이 없어 추론 로그만 보존했다. wolf_6의 수동 주석은 별도 구간 평가에 사용한다.

| Candidate | ≥8 physical channels | ≥9 speakers | ≥60 min | Timed reference |
|---|---|---|---|---|
| MTSD | No, synthetic | Yes | No | Released RTTM |
| AMI and LOCATA | Yes | No | No | Derived |
| NOTSOFAR-1 and LibriCSS | No | No | No | Derived |
| WOLF wolf_4 | Yes | Unverified | No | None verified |
| WOLF wolf_6 | Yes | 8 annotated | No | Partial MLF |
| ICSI local files | No, up to six table channels | Varies | Varies | MRT |
| Earnings-21 4385388 | No, mono | Yes | Yes | RTTM |
| UMA16 replay 205142 | Yes | 10 roles | No | Estimated |
| Buw001 remix | No, remixed | 10 | No | Proxy |

네 조건을 동시에 충족하는 접근 가능한 독립 실녹음이 없었다. [이전 후보 조사 기록](archive/v2/logs/review_v2/REPORT.md)에 원자료 경로가 있다. 장기·다인 실회의 결론을 내려면 동기화된 8채널 이상, 9인 이상, 60분 이상과 검증된 시간별 주석을 갖춘 추가 녹음이 필요하다.

## 녹음별 결과

[Table 2](figures/tables/table2_performance.pdf)에는 모든 모델과 오류 성분을 통합했다. 아래 세 모델 열은 DER(%)이다. 중첩률의 분모는 발화가 있는 시간이다. 단일 출력의 최소 누락률은 100 × Σ max(r−1, 0) / Σ r이며 r은 프레임별 참조 화자 수다. 이 하한을 DER에서 빼지 않았다.

| Group | Recording | Ref. | Speech overlap (%) | Min. miss (%) | Spatial Model (PhaseCoder) | Acoustic Model (Nemotron) | Context Model (Nemotron) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 01_00015_dis | 12 | 12.10 | 11.47 | 83.56 | 74.90 | 41.37 |
| base | 01_00007_pre | 12 | 1.97 | 2.19 | 69.15 | 72.09 | 63.18 |
| base | ES2004a | 4 | 15.79 | 14.74 | 46.91 | 67.86 | 39.71 |
| base | MTG_32110 | 7 | 64.29 | 51.40 | 62.23 | 82.01 | 34.84 |
| base | OV20_session0 | 8 | 11.61 | 10.41 | 30.40 | 71.60 | 16.03 |
| base | task6_recording1 | 2 | 72.48 | 42.02 | 49.99 | 49.73 | 6.11 |
| extension | task6_recording2 | 2 | 53.67 | 34.93 | 64.66 | 50.68 | 9.65 |
| extension | task6_recording3 | 2 | 73.08 | 42.22 | 50.48 | 49.33 | 5.39 |
| extension | MTG_32000 | 4 | 26.83 | 24.49 | 49.46 | 62.42 | 15.56 |
| extension | MTG_32100 | 7 | 38.92 | 33.61 | 62.54 | 69.69 | 28.24 |
| extension | 0S_session1 | 8 | 0.00 | 0.00 | 20.04 | 67.51 | 16.12 |
| extension | OV20_session1 | 8 | 11.44 | 10.27 | 36.91 | 75.91 | 14.58 |
| extension | OV40_session1 | 8 | 24.56 | 20.05 | 40.49 | 78.81 | 20.41 |
| extension | ES2008a | 4 | 3.73 | 3.80 | 40.13 | 62.64 | 25.20 |
| extension | 0L_session1 | 8 | 0.00 | 0.00 | 17.58 | 68.35 | 21.16 |
| extension | OV10_session1 | 8 | 5.36 | 5.09 | 33.76 | 62.34 | 15.01 |
| extension | OV30_session1 | 8 | 17.83 | 15.26 | 29.51 | 66.27 | 13.89 |
| supplement | wolf_6 | 8 | 27.99 | 29.43 | 61.41 | 68.58 | 58.47 |

기존 녹음의 평가 구간은 [0, 완전한 마지막 청크 끝)이다. 10 ms 프레임 중심에서 collar 0, 중첩 포함, 무음 오검출 포함으로 채점했다. 녹음 단위로 겹치는 시간을 최대화하는 일대일 할당을 한 번 구하고 모든 조건과 단어에 고정한다. 참조·예측 화자 수를 r, h, 대응된 정답 수를 c라 하면 누락, 오검출, 혼동은 각각 max(r−h,0), max(h−r,0), min(r,h)−c다. 누적 참조 화자 시간을 분모로 쓴다. JER은 IoU 합을 최대화하도록 별도로 매핑하고 미대응 참조는 오류 100%로 두어 참조 화자별로 균등 평균한다. 남는 예측에는 별도 JER 항이 없고 DER에서 오검출이나 혼동으로 반영된다.

#### WOLF 보조 평가

wolf_6의 중앙 어레이 8채널을 처음부터 320.16초까지 연속 추론했다. 개인 마이크는 시간축 대조에만 썼다. 기존 자료의 두 시간 후보를 비교한 결과 헤드셋별 상대 에너지와 수동 발화 주석의 평균 AUC는 MLF 원시 시각에서 0.8295, 80초 이동 시 0.4414였다. 두 헤드셋 그룹 모두 원시 시각을 지지했다. 이는 간접적인 동기화 확인이며 개별 경계의 정확성을 보장하지 않는다.

표에는 첫 수동 발화 시작부터 마지막 발화 끝까지 [271.98, 320.00)초를 썼다. 8개 주석 채널의 누적 화자 시간은 57.76초, 동시 발화는 11.41초, 구간 내부 무음은 7.26초다. 이 구간에서만 화자 ID를 대응했다. 주석에 없는 화자의 발화는 오검출로 집계될 수 있다. 선두 11.98초까지 무음으로 간주한 60초 조건의 민감도도 아래에 제시한다. 두 조건 모두 기존 16개 평가 녹음의 요약과 조건별 분석에서 제외했다.

| Model | Pred. IDs | DER 48.02 s (%) | DER 60 s (%) |
| --- | --- | --- | --- |
| Spatial Model (PhaseCoder) | 4 | 61.41 | 75.80 |
| Acoustic Model (Nemotron) | 3 | 68.58 | 81.02 |
| Context Model (Nemotron) | 4 | 58.47 | 73.25 |

[평가 구간과 시간축 검증](logs/three_models/analysis/supplement_recordings.csv) · [세부 점수](logs/three_models/analysis/supplement_scores.csv) · [60초 민감도](logs/three_models/analysis/supplement_sensitivity.csv)

| Group | Model | n | Macro DER (%) | Micro DER (%) | Corpus mean (%) |
| --- | --- | --- | --- | --- | --- |
| base | Spatial Model (PhaseCoder) | 6 | 57.04 | 67.01 | 53.18 |
| base | Acoustic Model (Nemotron) | 6 | 69.70 | 73.42 | 68.94 |
| base | Context Model (Nemotron) | 6 | 33.54 | 45.20 | 29.80 |
| extension | Spatial Model (PhaseCoder) | 11 | 40.50 | 37.99 | 45.85 |
| extension | Acoustic Model (Nemotron) | 11 | 64.91 | 67.87 | 62.14 |
| extension | Context Model (Nemotron) | 11 | 16.84 | 18.80 | 17.87 |
| base_no_dev | Spatial Model (PhaseCoder) | 5 | 51.74 | 58.85 | 51.74 |
| base_no_dev | Acoustic Model (Nemotron) | 5 | 68.66 | 72.69 | 68.66 |
| base_no_dev | Context Model (Nemotron) | 5 | 31.98 | 47.09 | 31.98 |
| all_no_dev | Spatial Model (PhaseCoder) | 16 | 44.01 | 47.89 | 51.12 |
| all_no_dev | Acoustic Model (Nemotron) | 16 | 66.08 | 70.16 | 65.75 |
| all_no_dev | Context Model (Nemotron) | 16 | 21.57 | 32.22 | 29.13 |

macro는 파일 균등, micro는 누적 참조 화자 시간 가중, corpus mean은 코퍼스 안에서 파일 평균 후 코퍼스 균등이다. base에는 개발 파일을 포함하고 no_dev에서 제외했다. 정답 없는 파일은 모든 요약에서 제외한다. LibriCSS 반복 조건이 많으므로 파일 평균과 코퍼스 평균이 다르다.

## 표현 구별력

[Figure 1](figures/modal_comparison/01_embedding_auc.pdf)의 점은 화자쌍 평균, 선은 10–90백분위다. LOCATA의 단일 화자쌍은 일반화의 근거가 약하다.

| Recording | Model | Dyads | ROC AUC | EER (%) |
| --- | --- | --- | --- | --- |
| 01_00015_dis | Spatial Model (PhaseCoder) | 66 | 0.621 | 40.81 |
| 01_00015_dis | Acoustic Model (Nemotron) | 66 | 0.545 | 46.76 |
| 01_00015_dis | Context Model (Nemotron) | 66 | 0.867 | 17.02 |
| 01_00007_pre | Spatial Model (PhaseCoder) | 66 | 0.690 | 35.34 |
| 01_00007_pre | Acoustic Model (Nemotron) | 66 | 0.534 | 47.56 |
| 01_00007_pre | Context Model (Nemotron) | 66 | 0.774 | 26.98 |
| ES2004a | Spatial Model (PhaseCoder) | 6 | 0.753 | 31.24 |
| ES2004a | Acoustic Model (Nemotron) | 6 | 0.532 | 47.71 |
| ES2004a | Context Model (Nemotron) | 6 | 0.691 | 34.85 |
| MTG_32110 | Spatial Model (PhaseCoder) | 21 | 0.982 | 3.97 |
| MTG_32110 | Acoustic Model (Nemotron) | 21 | 0.592 | 43.34 |
| MTG_32110 | Context Model (Nemotron) | 21 | 0.934 | 9.85 |
| OV20_session0 | Spatial Model (PhaseCoder) | 28 | 0.967 | 6.79 |
| OV20_session0 | Acoustic Model (Nemotron) | 28 | 0.574 | 44.48 |
| OV20_session0 | Context Model (Nemotron) | 28 | 0.834 | 20.61 |
| task6_recording1 | Spatial Model (PhaseCoder) | 1 | 0.521 | 49.17 |
| task6_recording1 | Acoustic Model (Nemotron) | 1 | 0.645 | 38.38 |
| task6_recording1 | Context Model (Nemotron) | 1 | 0.999 | 1.21 |

240 ms 전체가 같은 단일 참조 화자인 청크를 화자당 최대 128개 균등 선택한다. 2.4초 이상 떨어진 표본의 cosine 점수를 사용한다. 화자쌍마다 각 화자의 동일인 점수를 공통 타인 점수와 비교한 뒤 두 결과를 평균한다. 동점은 하나로 묶고 ROC는 사다리꼴 적분, EER은 FAR과 FRR 교점의 선형 보간이다. 유효 쌍을 균등 평균했다. [2.4초와 60초, 발화 안·밖](logs/three_models/analysis/embedding.csv) 및 [쌍별 분모](logs/three_models/analysis/dyads.csv)에서 비교가 불가능한 경우는 공란이다. 한 쌍의 두 화자 모두 양성 표본이 있어야 한다.

Spatial Model (PhaseCoder)은 평활화 전, Acoustic Model (Nemotron)은 과거 청크를 연결하지 않은 독립 입력의 세 토큰, Context Model (Nemotron)은 누적 메모리를 본 최종 정규화의 최신 세 토큰을 사용했다. 마지막 두 표현은 평균 풀링했다. 같은 시점이지만 과거 정보량이 다르며, 활동 헤드는 평균 벡터를 사용하지 않는다. 외부 ID 연결기를 추가하는 대조는 이번 세 모델 범위에서 제외했다.

| Recording | Gap (samples) | Pairs | Mean ROC AUC |
| --- | --- | --- | --- |
| 01_00015_dis | <2 | 7 | 0.539 |
| 01_00015_dis | ≥10 | 24 | 0.675 |
| 01_00007_pre | <2 | 2 | 0.512 |
| 01_00007_pre | ≥10 | 33 | 0.765 |

[Figure 2의 지연 분석](figures/spatial/02_delay_auc.pdf)은 진행자를 뺀 각 55쌍이다. 일반 상호상관으로 추정한 마이크 8과 1 사이 도달 시간차를 두 화자 사이에서 비교했다. 좌표상 서로 다른 음원도 선형 어레이로 투영하면 지연이 비슷할 수 있다. 단독 발화의 지연 분포가 정답 위치 자체를 보장하지 않는다. 잔향·잡음과 좌표 오차를 분리하지 않았고, 화자쌍을 독립 회의로 간주한 신뢰구간은 만들지 않았다.

## RQ1. 어느 조건에서 틀리는가

아래 세 모델 열은 정답 화자 **집합 불일치율**(%)이다. [조건별 DER](logs/three_models/analysis/conditions.csv)과 구분한다. 개발을 제외하고 조건별 프레임을 모았으며 Runs는 연속 마스크 구간 수다.

| Condition | Files | Runs | Time (s) | Spatial Model (PhaseCoder) | Acoustic Model (Nemotron) | Context Model (Nemotron) |
| --- | --- | --- | --- | --- | --- | --- |
| short | 8 | 205 | 66.21 | 69.91 | 71.03 | 35.27 |
| long | 16 | 1834 | 8203.71 | 40.24 | 67.55 | 31.73 |
| switch | 16 | 1385 | 1029.20 | 46.92 | 77.40 | 26.90 |
| return | 11 | 175 | 136.81 | 58.42 | 87.91 | 36.50 |
| single | 16 | 2036 | 8269.92 | 40.47 | 67.57 | 31.76 |
| overlap | 14 | 1181 | 1300.48 | 100.00 | 100.00 | 54.08 |
| silence | 16 | 873 | 1017.68 | 11.52 | 4.44 | 3.45 |
| moving_task6 | 3 | 28 | 170.25 | 84.36 | 81.73 | 10.34 |
| switch_lt2_samples | 1 | 8 | 8.00 | 95.62 | 90.00 | 78.62 |
| switch_ge10_samples | 1 | 66 | 65.47 | 78.10 | 84.88 | 72.11 |

short와 long은 해당 화자의 연속 활동 1초 이하와 초과 중 단독 프레임이다. switch는 참조 단독 화자가 달라진 뒤 첫 1초 중 새 화자만 발화한 프레임이다. return은 60초 이상 활동하지 않은 화자가 돌아온 뒤 첫 1초 중 단독 프레임이다. 두 지연 조건은 MTSD pre의 진행자 제외 전환이다. moving_task6는 이동 조건 녹음의 전체 발화 구간이다. 조건은 상호 배타적이지 않다.

파일마다 중첩 주석과 화자 수가 달라서 [같은 녹음 안의 조건 차이](logs/three_models/analysis/paired_conditions.csv)도 계산했다. short는 long과 비교했고 switch와 return은 각각 그 조건을 제외한 나머지 단독 발화와 비교했다. 두 구간이 모두 있는 파일만 썼다. 양수는 해당 조건에서 집합 오류가 늘었다는 뜻이다.

| Condition | Model | Files | Higher error | Median Δ (pp) |
| --- | --- | --- | --- | --- |
| short | Spatial Model (PhaseCoder) | 8 | 6 | 33.45 |
| short | Acoustic Model (Nemotron) | 8 | 6 | 18.53 |
| short | Context Model (Nemotron) | 8 | 8 | 14.55 |
| switch | Spatial Model (PhaseCoder) | 16 | 15 | 15.17 |
| switch | Acoustic Model (Nemotron) | 16 | 16 | 15.65 |
| switch | Context Model (Nemotron) | 16 | 15 | 5.30 |
| return | Spatial Model (PhaseCoder) | 11 | 11 | 22.78 |
| return | Acoustic Model (Nemotron) | 11 | 10 | 21.06 |
| return | Context Model (Nemotron) | 11 | 9 | 8.59 |

**같은 녹음 안에서 비교하면 전환의 영향이 더 분명하다.** Context Model (Nemotron)은 전환 직후 집합 오류율이 26.90%로 전체 단독 발화의 31.76%보다 낮아 보인다. 그러나 파일 안에서 전환 직후와 나머지 단독 발화를 비교하면 16개 중 15개에서 오류가 늘었다. 차이의 중앙값은 +5.30%p다. 파일 간 발화량과 전환 빈도가 다른 영향이므로 전체 프레임 평균만으로 전환이 쉽다고 결론 내릴 수 없다. Spatial Model (PhaseCoder)은 짧은 발화에서 중앙값 +33.45%p, Acoustic Model (Nemotron)은 재등장 구간에서 +21.06%p였다.

MTSD pre의 전환 직후에 Spatial Model (PhaseCoder)은 지연 차이 2샘플 미만에서 95.62%, 10샘플 이상에서 78.10%의 집합 오류를 보였다. 노출 시간이 각각 8.00초와 65.47초라서 표본과 실제 화자 조합의 영향을 구별하기 어렵다. 좁은 지연 차이가 모든 실회의에서 같은 크기의 오류를 일으킨다고 볼 수 없다.

| Model | Change F1 (%) | Overlap recall (%) | ID retained (%) | Returns | UNK (%) |
| --- | --- | --- | --- | --- | --- |
| Spatial Model (PhaseCoder) | 47.84 | 0.00 | 55.98 | 234 | 8.47 |
| Acoustic Model (Nemotron) | 24.52 | 0.00 | 34.19 | 234 | 2.76 |
| Context Model (Nemotron) | 58.44 | 63.78 | 57.69 | 234 | 8.88 |

전환은 단독 화자 순서가 달라진 시점이며 ±0.5초 안에서 시간 순 일대일 대응한다. 재등장 유지율은 이전 마지막 1초와 이후 첫 1초에 그 화자가 활동한 부분에서 같은 최빈 출력이 검출된 비율이다. 올바른 ID임을 보장하지 않는다. [진단](logs/three_models/analysis/diagnostics.csv)에는 중첩 검출과 집합 일치, 최저 recall, 단독 구간 240 ms 이상 공동 활성 기준 분열·병합, 최다 ID 점유율이 있다. 중첩 예측이 없으면 precision의 분모가 0이다. [화자별 recall](logs/three_models/analysis/recall.csv)은 매핑한 ID가 활동한 참조 프레임 비율이다. 분모가 0인 값은 모두 공란이다.

## RQ2. 같은 시점의 보완 가능성

[Figure 3](figures/modal_comparison/03_complementarity.pdf)은 각 열 제목의 모델이 틀린 구간을 분모로 한다. 아래 표의 첫 모델은 Spatial Model (PhaseCoder), 둘째는 Context Model (Nemotron)이다. 개발 파일은 제외했다.

| Group | Condition | Time (s) | Both (s) | First only (s) | Second only (s) | Neither (s) | Second given first wrong (%) | First given second wrong (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | single | 3918.80 | 1076.37 | 700.50 | 923.44 | 1218.49 | 43.11 | 36.50 |
| base | overlap | 581.60 | 0.00 | 0.00 | 195.92 | 385.68 | 33.69 | 0.00 |
| base | silence | 452.24 | 397.42 | 8.55 | 36.82 | 9.45 | 79.58 | 47.50 |
| extension | single | 4351.12 | 2869.50 | 276.38 | 774.18 | 431.06 | 64.23 | 39.07 |
| extension | overlap | 718.88 | 0.00 | 0.00 | 401.32 | 317.56 | 55.83 | 0.00 |
| extension | silence | 565.44 | 485.68 | 8.79 | 62.69 | 8.28 | 88.33 | 51.49 |

[전체 쌍과 조건](logs/three_models/analysis/pooled_pairs.csv) 및 [녹음별 분해](logs/three_models/analysis/complement.csv)에서 조건부 비율은 한쪽이 틀린 시간 중 다른 쪽이 맞힌 시간이다. 중첩에서 두 모델이 모두 틀린 시간은 기존 385.68초, 확장 317.56초였다. 이 수치는 정답을 아는 선택기의 기회이며 융합 모델의 실측 개선량으로 쓸 수 없다.

## 공통 ASR과 단어별 사례

| Model | Files | GT words | Matched | WER (%) | Wrong ID | ID error (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Spatial Model (PhaseCoder) | 12 | 24225 | 16530 | 32.24 | 4259 | 25.77 |
| Acoustic Model (Nemotron) | 12 | 24225 | 16530 | 32.24 | 10385 | 62.83 |
| Context Model (Nemotron) | 12 | 24225 | 16530 | 32.24 | 1889 | 11.43 |

[단어 귀속](logs/three_models/analysis/attribution.csv)은 AMI 및 NOTSOFAR-1의 단어 시각 순서와 LibriCSS 발화 파일 순서를 사용했다. 영숫자 정규화와 편집거리 정렬 후 반복 구절의 동률 삭제를 왼쪽으로 옮겼다. WER 분모는 참조 단어 수, ID 오류 분모는 정확히 일치한 단어 수다. 중첩 전사 순서와 단일 ASR의 누락이 영향을 준다. 전체 발화에 대한 화자 정답률로 확대 해석하지 않는다.

[Figure 4](figures/modal_comparison/04_unique_matches.pdf)와 [Figure 5](figures/modal_comparison/05_joint_errors.pdf)는 같은 네 단어에서 원래 ID와 녹음 전체 대응을 병기한다. 0L_session1에서 두 경로가 전환 뒤 두 단어를 UNK로 남겼지만 Acoustic Model (Nemotron)은 S4로 귀속했다. ES2004a의 1041–1044번은 세 모델의 오류가 다른 단어에 생긴다.

| Criterion | n | Recording | Index | ASR words | 1 | 2 | 3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Spatial Model (PhaseCoder) | 5 | OV20_session0 | 295–298 | to her do we | 4 | 0 | 2 |
| Acoustic Model (Nemotron) | 1 | 0L_session1 | 1151–1154 | forth results. It is | 2 | 4 | 2 |
| Context Model (Nemotron) | 81 | ES2004a | 806–809 | target group yes yes | 2 | 2 | 4 |
| complement | 8 | ES2004a | 1041–1044 | as well Yeah the | 3 | 2 | 3 |
| failure | 1 | 0S_session1 | 204–207 | intimate society. Oh well, | 0 | 0 | 0 |

마지막 세 열은 각각 Spatial Model (PhaseCoder), Acoustic Model (Nemotron), Context Model (Nemotron)의 정답 단어 수다. [후보](logs/three_models/analysis/candidates.csv) 중 개발 제외, 연속 네 단어 일치, 앞뒤 두 단어씩 실제 화자 한 번 전환이라는 조건에서 유형별로 목록 순서상 첫 사례를 택했다. 보완 사례는 어느 한 모델도 네 개를 다 맞히지 못하지만 각 단어를 적어도 한 모델이 맞혀야 한다. 공동 실패는 세 모델의 정답 단어가 모두 0개다. [원본·매핑 ID와 시간](logs/three_models/analysis/cases.csv)에서 0부터 시작하는 인덱스를 추적할 수 있다. 사례 빈도는 선별된 일치 구간에 한정된다.

## 실행 시간과 재현

| Stage | Chunks | p50 (ms) | p95 (ms) | Max (ms) | >240 ms | RTF |
| --- | --- | --- | --- | --- | --- | --- |
| frontend | 57676 | 0.21 | 0.33 | 1.87 | 0 | 0.0009 |
| Spatial Model (PhaseCoder) | 57676 | 3.07 | 3.55 | 16.78 | 0 | 0.0130 |
| Acoustic Model (Nemotron) | 57676 | 5.19 | 5.91 | 10.68 | 0 | 0.0220 |
| Context Model (Nemotron) | 57676 | 11.66 | 14.17 | 39.75 | 0 | 0.0495 |
| asr | 57676 | 9.23 | 10.60 | 405.97 | 18 | 0.0396 |
| compute | 57676 | 29.94 | 33.10 | 427.30 | 18 | 0.1258 |

각 녹음에서 공통 ASR 단계의 240 ms 초과가 한 번씩 관측됐다. 평균 RTF가 낮아도 모든 청크가 240 ms 이내에 처리된 것은 아니다. 측정은 CUDA 동기화를 포함한다. 가중치 준비, 워밍업, 실시간 대기는 제외했다. 모델 단계에는 해당 특징 추출과 판정, 기록용 텐서 복사가 들어가고 공통 전처리와 ASR은 분리했다. compute는 입력 읽기부터 세 경로, 공통 ASR, 단어 귀속 및 청크 로깅까지 포함한다. 종료 후 일괄 파일 저장과 채점은 제외했다. RTF는 평균 처리시간 / 240 ms다. 수집 지연이나 400 ms 시각 보정과 구분한다. 비대기 실행의 240 ms 초과 건수는 실제 마감 보장이 아니다.

[재현 안내](README.md) · [설정과 실행 명령](study/run.sh) · [체크포인트 해시](logs/three_models/model_hashes.csv) · [테스트](logs/three_models/tests.log) · [그림과 캡션](figures/README.md)
