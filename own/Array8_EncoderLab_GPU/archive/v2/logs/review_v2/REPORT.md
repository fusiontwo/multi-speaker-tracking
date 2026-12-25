# 온라인 화자 구분과 공통 ASR의 화자 귀속 재검증

기준은 `baseline-community-ready`의 `c0a8f00009855dad742e932a5d42d8a79fb4e7cb`이다. 기준 디렉터리는 시작 시 깨끗했다. 다른 디렉터리의 기존 변경은 건드리지 않았다. [기준 보고서](../phase_only/REPORT.md)와 기준 CSV는 별도로 보존했다. [그림·표·영문 캡션](../../figures/README.md)과 [실행 방법](../../review/README.md)을 함께 참조한다.

## 핵심 관찰 3개

1. **높은 화자 판별력과 낮은 DER이 항상 함께 나타나지는 않았다.** LibriCSS OV20_session0에서 큰 캐시의 최종층 AUC는 0.834였다. Native에서 작은 캐시 연속 출력, 작은 캐시 초기화, 전역 ID 연결로 조건을 바꾼 DER은 16.03 → 40.49 → 72.04 → 72.74%였다. 같은 작은 캐시와 초기화 시각에서 ID 연결을 추가해도 개선되지 않았다. 이전 비교에는 여러 요인이 함께 들어 있었다.
2. **단일 출력의 중첩 한계는 실제로 크다.** MTG_32110에서 한 번에 한 명만 내면 정답 화자 시간의 최소 51.40%를 놓친다. 같은 오디오를 단어 구간으로 채점하면 47.90%다. LOCATA 첫 녹음은 42.02%다. 중첩 검출 불능을 임베딩의 실패로만 설명할 수 없다.
3. **단독 발화에는 보완 가능한 오류가 있고 중첩에는 공통 실패가 남는다.** 개발 녹음을 제외한 기존 표본에서 Spatial만 맞힌 단독 구간은 Native 대비 700.50초, Native만 맞힌 구간은 923.44초였다. 같은 쌍이 중첩에서 함께 틀린 구간은 385.68초로 66.31%였다. 추가 표본에서는 각각 276.38초, 774.18초, 317.56초(44.17%)였다. 이는 정답을 사후에 보고 고르는 상한 분석이다. 실제 융합기나 음원 복원을 평가하지 않았다.

## 표본과 근거

[선정 manifest](../../review/manifest.json)를 추가 추론과 재채점 전에 고정했다. 해시는 [별도 파일](../../review/manifest.sha256)에 있다. 기존 6개 코퍼스 7개 녹음 8,206.80초 중 정답은 5개 코퍼스 6개다. 4개 코퍼스에서 11개 녹음 5,635.44초를 추가했다. 기존 녹음은 저장한 출력 재채점, 확장은 RTX 5080에서 공통 ASR과 세 경로 및 Native를 새로 실행했다. 동일 입력 재생은 추가 독립 표본에 넣지 않았다. 총 18개 중 17개에 정답이 있고 dis를 제외한 평가·진단 표본은 16개다.

[Table 1](../../figures/tables/v2/01_datasets_base.pdf)과 [확장 표](../../figures/tables/v2/01_datasets_extension.pdf)의 원본은 [recordings.csv](analysis/recordings.csv)다. [화자별 분포](analysis/speakers.csv)의 발화 길이는 동일 화자의 10 ms 연속 활동 길이다. 화자별 점유율 분모는 전체 화자 시간이다. 예를 들어 AMI ES2008a의 최다 화자는 45.97%, MTSD dis는 약 13%다. 균형이 다른 녹음의 평균은 같은 난도를 뜻하지 않는다.

- [Multi-Talker-SD](https://huggingface.co/datasets/yihao005/Multi-Talker-SD) 두 건은 test의 영어 LibriSpeech 합성이다. [공개 생성기](https://github.com/wyhzhen6/MULTI-TALKER-SD/blob/21a8bc2be093972e4035bf913d33b614004f8a7b/src/acoustic/multichannel_rir_room.py#L405-L475)의 pyroomacoustics compute_rir을 근거로 합성 RIR로 분류했다. WAV를 만든 정확한 버전은 미확인이다. JSON의 중심과 공개 설정의 간격을 사용한다. 기존 [소스 순서 진단](../phase_only/analysis/source_order_stats.csv)에서 한 칸 이동 시의 높은 상관은 순서 오류 가능성을 보여준다. 이를 위치 정답으로 쓰지 않았다. dis 일부는 기존 디코더 개발에 사용돼 전체를 개발로 분리했다. pre만으로 12명 추적을 일반화할 수 없다.
- [AMI](https://groups.inf.ed.ac.uk/ami/corpus/meetingrooms.shtml)는 Edinburgh Array1의 서로 다른 두 회의다. 레포의 이전 AMI split 기준 ES2004a는 test, ES2008a는 train이다. 후자는 학습 자료 노출 위험이 있는 진단이다. 단어 XML에서 양의 길이인 비구두점 단어만 채택해 화자별 200 ms 이하 간격을 합쳤다. 코드상 명시적 turn 경계 검사는 없다. 두 건 모두 단어만으로 만든 마스크와 점수가 같았다.
- [NOTSOFAR-1](https://arxiv.org/abs/2401.08887)은 평가 세트의 실회의 3건이다. mc_rockfall_0의 실제 7채널을 읽고 좌표는 근사했다. 발화 경계가 내부 무음을 포함할 수 있다. [정답 민감도](analysis/annotation.csv)에서 MTG_32110의 중첩은 298.11초에서 271.86초, Native DER은 34.84%에서 31.03%로 달라졌다. 주 결과는 원래 경계를 유지했다.
- [LibriCSS](https://arxiv.org/abs/2001.11482)는 재생 음성을 실제 방에서 재수음한 7채널이다. session0의 OV20 및 session1의 여섯 조건을 평가했다. 조건 파일은 각자 초기화했으며 후자 여섯 개를 독립적인 여섯 회의로 간주하지 않는다. meeting_info 발화 경계로 계산한 중첩률은 조건명과 다르다. OV20_session0은 발화 시간의 11.61%다. 단어 경계는 제공되지 않았다.
- [LOCATA](https://www.locata.lms.tf.fau.de/tasks/)는 task 6 세 건 모두 실제 이동 조건이다. DICIT 15개 중 8개와 해당 VAD를 사용했다. 약 1분, 두 화자, 한 쌍씩이다. 이동 속도별 인과 추론이나 장기 추적 근거로 쓰지 않았다.
- [WOLF](https://zenodo.org/records/4633635)는 8채널 대화 녹음 한 건이다. 원본 48 kHz와 변환본 해시를 대조했다. 시간별 화자 정답이 없어 정답 지표는 N/A다. 좌석이나 헤드셋 VAD를 정답으로 쓰지 않았다. 상세 전사·임베딩·사례는 새 배포용 자료에 없다.

### 장시간 후보 조사

| Candidate | Physical array ≥8 ch | ≥9 speakers | ≥60 min | Timed GT | Decision |
|---|---|---|---|---|---|
| MTSD test | No, synthetic | Yes | No | RTTM | Two sessions, including development |
| AMI / LOCATA | Yes | No | No | Derived | Live and motion diagnostics |
| NOTSOFAR / LibriCSS | No, 7 ch | No | No per file | Derived | Live and replay contrasts |
| WOLF 4 | Yes | Unknown | No | No | Output counts only |
| ICSI local archive | No, up to six table channels | Varies | Varies | MRT | Personal mics excluded |
| Earnings-21 4385388 | No, mono | Yes | Yes | Source RTTM | No synchronized array |
| UMA16 replay 205142 | Yes | 10 playback roles | No, 1,249.625 s | Estimated | Unverified recording boundaries |
| Buw001 measured mix | No, remixed | 10 | No, 2,100 s | Gated pseudo-sources | Leakage and assumed geometry |

추가 조사는 저장소의 ICSI/annotations 원본 MRT 채널 태그, data-gen-test의 source_reference 및 ground_truth/README, motivation_exp/runs/longform_10speaker_array의 scene과 metadata를 대조했다. 기존 실내 녹음 중 가장 긴 실제 회의는 17분 29.28초, 가장 긴 합성은 46분 1.68초다. 단일 60분 실회의가 없어서 RQ1 조건 비교와 RQ2 동일 프레임 비교는 탐색적이며 1시간 추적에 대한 결론은 유보한다. 전체 NOTSOFAR 평가 세트를 소진하는 대신 화자 수 대조에 필요한 4·7명 층마다 파일명순 첫 녹음 한 건을 추가했다.

## DER 재현과 독립 검증

[Table 2](../../figures/tables/v2/02_online_der_base.pdf)와 확장 [1부](../../figures/tables/v2/02_online_der_extension_1.pdf)·[2부](../../figures/tables/v2/02_online_der_extension_2.pdf)가 전체 결과다. 아래는 보고서용 발췌다. ID 수는 실제로 켜진 열만 센다. Resets는 Context tracker의 창 초기화 횟수다. Floor는 단일 출력의 누락 하한이다.

| Set | Recording | IDs | Seconds | Overlap % | Floor % | Resets | Spatial | Acoustic | Tracker | Native |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 01_00015_dis | 12 | 2414.16 | 12.10 | 11.47 | 39 | 83.56 | 74.90 | 84.36 | 41.37 |
| base | 01_00007_pre | 12 | 2761.68 | 1.97 | 2.19 | 45 | 69.15 | 72.09 | 78.49 | 63.18 |
| base | ES2004a | 4 | 1049.28 | 15.79 | 14.74 | 17 | 46.91 | 67.86 | 87.05 | 39.71 |
| base | MTG_32110 | 7 | 478.56 | 64.29 | 51.40 | 8 | 62.23 | 82.01 | 80.90 | 34.84 |
| base | OV20_session0 | 8 | 603.36 | 11.61 | 10.41 | 9 | 30.40 | 71.60 | 72.74 | 16.03 |
| base | task6_recording1 | 2 | 59.76 | 72.48 | 42.02 | 0 | 49.99 | 49.73 | 52.20 | 6.11 |
| base | wolf_4 | N/A | 840.00 | N/A | N/A | 13 | N/A | N/A | N/A | N/A |
| extension | task6_recording2 | 2 | 62.88 | 53.67 | 34.93 | 1 | 64.66 | 50.68 | 27.15 | 9.65 |
| extension | task6_recording3 | 2 | 65.52 | 73.08 | 42.22 | 0 | 50.48 | 49.33 | 20.19 | 5.39 |
| extension | MTG_32000 | 4 | 363.36 | 26.83 | 24.49 | 5 | 49.46 | 62.42 | 77.24 | 15.56 |
| extension | MTG_32100 | 7 | 478.08 | 38.92 | 33.61 | 7 | 62.54 | 69.69 | 77.32 | 28.24 |
| extension | 0S_session1 | 8 | 609.12 | 0.00 | 0.00 | 10 | 20.04 | 67.51 | 72.48 | 16.12 |
| extension | OV20_session1 | 8 | 601.44 | 11.44 | 10.27 | 9 | 36.91 | 75.91 | 76.78 | 14.58 |
| extension | OV40_session1 | 8 | 604.56 | 24.56 | 20.05 | 10 | 40.49 | 78.81 | 78.90 | 20.41 |
| extension | ES2008a | 4 | 1043.28 | 3.73 | 3.80 | 17 | 40.13 | 62.64 | 82.76 | 25.20 |
| extension | 0L_session1 | 8 | 602.88 | 0.00 | 0.00 | 9 | 17.58 | 68.35 | 65.51 | 21.16 |
| extension | OV10_session1 | 8 | 600.96 | 5.36 | 5.09 | 10 | 33.76 | 62.34 | 70.30 | 15.01 |
| extension | OV30_session1 | 8 | 603.36 | 17.83 | 15.26 | 10 | 29.51 | 66.27 | 73.83 | 13.89 |

[기존값·재현값·정밀 경계값 대조](analysis/reproduction.csv)는 metrics.csv와 native_context_der.csv를 session으로 연결했다. 기존 tools.evaluate는 부동소수점 시작과 길이를 더하고 중심점에 searchsorted를 적용한다. 독립 구현은 십진수 구간을 반열림으로 처리해 시작·종료를 각각 ceil(100t−0.5)로 변환했다. UEM은 [0, 0.24 × 전체 청크 수)다. 마지막 불완전 청크는 버리고 채점에 패딩을 넣지 않았다. ASR의 마지막 잔여 프레임 처리는 별개다. collar 0초, 중첩 포함이다.

기존 격자로 LibriCSS 30.40 / 71.60 / 72.74 / 16.03%를 포함한 기준 점수를 전부 재현했다. dis 1프레임, pre 2프레임에서만 기존 정답과 정밀 계산이 달랐다. DER 변화는 0.001%p 미만이다. 원본 RTTM은 변경하지 않았다. 정밀 격자의 정답으로 기존 행렬 곱 채점과 새 구간 누적합·집합 교집합 채점을 교차 검증해 17개 × 4행의 세 성분을 모두 대조했다. 두 구현은 SciPy의 할당 솔버를 공유한다.

녹음 전체에서 교집합 시간을 최대화하는 일대일 매핑을 구했다. 정답·예측 동시 인원 r,h와 대응 후 교집합 수 c에 대해 Miss=max(r−h,0), FA=max(h−r,0), Confusion=min(r,h)−c를 합쳐 Σr로 나눴다. 미대응 ID는 일치할 수 없으며 무음 FA도 전체 점수에 포함된다. 단독·중첩별로 다시 매핑하지 않았다. 단일 출력 하한은 100 Σmax(r−1,0)/Σr이며 DER에서 빼지 않는다. [JER](https://github.com/nryant/dscore/blob/master/scorelib/metrics.py)은 IoU 합을 최대화하도록 독립적으로 매핑한 뒤 정답 화자별 1−IoU를 동일 가중 평균했다. 미검출 정답은 100%, 남는 예측은 추가 항이 없다.

| Set | System | Recordings | Micro % | Macro % | Corpus mean % |
| --- | --- | --- | --- | --- | --- |
| base | spatial | 6 | 67.01 | 57.04 | 53.18 |
| base | acoustic | 6 | 73.42 | 69.70 | 68.94 |
| base | context | 6 | 80.93 | 75.96 | 74.86 |
| base | native_context | 6 | 45.20 | 33.54 | 29.80 |
| extension | spatial | 11 | 37.99 | 40.50 | 45.85 |
| extension | acoustic | 11 | 67.87 | 64.91 | 62.14 |
| extension | context | 11 | 73.92 | 65.68 | 64.17 |
| extension | native_context | 11 | 18.80 | 16.84 | 17.87 |
| base_no_dev | spatial | 5 | 58.85 | 51.74 | 51.74 |
| base_no_dev | acoustic | 5 | 72.69 | 68.66 | 68.66 |
| base_no_dev | context | 5 | 79.24 | 74.28 | 74.28 |
| base_no_dev | native_context | 5 | 47.09 | 31.98 | 31.98 |
| all_no_dev | spatial | 16 | 47.89 | 44.01 | 51.12 |
| all_no_dev | acoustic | 16 | 70.16 | 66.08 | 65.75 |
| all_no_dev | context | 16 | 76.44 | 68.37 | 69.60 |
| all_no_dev | native_context | 16 | 32.22 | 21.57 | 29.13 |

micro는 오류 화자 시간을 합산하고 macro는 파일 단위 평균이다. Corpus mean은 각 코퍼스 안에서 파일을 동일 가중한 뒤 코퍼스 평균을 냈다. 확장 11건 중 6건은 LibriCSS여서 녹음별 macro도 그 영향을 받는다. 확장과 원표본 차이를 알고리즘 개선량으로 볼 수 없다. 특히 0L_session1에서 Spatial 17.58%가 Native 21.16%보다 낮았다.

## 표현, 출력 제약, 기억과 재연결

[Figure 1](../../figures/modal_comparison/v2/01_embedding_auc.pdf)과 [화자쌍별 AUC·EER](analysis/dyads.csv)은 24프레임 모두 같은 한 화자가 단독으로 말한 청크를 화자당 최대 128개 시간순 균등 추출한 결과다. 2.4초·60초 이상 간격에서 A–A와 B–B를 각각 A–B 코사인 점수와 비교한 두 값을 평균했다. EER은 동점끼리 묶고 FAR과 FRR 교차점을 선형 보간했다. [요약](analysis/embedding.csv)의 within과 across는 동일 화자 양성 쌍이 같은 연속 활동 안인지 서로 다른 활동인지 구분한다. 서로 다른 화자 쌍은 동일하다. 유효 쌍 0이면 공란이다. 백분위는 회의별 화자쌍 분포이며 독립 표본의 신뢰구간이 아니다.

[Figure 2](../../figures/spatial/v2/02_delay.pdf)는 두 MTSD에서 진행자를 빼고 55쌍씩, 기존 28개 마이크 쌍의 상호상관 기반 대표 지연과 재계산 AUC를 결합했다. 별도 분석으로만 사용했다. [Figure 3](../../figures/appendix/c0a8f00009/context/03_context_der.pdf)은 기준 부록이다. 기존 레이어 분기와 후처리가 섞인 결과만으로 모달을 순위화할 수 없다.

- [Figure 6](../../figures/architecture/v2/spatial.pdf)은 10 ms 과거와 240 ms 현재를 사용한다. STFT의 끝은 제로 패딩이다. 33개 시간 × 채널 순서의 패치와 원본의 마이크별 33회 위치 반복을 유지했다. 위치 순서만 바꾸는 aligned는 대조군이다. Dense 2 ReLU 256차원에 GCC-PHAT은 들어가지 않는다. 최대 4청크 평활화와 빔별 Silero가 온라인 ID에 개입한다.
- [Figure 7](../../figures/architecture/v2/acoustic.pdf)은 캐시 없는 현재 3토큰 15층 평균을 AUC에 사용했다. 실시간 경로는 최대 6청크를 다시 넣어 최대 18토큰 전체를 평균한다. 기존 representations의 acoustic은 그 입력에서 최신 3토큰만 평균한 진단값이다. 최종층 활동 헤드와 병행한다.
- [Figure 8](../../figures/architecture/v2/context.pdf)은 동일 Nemotron-3-Diarization 체크포인트의 별도 스트림이다. **텍스트는 입력되지 않는다.** AUC는 Native의 마지막 정규화 후 최신 3토큰 평균이다. 실제 활동은 전체 시퀀스에 헤드를 적용하고 캐시 영역을 잘라 최신 24×8 확률로 읽는다. 추적기는 슬롯별 가중 토큰으로 최대 24개 전역 ID를 관리한다. 마지막 8프레임이 조용하면서 창 나이 250청크 이상과 사용 슬롯 7개 이상 중 하나라도 충족하면 초기화한다. 500청크에서는 강제 초기화한다. 12명 MTSD에서는 Native 8슬롯으로 정답 전체에 서로 다른 고정 ID를 줄 수 없다. 단순 용량만으로 누락과 혼동 모두를 설명할 수 없다.

### LibriCSS OV20_session0의 단계별 대조

| Condition | Pred IDs | DER % | Miss % | FA % | Confusion % |
| --- | --- | --- | --- | --- | --- |
| native | 8 | 16.03 | 11.92 | 0.21 | 3.89 |
| small_continuous | 8 | 40.49 | 35.72 | 0.04 | 4.73 |
| small_reset_raw | 6 | 72.04 | 16.39 | 0.08 | 55.56 |
| small_reset_linked | 24 | 72.74 | 16.39 | 0.08 | 56.26 |

Native는 실제 streaming_config 264/264/222다. 오프라인 40/300을 사용하지 않았다. small_continuous는 크기 정책만 64/24/12로 바꾸고 초기화 없이 연속 실행했다. small_reset_raw는 기준 녹음의 실제 초기화 9회를 유지하고 전역 연결 직전 슬롯을 읽었다. small_reset_linked는 같은 슬롯에 ID 연결을 적용했다. 작은 캐시에 초기화를 넣자 누락은 35.72%에서 16.39%로 줄었지만 혼동은 4.73%에서 55.56%로 늘었다. 앞 두 조건 사이에서는 세 캐시 매개변수가 함께 바뀌어 각 숫자의 효과는 분리되지 않는다. 초기화 후 슬롯 번호를 그대로 연결하는 조건은 ID 재사용 혼동을 포함한다. 단일 녹음 대조이므로 인과 효과를 일반화하지 않는다.

[공통 추적기](analysis/common.csv)는 동일 Spatial 활동 마스크·240 ms 단위·코사인 중심 갱신(신규 가중치 0.05)·최대 24 ID로 세 표현을 비교했다. 분기별 임계값은 dis에서만 화자당 단독 64개 이하, 간격 2.4초, FAR+FRR 최소점으로 고정했다. Spatial 0.853, Acoustic 0.941, Context 0.525다. 동일 입력 시간축에도 과거 기억은 다르다. OV20_session0의 DER은 각각 27.22%, 82.58%, 36.07%다. Acoustic은 원래 추적보다 악화됐다. 이 대조는 배포용 튜닝이 아니다.

## RQ1 · 조건별 오류

아래는 dis와 WOLF를 제외한 동일 프레임의 **화자 집합 불일치율(%)**이다. [조건별 CSV](analysis/conditions.csv)에는 DER도 따로 있다. Regions는 인접 마스크를 합친 구간 수다. 짧음은 해당 화자의 연속 활동이 1초 이하인 단독 부분이다. switch는 연속된 단독 프레임 열에서 직전 단독 화자가 달라진 후 첫 1초, return은 해당 화자의 60초 이상 부재 후 첫 1초 중 그 화자만 발화한 부분이다. 조건끼리 겹칠 수 있다. 움직임은 task 6의 발화 프레임에 한정했다. 지연 차이는 pre에서 비진행자 전환 직후를 본 사후 진단이다. SNR이나 확인되지 않은 움직임을 부여하지 않았다.

| Condition | Recordings | Regions | Seconds | Spatial | Acoustic | Tracker | Native |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | 16 | 2036 | 8269.92 | 40.47 | 67.57 | 75.49 | 31.76 |
| short | 8 | 205 | 66.21 | 69.91 | 71.03 | 82.33 | 35.27 |
| long | 16 | 1834 | 8203.71 | 40.24 | 67.55 | 75.43 | 31.73 |
| switch | 16 | 1385 | 1029.20 | 46.92 | 77.40 | 80.65 | 26.90 |
| return | 11 | 175 | 136.81 | 58.42 | 87.91 | 86.34 | 36.50 |
| overlap | 14 | 1181 | 1300.48 | 100.00 | 100.00 | 93.86 | 54.08 |
| moving_task6 | 3 | 28 | 170.25 | 84.36 | 81.73 | 45.23 | 10.34 |
| switch_lt2_samples | 1 | 8 | 8.00 | 95.62 | 90.00 | 85.62 | 78.62 |
| switch_ge10_samples | 1 | 66 | 65.47 | 78.10 | 84.88 | 84.57 | 72.11 |

짧은 발화의 표본은 66.21초로 적다. Spatial이 긴 단독 발화에 비해 취약했지만 코퍼스 구성과 발화 검출의 영향이 남아 있다. 전환 직후와 장기 부재 후 Acoustic의 오류가 높았다. Native는 전환 직후 오히려 전체 단독보다 낮아 일률적인 전환 취약성은 성립하지 않는다. 작은 지연 차이 전환은 8초뿐이며 공간 위치 자체의 검증으로 볼 수 없다.

[진단 CSV](analysis/diagnostics.csv)는 두 명 이상 활동을 중첩으로 보고 precision·recall·F1 및 집합 완전 일치를 계산한다. 예측 중첩이 없으면 precision은 공란이다. 일반적으로 분모 0은 공란이며 0%와 다르다. [화자별 recall](analysis/recall.csv)은 매핑 후 정답 활동 대비 맞춘 프레임이다. 분열·병합은 정답 단독 구간에서 누적 240 ms 이상 겹치는 ID 연결이 두 개 이상인 정답·예측 수다. 최다 ID 점유율은 예측 누적 활동 기준이다. 경계 F1은 양쪽 단독 화자 변경 시각을 ±0.5초 내 시간순 일대일 매칭한다. 재등장 유지율은 부재 전후 최대 1초의 해당 화자 활동 위에서 가장 자주 켜진 ID가 양쪽에 존재하고 같았던 비율이다. 오병합도 유지로 셀 수 있어 recall과 함께 해석한다.

## RQ2 · 같은 구간에서 누가 보완하는가

[Figure 5](../../figures/modal_comparison/v2/05_complementarity.pdf), [개별 녹음](analysis/complement.csv), [시간 가중 집계](analysis/pooled.csv)를 대조했다. 정답 집합과 완전히 일치해야 정답으로 센다. A만 정답과 B만 정답은 한 경로만 사용했을 때 놓치는 잠재적 보완 구간이다. B_given_A_wrong은 B만 정답인 시간 / (B만 정답 + 공통 오답 시간)이다. 역방향은 A와 B를 바꾼다. 무음은 별도이고 구성원이 0명인 집합과 비교한다. 네 칸 합은 프레임 수와 같다.

- 기존 평가 단독 발화 3,918.80초에서 Spatial이 틀렸을 때 Native가 맞은 비율은 43.11%, 반대로 Native가 틀렸을 때 Spatial이 맞은 비율은 36.50%다. 추가 4,351.12초에서는 64.23%와 39.07%였다. 추가 표본에서 전환 개선을 장담할 수는 없다.
- 기존 단독에서 Acoustic과 tracker의 공통 오류가 55.55%다. 두 단일 ID 경로는 중첩에서 언제나 동시 오답이다. tracker만 맞고 Native는 틀린 중첩은 기존 1.85초, 추가 3.64초다. 네이티브 활동 위에 단일 ID를 덮어 쓰는 설계는 중첩 화자를 지울 수 있다.
- RQ3는 다중 활동 출력을 유지한 상태에서 공간 표현이 새 화자 등록과 재연결에 기여하는지부터 검증하는 편이 타당하다. 짧은 구간, 이동, 새 방을 각각 분리하고 참석자와 회의가 겹치지 않는 장기 실녹음을 추가해야 한다. 임베딩 결합 학습이나 실제 oracle 선택기는 실행하지 않았다.

## 단어 귀속과 사례

[attribution.csv](analysis/attribution.csv)는 AMI·NOTSOFAR의 단어 시작 순서 및 LibriCSS의 파일 내 발화 순서를 기준으로 한다. 영문·숫자 소문자로 정규화한 뒤 Levenshtein 정렬하고 반복 어구의 동점 삭제는 왼쪽에 둔다. 삽입·삭제·대체는 alignment_*.csv에 보존했다. 단일 스트림 ASR WER은 (S+D+I)/기준 단어 수다. 중첩 발화의 순서, 생략, 구두점·축약어, 문장 잘림에 민감하며 공식 다화자 WER과 비교하지 않는다. 정확히 일치한 단어에서만 녹음 전체 DER 매핑을 써서 ID 오귀속률을 계산했다. UNK도 오류다. 고유 명칭·반복어의 정렬 모호성이 있다. MTSD와 LOCATA는 검증된 단어별 전사를 연결하지 못해 제외했다.

OV20_session0은 기준 1,813단어 중 1,417개가 정확히 일치했다. 공통 WER 22.34%와 별개로 일치 단어 오귀속률은 Spatial 19.55%, Acoustic 70.36%, tracker 70.29%, Native 10.02%였다. 400 ms 보정은 귀속용 투표창의 끝을 정하며 실제 단어 시작이나 계산시간을 의미하지 않는다.

[Figure 4 (a)–(b)](../../figures/modal_comparison/v2/04_case_ab.pdf) · [Figure 4 (c)–(d)](../../figures/modal_comparison/v2/04_case_cd.pdf) · [선택 근거와 0부터 세는 인덱스](analysis/cases.csv). (a) 6–16번은 원문 첫 문장 후반에서 세 번째 문장 중간까지다. 반복 구절에서 IT SOUNDED DULL이 삭제된 정렬을 채택했다. 상단은 원 발화의 겹침을 시간 비례로, 아래는 같은 ASR 단어를 경로별로 정렬했다. (b) 398–406번은 libri_26과 libri_2843의 RTTM과 245.52초 초기화 경계다. ASR 단어의 화자는 추정이다. 추가로 선별한 (c)와 (d)는 기존 예시 뒤에서 세 단어씩 정확히 일치하는 경계 후보 중 57자 이하의 첫 조건 충족 사례다. (d)에서는 두 Context 경로 모두 He 다음 had에서 뒤늦게 바뀌었다. 번호는 행마다 독립이다.

## 시간과 레이어 검증

| Recording | Stage | Chunks | p50 ms | p95 ms | Over 240 ms | Over % | RTF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| task6_recording1 | frontend | 249 | 0.24 | 0.40 | 0 | 0.00 | 0.0011 |
| task6_recording1 | spatial | 249 | 3.34 | 3.72 | 0 | 0.00 | 0.0140 |
| task6_recording1 | acoustic | 249 | 5.13 | 5.78 | 0 | 0.00 | 0.0218 |
| task6_recording1 | context | 249 | 5.68 | 6.25 | 0 | 0.00 | 0.0241 |
| task6_recording1 | asr | 249 | 9.18 | 10.24 | 1 | 0.40 | 0.0450 |
| task6_recording1 | pipeline | 249 | 23.75 | 25.60 | 1 | 0.40 | 0.1067 |
| task6_recording1 | native | 249 | 10.82 | 13.43 | 0 | 0.00 | 0.0413 |
| OV20_session0 | frontend | 2514 | 0.23 | 0.39 | 0 | 0.00 | 0.0010 |
| OV20_session0 | spatial | 2514 | 3.33 | 3.62 | 0 | 0.00 | 0.0137 |
| OV20_session0 | acoustic | 2514 | 5.18 | 5.72 | 0 | 0.00 | 0.0220 |
| OV20_session0 | context | 2514 | 5.63 | 6.07 | 0 | 0.00 | 0.0234 |
| OV20_session0 | asr | 2514 | 9.28 | 10.25 | 0 | 0.00 | 0.0391 |
| OV20_session0 | pipeline | 2514 | 23.89 | 25.58 | 0 | 0.00 | 0.1001 |
| OV20_session0 | native | 2514 | 11.60 | 13.97 | 0 | 0.00 | 0.0492 |

[개별 청크](timings_ms.csv) 및 [확장 추론 시간](analysis/latency.csv). 동일 RTX 5080, CUDA 동기화, 비대기 처리다. 앞 표는 별도 재생으로 다운로드, 초기 준비, 의도적 대기, 로그 쓰기와 레이어 trace를 제외했다. 각 경로 시간은 인코더와 디코더를 포함한다. pipeline은 입력 읽기·공유 전처리·세 온라인 경로·공유 ASR·귀속을 포함하며 별도 Native와 대조 실행은 제외했다. Native는 동일 특징에서 확률과 진단 임베딩을 읽은 비용이다. RTF는 평균 처리 ms / 240이다. LOCATA 마지막 청크 248에서 전체 402.68 ms, ASR 388.21 ms가 관측됐다. 마지막 그룹 처리와 동시 발생했으나 원인은 확정할 수 없다. 수집 240 ms, 투표 보정 400 ms와 별개이며 모든 청크의 실시간 마감을 보장하지 않는다.

[레이어 관측](layers.csv) · [길이 변화](shape_states.csv) · [가중치 해시](model_hashes.csv) · [재생 로그](cuda_replay.log). 두 녹음에서 세 분기 활동과 reset 이력은 저장본과 같고 Native 확률의 최대 절대차는 0이었다. 7/8채널의 Spatial 토큰은 CLS 포함 232/265다. Q/K/V는 각각 4×256, FFN은 256→256→256, 잔차 후 정규화다. Nemotron은 8×64, RoPE, 512→2048→512 GELU, 정규화 후 attention 및 FFN과 각각의 잔차다. Acoustic은 3→18토큰, Context는 3→85(30번)→91(176번)이다. LibriCSS 259번 입력 88에서 다음 청크 3으로 초기화됐다. LOCATA는 실제 초기화가 없어 형상 확인에서만 200번 직전에 강제로 초기화했다. Native는 같은 시점에도 초기화하지 않았다. 인코더는 도착한 시퀀스 안에서 양방향으로 처리하며 다음 청크를 읽지 않는다. ASR은 우측 문맥 0의 별도 스트림이다. 관측은 지정 청크의 모듈 경계와 연산 trace 기준이며 JIT 내부 원시 연산, CUDA 커널 내부, 다른 녹음 전체의 모든 레이어를 측정한 것은 아니다.

## 재현과 검수

`bash review/run.sh`로 저장 실험을 다시 분석한다. [단계별 범위와 의존성](../../review/README.md), [입력 대조](input_verification.csv), [출력 해시](analysis/hashes.csv), [테스트 로그](tests.log)를 남겼다. 기존 13개 및 새 8개 테스트가 통과했다. 조건별 오류와 대조군의 개선·악화를 모두 보존했다. 최초 재생 프로세스가 종료된 뒤 전체 재시도 결과만 채택했다. 리포지터리 외부 배포나 원격 푸시는 하지 않았다.
