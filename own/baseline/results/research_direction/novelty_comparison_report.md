# 신규성 대조 | 화자 발견·재식별·공간 처리·문맥 교정

**후보 A와 B의 기본 알고리즘은 이미 구현·평가된 선행연구가 있다.** 증거가 여러 번 모이면 등록하는 방법, 포화된 슬롯을 분할하는 방법, 침묵 뒤 embedding으로 동일 인물을 다시 찾는 방법, TDOA와 음성 임베딩의 결합은 각각 직접 비교 대상이다. C의 채널 요청·중단과 D의 음향 조건부 LLM 교정에도 직접 선례가 있다. 현재 자료만으로 어느 후보의 신규성도 확정하지 않았다.

## 조사 범위

2026-11-23 기준 arXiv, ISCA Archive, IEEE/저자 공개 논문을 검색했다. 검색 축은 *lost/low-activity speakers, unknown-speaker registration, overlap diarization, varying speaker count, streaming speaker cache, spatio-spectral meeting diarization, communication-cost-aware microphone selection, sparse channel selection, directional extraction, acoustic-conditioned diarization correction, full-meeting speech LM*이었다. 2026년 10~11월에 공개된 직접 경쟁 preprint를 포함했다. 아래 성능·실험 범위는 해당 저자 결과다. 로컬 수치와 학습 코퍼스·단위가 다른 논문 사이의 우열은 계산하지 않았다. 원문 버전을 다시 확인할 수 있게 PDF digest를 남겼다. [원문 목록·근거 위치·SHA-256](literature_sources.csv)

### A. Missing Speaker Discovery

| 직접 관련 연구·근거 위치 | 입력 → 출력, 알고리즘과 동적 결정 | 저자가 실제로 시험한 범위와 우리 질문에 남는 점 |
|---|---|---|
| Yamaguchi, *Why Do Low-Activity Speakers Disappear…* (2026 preprint), Tables 2–4 | 고정 슬롯 활동·ref → overlap/merge/miss 등 실패 분해. 포화 슬롯 분할과 겹침 구제 수단의 결과·추가 화자 비용을 측정 | 681 eval 녹음, 별도 59개 calibration overlap pilot. **원인 분해와 훈련 없는 구제만으로는 기존 기여와 겹친다.** 미등록 화자를 실제 어레이에서 탐색해 어떤 시점에 내보낼 수 있는지가 쟁점이다. [원문](https://arxiv.org/abs/2611.19160) |
| Kwon et al., *Toward Accurate Speaker Inventories* (2026 preprint), §§3.1–3.2, 5.2–5.4, Tables 2–4 | 음성 구간 embedding → 알려진 ID/등록 보류/확정. 별도 후보 pool이 일관된 복수 관측을 모아 승인하고 필요한 출력은 지연 | 9개 자료의 count·DER·지연을 함께 평가. 이 보고서의 두 번 확인 후 birth 규칙은 novelty가 될 수 없다. 우리에게 추가로 필요한 증거는 단일 화자 임베딩이 기존 발화에 가려지는 순간의 대안 관측이다. [원문](https://arxiv.org/html/2610.11278v1) |
| *eDIAR* (2026 preprint), §§3–4, Tables 1–4, 29 | 슬롯 활동과 화자 embedding → 인원 제한 완화 diarization. 모든 슬롯이 사용되면 슬롯 내부 e-means 분할, 스트리밍에서는 제한된 수정 | 최초 방출과 수정 후 결과, 모델 head 변경 및 oracle-transcript cpWER를 분리. 포화 분할과 사후 등록만으로 차별화하기 어렵다. 기존 슬롯이 시간도 음원도 포착하지 못한 경우가 별도 표적이다. [원문](https://arxiv.org/html/2611.18529v1) |
| *S2SND-v2* (2026 preprint), §2, Figs. 1–2, Tables 1–2 | waveform과 이전 speaker query → frame activity 및 신원. speaker-adapted 음성 encoder, overlap-aware query masking, 늦게 등장하는 화자를 반영한 학습 | 8개 test set, 비오라클 VAD와 0초 collar. late arrival·겹침 대응 자체에 강한 대조군이 있다. 서로 동기화된 추가 마이크 관측의 순이득을 직접 보여야 한다. [원문](https://arxiv.org/abs/2610.34707) |
| *Beyond DER* (2026 preprint), counting·hybrid loss 실험 및 Table VI | 회의 음성 → 활동·인원. speaker-weighted gated loss로 학습하는 count 개선 | counting 편향을 보고한 원 연구. 차후 강한 모델에서 확인해야 하며 로컬 TA의 count 6 붕괴는 해당 연구의 성능 근거에서 제외한다. [원문](https://arxiv.org/abs/2609.27315) |

**가능한 차별점은 조건부다.** 이미 출력 중인 주화자의 설명으로 남는 다채널 성분이 실제 두 번째 음성이라는 것을 독립 마이크에서 검증해, 다른 화자의 활동을 보존하면서 잘못된 새 트랙을 줄일 수 있어야 한다. 확인할 때마다 같은 공간 신호를 재점수화하면 독립 증거가 생기지 않는다. 반사·확산 잡음·이동이 두 번째 사람처럼 보이는 경우를 음성 인벤토리 방식 및 분리 후 추적과 같은 예산으로 겨뤄야 한다. [로컬 신규 track의 첫 방출과 후속 정답](birth_events.csv)

### B. Persistent Speaker Re-identification

| 연구·근거 위치 | 입력 → 출력, 알고리즘과 동적 결정 | 검증 범위와 차별화 문턱 |
|---|---|---|
| Medennikov et al., *Streaming Sortformer* (Interspeech 2025), §3, Tables 1–2 | 음성 chunk → arrival-order ID 및 frame activity. 과거 화자를 대표하는 frame embedding을 cache에 보관·갱신 | 중첩 포함 DER와 latency 설정을 비교. 장기 cache 자체는 선행 기여다. sparse return에서 이미 맞은 ID에 개입할 조건을 별도 검증해야 한다. [원문](https://www.isca-archive.org/interspeech_2025/medennikov25_interspeech.pdf) |
| Kalkhorani et al., *Speaker Tracking* (2026 preprint), §II, Fig. 1, Table IV, Fig. 2 | 단·다채널 입력 → 분리된 화자별 음성과 track. 인접 segment는 overlap stitching, 불연속 재등장은 speaker verification과 memory로 연결 | DER·cpWER·count 및 모듈 ablation을 수행했다. separation+VAD+speaker memory의 단순 결합은 직접 중복된다. 공간 정보의 사용·거부 기준이 이 시스템보다 실제 ID를 더 보호해야 한다. [원문](https://arxiv.org/abs/2610.05693) |
| Cord-Landwehr et al., *Spatio-spectral diarization of meetings* (Interspeech 2025), §3, Tables 1–3 | 다채널 → TDOA 구간/공간 분리 → segment embedding clustering, cACGMM refinement. 위치와 목소리로 글로벌 ID 생성 | compact/distributed 어레이 및 반정적 위치 변화 비교. 저자는 연속 이동을 남은 과제로 제시한다. 로컬의 침묵 시간은 움직임의 정답이 아니며, 동일인 이동·서로 다른 사람이 같은 위치를 차지하는 대조가 필요하다. [원문](https://www.isca-archive.org/interspeech_2025/cordlandwehr25_interspeech.pdf) |
| *Surprise-Gated Memory for Live Speaker Diarization* (2026 preprint), §§3, 5–7, Tables 2–3 | frozen encoder → known/novel gate, episodic store와 주기적 consolidation. 같은 회의 내 재등장을 판정 | AMI 3회의·VoxConverse 5세션, 단일 seed. online 방출과 end-of-meeting consolidation을 구분한다. silence-invariant recall와 false novelty까지 직접 다뤘다. 메모리+재등장을 독자 기여로 내세울 수 없다. [원문](https://arxiv.org/abs/2611.20819) |
| *Nemotron 3 Diarization* (2026 preprint), Tables 1–2 | 오디오 stream → cache 기반 고정 슬롯 diarization. 정확도와 추론 처리율 비교 | RTFx의 하드웨어를 명시한다. GPU throughput만으로 단말 개입의 지연·전력 우위를 추론할 수 없다. 강한 KEEP 대조군이 필요한 이유다. [원문](https://arxiv.org/abs/2611.12246) |

다중 특징을 항상 평균하는 정책은 이번 장기 복귀에서 기존 NSD의 정답 4개를 잃었다. 유력한 대안 가설은 위치 정보가 신뢰 가능한 경우만 증거로 쓰는 것이지만, 실제 이동 대조와 강한 speaker verifier를 이기는 순이득을 아직 보이지 못했다. [동일 질의의 비교](pilot_summary.json)

### C. Speaker-aware Dynamic Spatial Processing

| 연구·근거 위치 | 입력 → 출력, 알고리즘과 동적 결정 | 검증 범위와 차별화 문턱 |
|---|---|---|
| *Communication-Cost Aware Microphone Selection* (ICASSP 2021), §2, Figs. 1–4 | 분산 mic 관측 → 추가 mic 요청/중단 → enhanced speech. 요청 penalty를 학습해 품질과 통신량 교환 | 요청된 데이터와 음질을 함께 측정. 동적 마이크 제어 자체는 선행 기여다. 화자별 정답 보존·유실 및 현재 등록 상태에 따른 순이득을 비교해야 한다. [원문](https://arxiv.org/abs/2011.07348) |
| Chen et al., *Scaling Sparsemax Based Channel Selection* (Interspeech 2021), Tables 2–3 | 다채널 특징 → 희소 채널 가중/선택 → ASR 단어열. 입력별 가중치가 달라짐 | Libri-adhoc 조건의 WER로 비교. 희소 attention의 가중치 0과 물리 마이크 취득·추론 비용 절약은 별도 지표다. [원문](https://www.isca-archive.org/interspeech_2021/chen21b_interspeech.pdf) |
| *Reference Channel Selection by Multi-Channel Masking* (2024), §III, Tables I–III | 멀티채널 mask를 결합한 한 신호 → enhanced speech. 학습 중 SI-SDR에 맞춰 목표 reference 조정 | SPEAR D4 시뮬레이션과 reference별 실험. 향상 신호의 최적 기준 채널과 특정 화자의 잃은 활동 복구는 endpoint가 다르다. [원문](https://arxiv.org/abs/2406.03228) |
| *SonicSieve*, Figs. 6, 10, 12 및 Table 2 | 음향 구조물로 방향성이 달라진 휴대폰 마이크와 사용자가 고른 sector → 방향별 추출 음성 | 물리 설계, 실환경, sector 해상도까지 평가. 제공된 방향을 잘 분리하는 것과 알려지지 않은 대상부터 자동 찾는 것의 차이가 있다. [원문](https://arxiv.org/abs/2504.10793) |
| PATSE 및 MCA-DCF-DS, 각각 방법·방위 조건 실험 / MC 분기와 최종 시스템 비교 | 제공 DOA → target waveform / 다채널 회의 → 등록·mask·MVDR·화자별 전사. 두 경로가 요구하는 추론 입력이 다름 | 로컬 NOTSOFAR에서 GT DOA를 공급하거나 MC 적응 결과를 합산하면 가짜 oracle 여지가 생긴다. 입력 계약·비용·화자 선택을 맞춘 경우만 비교한다. [PATSE](https://arxiv.org/abs/2606.29497) · [MCA-DCF-DS](https://www.isca-archive.org/interspeech_2026/niu26b_interspeech.pdf) |

새 제어 기여가 되려면 **고정 모델을 언제 실행할지 아는 oracle**보다 모델 종류까지 바꾸는 oracle이 더 개선할 여지가 있고, 정답 없이 그 차이를 실현해야 한다. 150초 cap의 순복구 차이는 4개이나 1,000초에서는 1개다. 입사각·위상·화자별 uncertainty로 이 차이를 예측했다는 근거는 없다. 단일 공간 신호 규칙은 18개 중 한 crop에서만 MC를 골랐다. [물리 입력과 선택](budget_inputs.csv) · [동일 예산 결과](budget.csv)

### D. Context-aware Speaker Reasoning

| 연구·근거 위치 | 입력 → 출력, 알고리즘과 동적 결정 | 검증 범위와 차별화 문턱 |
|---|---|---|
| Wang et al., *DiarizationLM* (Interspeech 2024), §3, Algorithm 1, Tables 1–2 | ASR 단어와 초기 speaker tag → LLM 교정 후 정렬한 speaker별 단어. 텍스트를 보고 귀속 변경 | Fisher·CALLHOME WDER 개선. 입력 전사에 존재하지 않는 실제 발화의 파형·트랙 생성 근거와는 다르다. [원문](https://www.isca-archive.org/interspeech_2024/wang24h_interspeech.pdf) |
| Kumar et al., *SEAL* (ICASSP 2025), §III, Figs. 1–3, Table II | speaker-tagged text와 음향 점수 → 음향 조건부 LLM과 constrained decoding → 교정 ID | 음향 conditioning과 환각 방지 제약을 실제 비교했다. acoustic+LLM 결합 자체는 기여가 아니다. 동일한 후보 행동과 허용 훼손에서 context의 추가 효과를 분리해야 한다. [원문](https://cdn.amazon.science/22/14/0ebc502745a5990284ca1f4b08dc/seal-speaker-error-correction-using-acoustic-conditioned-large-language-models.pdf) |
| *Speech Language Models for Full-Meeting Speaker Diarization* (2026 preprint), §§IV–V, Tables III–VII | 회의 음성 → speech tokens·순차 diarization 출력, speaker linking·중첩 관련 후처리 비교 | 연결 후 confusion 감소 및 다인 장시간 처리 제약을 진단했다. 문맥 모델이 단독으로 지속 신원을 복구한다고 가정할 수 없다. [원문](https://arxiv.org/abs/2609.23114) |
| *Interactive In-Meeting Speaker Correction with Human Feedback*, §§3–5, Table 2 | streaming ASR/diarization → 요약 → 사용자가 지시한 교정과 online enrollment | AMI와 모의 사용자 feedback을 포함한다. 사용자 감독을 추가한 문제와 본 연구의 무감독 회의 처리 조건은 구분한다. [원문](https://arxiv.org/abs/2509.18377) |

과거 SCOPE의 acoustic+spatial에 문맥 LLM을 더했을 때 동일 FPR에서 탐지 recall 차이는 0.0%p(95% 구간 −15.8~17.6). 다른 언어모델이나 모든 전사 교정의 부정적 결과로 일반화할 수 없지만 이번 후보에서 새 감독·새 endpoint의 독립 이득을 제시할 근거도 없다. D는 재실행하지 않았다. [기존 대조군과 추론 예산](../observations/scope_feasibility.md)
