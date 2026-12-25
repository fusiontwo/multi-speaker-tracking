# PhaseCoder와 Nemotron의 화자 구별 실험

[실험 보고서](../logs/phase_only/REPORT.md)와 [수치 원본](../logs/phase_only/analysis/)에 각 녹음과 조건을 정리했다. 논문에는 아래 PDF를 사용한다. 같은 이름의 SVG는 텍스트를 편집할 수 있고 PNG는 PDF 렌더링 결과다. SVG를 편집할 때에는 Times New Roman이 설치되어 있어야 한다.

## Figure 1 — Same-speaker discrimination

[PDF](modal_comparison/01_embedding_auc.pdf) · [SVG](modal_comparison/01_embedding_auc.svg) · [PNG](modal_comparison/01_embedding_auc.png)

*Cosine-based speaker discrimination on single-speaker windows. Markers show the mean across speaker pairs and lines span the 10th to 90th percentiles. The dashed line marks chance.*

[화자쌍별 입력](../logs/phase_only/analysis/pair_auc.csv)을 사용했다. Spatial은 원본 PhaseCoder 출력, Acoustic은 현재 청크만 넣은 Nemotron 15층, Context는 기본 캐시를 이어간 마지막 정규화층 출력이다. 128개 이하의 단독 발화 청크를 화자마다 시간순으로 균등 추출하고 2.4초 이상 떨어진 청크끼리 비교했다. 가로선은 화자쌍 사이의 분포다. 녹음 간 신뢰구간을 나타내지 않는다. LOCATA는 화자쌍 하나의 점만 표시한다. WOLF는 정답이 없다.

## Figure 2 — Delay separation and Spatial AUC

[PDF](spatial/02_delay_separation.pdf) · [SVG](spatial/02_delay_separation.svg) · [PNG](spatial/02_delay_separation.png)

*PhaseCoder discrimination versus the difference in measured end-to-end array delays. Each point represents two non-host speakers from one Multi-Talker-SD recording.*

[입력 표](../logs/phase_only/analysis/delay_vs_auc.csv)의 110개 화자쌍을 사용했다. x축은 두 화자의 대표 도착 시간차를 서로 뺀 절댓값이다. 16 kHz에서 한 샘플은 62.5 µs다. 28개 마이크 쌍에서 측정한 상관을 어레이 양끝 기준 시차로 환산했다. 각 세션에서 이동하는 진행자를 제외했다. 빨간 점선은 AUC 0.5다. 파란 원은 dis, 빈 삼각형은 pre를 가리킨다.

## Figure 3 — Context readout

[PDF](context/03_context_der.pdf) · [SVG](context/03_context_der.svg) · [PNG](context/03_context_der.png)

*Diarization error with the native eight-slot stream and the windowed ID tracker on the same recordings. The tracker changes cache capacity, reset policy and ID assignment together.*

[원래 슬롯](../logs/phase_only/analysis/native_context_der.csv)과 [기존 추적기](../logs/phase_only/analysis/metrics.csv)의 전체 녹음 DER을 비교했다. 연결선은 같은 녹음의 두 조건을 잇는다. 두 조건 모두 입력은 240 ms, 미래 청크는 0개, 활동 임계값은 0.5다. 캐시와 ID 처리 방식이 동시에 다르므로 초기화만의 효과를 뜻하지 않는다.

## Figure 4 — Word attribution case study

[PDF](modal_comparison/04_case_study.pdf) · [SVG](modal_comparison/04_case_study.svg) · [PNG](modal_comparison/04_case_study.png)

*Speaker labels for consecutive ASR words. (a) Spatial misses the first change and Acoustic misses the second. (b) The windowed tracker changes IDs within one speaker’s turn near a reset. Native slots retain the speaker label.*

[원본 단어와 ID](../logs/phase_only/analysis/case_words.csv)를 순서대로 사용했다. 열은 발화 길이에 비례하지 않는다. 열마다 첫 단어의 모델 출력 스텝 시각을 초 단위로 표기했다. 한 행 안에서 같은 ID가 연속되면 합쳐 그렸다. 행 간 같은 번호는 동일인이라는 뜻이 없다. 빨간 UNK는 화자를 부여하지 못한 단어다. Native slots는 Context에 대한 별도 대조군이다.

- Figure 4 (a)는 LibriCSS의 `meeting_info.txt`에 포함된 연속 3개 발화에서 단어열을 대조했다. 두 발화가 일부 겹쳐 있어도 선택한 어구의 원문 화자를 특정할 수 있다.
- Figure 4 (b)는 MTSD dis에서 RTTM상 229.981–246.691초의 libri_26과 248.559–256.404초의 libri_2843 발화를 사용했다. 단어별 정답은 제공되지 않아 첫 조각 출력에서 400 ms를 뺀 시각에 유일하게 활성인 정답 화자를 표시했다. 단어 자체는 ASR 가설이다. 245.52초는 모델 캐시를 초기화한 청크 경계다.

## 원고 배치

Figure 1–3의 폭은 3.49인치, Figure 4는 7.05인치다. [생성 코드](analysis_code/render.py)는 숫자를 CSV에서 다시 읽고 PDF의 글꼴을 검사한다. 각 그래프를 별도 파일로 배치할 수 있다. 본문에는 `\Cref{fig:case}~(a)` 형태로 참조한다. 실제 원고 파일은 이번 작업에 포함되지 않았다.

## 최종 검수

- Figure 1을 기준으로 두 팔레트를 렌더링해 비교했다. 파란색 Spatial, 주황색 Acoustic, 청록색 Context를 채택했다. 마커 형태와 ID를 함께 사용해 흑백에서도 구별하도록 했다.
- 네 PDF를 다시 PNG로 렌더링해 글자 잘림, 범례와 눈금, 단위, 바깥 여백, 네 변이 닫힌 검정 0.8 pt 테두리와 사례의 두 패널 순서를 확인했다. PDF의 Times New Roman 글꼴 포함 여부와 SVG 테두리도 도구로 확인했다.
- 6개 녹음의 정답 지표, MTSD 110개 화자쌍, 사례의 단어와 ID를 원본 표와 대조했다. [실험 보고서](../logs/phase_only/REPORT.md)에서 네 그림을 모두 참조한다. 최종 논문 템플릿에 삽입한 상태의 검수와 하드웨어·시스템 흐름 검수는 이번 범위에 포함되지 않는다.
