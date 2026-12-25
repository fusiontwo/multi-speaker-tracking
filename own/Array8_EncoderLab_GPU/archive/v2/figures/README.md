# 화자 구분 논문 자료 · v2

[한국어 검증 보고서](../logs/review_v2/REPORT.md) · [표와 지표 원본](../logs/review_v2/analysis/) · [생성기](../review/render.py) · [논문 폭 검수본](proofs/paper_width.pdf) · [16:9 배치 검수본](proofs/placement.pptx)

각 PDF와 같은 이름의 SVG는 텍스트 편집용, PNG는 360 dpi 배치용이다. PPTX는 렌더링한 이미지의 배치 검수용이며 개별 도형 편집은 SVG를 사용한다. 처음 두 그래프는 3.49인치, 나머지는 7.05인치다. 아래 영문 캡션은 본문 삽입용이다.

## Tables

**Table 1. Dataset and recording characteristics.** Each row represents one continuous recording. Overlap is the fraction of speech time with two or more active speakers. The WOLF duration denotes processed audio only. MTSD dis was used during development.

[Base](tables/v2/01_datasets_base.pdf) · [Additional recordings](tables/v2/01_datasets_extension.pdf) · [CSV and LaTeX](tables/v2/)

**Table 2. Online diarization performance by recording and system.** IDs count speakers with positive activity. Error rates are percentages. Single-speaker and overlap scores retain the recording-level DER mapping. Overall DER includes false alarms during silence. Native slots serve as a control. WOLF lacks timed labels. Overlap scores are undefined without overlap.

[Base](tables/v2/02_online_der_base.pdf) · [Additional recordings, part 1](tables/v2/02_online_der_extension_1.pdf) · [Part 2](tables/v2/02_online_der_extension_2.pdf) · [CSV and LaTeX](tables/v2/)

## Figures

**Figure 1. [Speaker discrimination in single-speaker windows](modal_comparison/v2/01_embedding_auc.pdf).** Markers show mean pairwise ROC AUC at a minimum separation of 2.4 s. Lines span the 10th to 90th percentiles across valid speaker pairs. Counts appear in parentheses. These ranges describe within-recording variation. The dashed line marks chance.

**Figure 2. [Spatial discrimination and measured delay](spatial/v2/02_delay.pdf).** Absolute differences in estimated end-to-end array delays are measured in samples at 16 kHz. Each MTSD recording contributes 55 non-host pairs. The dashed line marks chance.

**Figure 3. [Windowed and native Context outputs](appendix/c0a8f00009/context/03_context_der.pdf).** Historical comparison of windowed tracking and native output slots under the original scoring convention. Appendix only.

**Figure 4. [Attribution at two speaker changes](modal_comparison/v2/04_case_ab.pdf) and [contrasting outcomes](modal_comparison/v2/04_case_cd.pdf).** The upper lanes show timed reference intervals. Blocks repeat shared ASR words under row-local IDs, aligned by word order. Triangles indicate missed boundaries and open circles indicate extra boundaries. (a) LibriCSS includes a deleted phrase. (b) MTSD speaker labels are estimates at emission minus 400 ms. The dashed line marks a cache reset. (c) Spatial and Acoustic detect a change missed by both Context paths. (d) All systems miss the first word of a new turn. These selected examples are descriptive.

**Figure 5. [Pairwise complementarity](modal_comparison/v2/05_complementarity.pdf).** Each bar partitions speech frames by exact agreement with the reference speaker set after global mapping. Rows list the first and second systems. Panels separate single and overlapping speech in the original evaluation set and the extension. Percentages are time-weighted and rounded. Small segments are left unlabelled. MTSD dis and WOLF are excluded.

**Figure 6. [Spatial path](architecture/v2/spatial.pdf).** PhaseCoder produces a 256-dimensional vector per chunk. Delay-and-sum beamforming and Silero gate activity independently of the identity embedding. The positional-order control is excluded from the main path.

**Figure 7. [Acoustic path](architecture/v2/acoustic.pdf).** Layer 15 supplies the prototype vector. A parallel activity head uses the final layer. Isolated windows contribute three tokens, while online pooling spans up to eighteen.

**Figure 8. [Context path](architecture/v2/context.pdf).** A separate Nemotron stream concatenates cached and current embeddings along time. The tracker links local slots after resets. The native control uses a larger continuous cache and returns eight slots directly. Dashed edges denote control flow.

## 검수와 재현

- 프로젝트 루트에서 `bash review/run.sh` 실행. 원시 자료와 기존 대조군이 모두 있는 환경에서 수치와 그래프를 재생성한다. [환경과 범위](../review/README.md) 참조.
- [기준 버전 보관본](appendix/c0a8f00009/)은 2026-12-25 작업 도중 기존 그림 파일이 워킹트리에서 사라져 기준 커밋의 figures 트리를 별도로 추출한 것이다. 보관본의 상대 링크와 생성기는 원래 커밋에서 사용한다.
- Figure 1로 두 팔레트를 비교해 기존 파랑·주황·청록을 유지했다. Native는 보라, 오류·우연 기준은 빨강이다. Figure 5의 색상은 경로 자체가 아닌 범례의 배타적 정오 조합이다. 기호, 빗금 및 텍스트로 구별한다.
- 0.8 pt 닫힌 그래프 축과 흰 배경, Times New Roman 보통·굵은 글꼴 포함, SVG text, 표 단위와 매핑, 캡션과 번호, 사례 ID 및 단어 복원, 실측 레이어 크기, 1·2단과 슬라이드의 여백·잘림을 검수했다. 데이터 흐름의 차원은 화살표 양쪽 상자에 표시했다. 체크리스트 01–14를 적용했다. 실제 학회 원고가 제공되지 않아 본문 참조와 삽입 폭은 보고서·검수본 기준이다.
