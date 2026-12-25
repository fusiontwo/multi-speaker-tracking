# Online diarization and word attribution

All plots, diagrams and tables are available as vector PDF, editable SVG and 360 dpi PNG. The two tables also have UTF-8 CSV and LaTeX fragments. [Paper placement](proofs/paper_width.pdf) uses 3.49 or 7.05 inches. [Widescreen slides](proofs/placement.pptx) repeat the headings of the integrated table and put each case on a separate slide.

## Tables

**[Table 1. Dataset and recording characteristics](tables/table1_recordings.pdf)**
The first six rows cover the scored original recordings, followed by eleven extension recordings and a supplemental WOLF excerpt. Duration gives the scored time. For WOLF, eight manual MLF tracks span 271.98–320.00 s of wolf_6. The unscored wolf_4 recording is retained in the run logs. Overlap is the fraction of speech time with two or more active speakers. MTSD uses simulated room impulse responses. LibriCSS uses loudspeaker replay. Separate files from the same LibriCSS session are related observations. [Detailed metadata](../logs/three_models/analysis/recordings.csv) include channel order, source durations, discarded samples and annotation rules.

**[Table 2. Online diarization performance by recording and system](tables/table2_performance.pdf)**
Lower is better. Bold values identify the lowest unrounded error in each recording and column. Within each scoring interval the assignment is fixed and scoring includes silence and overlap with zero collar. JER uses a separate maximum-IoU assignment. A dagger marks recordings with more than eight reference speakers. Context Model (Nemotron) uses the eight simultaneous speaker activity outputs of its streaming head. Spatial Model (PhaseCoder) and Acoustic Model (Nemotron) use pretrained features and custom single-speaker assignment. These are experimental configurations. The [WOLF supplement](../logs/three_models/analysis/supplement_scores.csv) uses only the annotated excerpt after streaming from time zero. The [60 s sensitivity analysis](../logs/three_models/analysis/supplement_sensitivity.csv) includes the preceding 11.98 s. Both are excluded from pooled results.

## Figures

**[Figure 1. Speaker discrimination by embedding](modal_comparison/01_embedding_auc.pdf)**
Markers indicate the mean pairwise ROC AUC for the six original labeled files. Horizontal segments span the 10th to 90th percentiles across eligible speaker pairs. Counts in parentheses give the number of pairs. These segments describe variation across pairs. The dashed vertical line denotes chance. Each probe uses reference-pure 240 ms intervals separated by at least 2.4 s. Acoustic Model (Nemotron) receives isolated chunks here. Context Model (Nemotron) retains its preceding memory.

**[Figure 2. Delay separation and spatial discrimination](spatial/02_delay_auc.pdf)**
Each point represents one of 55 non-host speaker pairs per MTSD recording. The horizontal variable is the absolute difference between the speakers’ estimated delays from microphone 1 to microphone 8, in samples at 16 kHz. The vertical variable is pairwise ROC AUC for Spatial Model (PhaseCoder). Ordinary waveform correlation is used only for this diagnostic. The dashed horizontal line marks chance.

**[Figure 3. Conditional error coverage](modal_comparison/03_complementarity.pdf)**
In each panel, the denominator is time when the named model predicted an incorrect set of speakers. A marker shows the percentage of that time when the indicated alternative was exactly correct. The analysis pools 16 labeled files after excluding development. Short and long split at one second. Change and return cover the first second after a speaker change or reappearance following at least 60 seconds of absence, restricted to single-speaker frames. Coincident markers are offset vertically. These are opportunities for an oracle selector. [All directional denominators and joint outcomes](../logs/three_models/analysis/pooled_pairs.csv) are reported separately by sample.

**[Figure 4. Exclusive correct word assignments](modal_comparison/04_unique_matches.pdf)**
Exactly one model assigns all four matched words to the correct identities in each panel. Each row groups consecutive words by the original output ID. Arrows give recording-wide matches. Matching outline colors denote the same reference speaker within a recording. Red underlines mark attribution errors. UNK means no assignment. Horizontal word positions have equal width. The two time lanes show reference word spans for AMI and full utterance intervals for LibriCSS. ASR emission times are distinct from onset times.

**[Figure 5. Complementary and shared word errors](modal_comparison/05_joint_errors.pdf)**
In (d) each word has at least one correct assignment, but no single model assigns every word correctly. In (e) every assignment is wrong. The selection rule is the first eligible four-word match in manifest order, with two words on either side of a change and a fixed recording-wide assignment. [Candidate windows](../logs/three_models/analysis/candidates.csv) and [word evidence](../logs/three_models/analysis/cases.csv) retain original IDs and indices.

## Architecture diagrams

- **[Spatial Model (PhaseCoder)](architecture/spatial_model_architecture.pdf)** uses separate magnitude and phase features, microphone positional encoding, five post-norm blocks and a 256-dimensional readout. The beamformer is used for activity detection. The gate controls assignment of the pooled embedding.
- **[Acoustic Model (Nemotron)](architecture/acoustic_model_architecture.pdf)** extracts block 15 for identity. The classifier after block 31 supplies the activity gate. Online pooling uses up to 18 tokens. Isolated trials use three.
- **[Context Model (Nemotron)](architecture/context_model_architecture.pdf)** concatenates memory and current embeddings on the token axis. The final normalized representation feeds both the diagnostic tap and the activity head. Official memory selection and the eight-column current readout use the same logits.

The waveform and spectral thumbnails summarize LibriCSS OV20_session0 at 6.72–6.96 s. Speaker activity shows the three locally numbered tracks active during 5–9 s. Each row represents one output ID, with simultaneous bars indicating overlap. The common ASR emitted “wait” at 6.81 s. Its speaker vote covers 6.17–6.41 s. IDs are local to each model. The three illustrations use the same audio. Token strips, beam patterns and clusters are schematic.

Shapes omit the batch dimension. LN denotes layer normalization. Solid arrows carry data and dashed arrows control assignment. The lower panels expand one residual block and the model-specific feature or activity computation. The arrival-order cache and FIFO have capacities of 264 tokens each. Overflow moves 222 FIFO tokens to the cache, with score-based selection when the cache exceeds capacity. [Hook traces](../logs/three_models/layers.csv) and [cache states](../logs/three_models/shape_states.csv) cover seven- and eight-channel inputs.

The [illustration sampler](../study/architecture_example.py) uses the project frontends. Its small cached arrays let the [diagram generator](../study/architecture.py) render without the original WAV. The [activity tracks](../logs/three_models/OV20_session0/activity.npz) and [word labels](../logs/three_models/OV20_session0/words.csv) are read directly at render time.
