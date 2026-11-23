# Speaker coverage and recovery

[**Read the six-baseline overview and four main observation figures (PDF)**](review/main_figures.pdf) · [All figures at print scale](review/print_proof.png) · [Observations and publication review](review/publication_review.md)

| Figure | Question | Data |
|---|---|---|
| [1 · Six baselines](overview/A_evidence.pdf) | Do the audio front ends transcribe different turns exactly? | 32 overlapping NOTSOFAR turns in 16 meetings |
| [2 · Time-shift control](figures_main/B_overlap.pdf) | How much apparent coverage survives moving a third model’s tracks in time? | 6,677 shared misses at >75% overlap in NOTSOFAR |
| [3 · Unequal benefits](figures_main/C_participation.pdf) | Which speakers benefit from adding an oracle track choice? | 9,734 matched NOTSOFAR turns in 93 meetings |
| [4 · Geometry](figures_main/D_geometry.pdf) | How does moving an interferer change PATSE extraction? | Six simulated rooms, 48 room-angle measurements |
| [5 · Recovery by track coverage](figures_main/E_damage.pdf) | Which microphone transcript errors can local MCA correct? | 481 initially incorrect turns in four NOTSOFAR meetings |
| [S1 · Oracle ceiling](figures_supplementary/S1_recoverability.pdf) | Which additional information raises the ceiling? | 32 sampled track misses in four meetings |

[Paper motivation](review/paper_motivation.md) · [English captions](captions/english.md) · [Paired experiment design](design_sheets/paired_questions.md) · [Source and cluster-level data](data/) · [Validation](review/validation.json) · [Clean replay hashes](review/replay_sha256.csv)

## Reproduce

Run the following command from the baseline checkout. With the frozen input receipts and project environment available, it recomputes all six plates from saved predictions, paired room measurements and references, builds the reader and validates the outputs. An optional argument gives a fresh destination. To render from the packaged CSVs alone, run the two rendering commands under the comment below. The PDF and SVG are vector files. Each standalone chart has a matching 360 dpi PNG. All formats carry one numbered caption below the axes.

```sh
bash results/paper_figures_redesign/scripts/reproduce.sh /tmp/paper-figures-replay
.venv/bin/python results/paper_figures_redesign/scripts/check.py --compare-to /tmp/paper-figures-replay
# Rendering only, using the packaged CSVs and the project's Times New Roman installation
.venv/bin/python results/paper_figures_redesign/scripts/draw.py
.venv/bin/python results/paper_figures_redesign/scripts/publish.py
```

The frozen experiment paths are in the [SHA-256 source manifest](data/input_hashes.csv). The source archive includes data paths outside the Git repository. For moving the checkout, the archived meeting index contains original absolute paths. Set `PAPER_TIMES_DIR` to use an alternate directory with the verified Microsoft font files. The fixed bootstrap seed is 20261123. Input recordings, checkpoints and baseline code are only read. [Checkpoint identities](../paper_observations/00_inventory/checkpoints.csv)
