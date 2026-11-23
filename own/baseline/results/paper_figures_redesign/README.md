# Speaker coverage and recovery

[**Read the six-baseline overview and four main observation figures (PDF)**](review/main_figures.pdf) · [All figures at print scale](review/print_proof.png) · [Findings, implications and publication review](review/publication_review.md)

| Figure | Question | Data |
|---|---|---|
| [A · Six baselines](overview/A_evidence.pdf) | Which outputs connect a speaker to the words? | 32 highly overlapping NOTSOFAR turns |
| [1 · Overlap](figures_main/B_overlap.pdf) | When do diarizers miss the target speaker? | 22,117 turns in 93 meetings |
| [2 · Participation](figures_main/C_participation.pdf) | Who is missed within comparable turns? | 9,734 matched turns in 93 meetings |
| [3 · Geometry](figures_main/D_geometry.pdf) | How much does moving the interferer change target extraction? | Six simulated rooms, 48 paired room-angle measurements |
| [4 · Recovery and damage](figures_main/E_damage.pdf) | Which exact transcripts are gained and lost? | 61 turns in 18 meetings |
| [S1 · Oracle ceiling](figures_supplementary/S1_recoverability.pdf) | Which additional information raises the ceiling? | 32 sampled track misses in four meetings |

[Paper motivation](review/paper_motivation.md) · [English captions](captions/english.md) · [Design sheets](design_sheets/) · [Source and cluster-level data](data/) · [Validation](review/validation.json) · [Clean replay hashes](review/replay_sha256.csv)

## Reproduce

Run the following command from the baseline checkout. With the frozen input receipts and project environment available, it recomputes all six plates from saved predictions, paired room measurements and references, builds the reader and validates the outputs. An optional argument gives a fresh destination. To render from the packaged CSVs alone, run the two rendering commands under the comment below. The PDF and SVG are vector files. Each standalone chart has a matching 360 dpi PNG.

```sh
bash results/paper_figures_redesign/scripts/reproduce.sh /tmp/paper-figures-replay
.venv/bin/python results/paper_figures_redesign/scripts/check.py --compare-to /tmp/paper-figures-replay
# Rendering only, using the packaged CSVs and the project's Times New Roman installation
.venv/bin/python results/paper_figures_redesign/scripts/draw.py
.venv/bin/python results/paper_figures_redesign/scripts/publish.py
```

The frozen experiment paths are in the [SHA-256 source manifest](data/input_hashes.csv). The source archive includes data paths outside the Git repository. For moving the checkout, the archived meeting index contains original absolute paths. Set `PAPER_TIMES_DIR` to use an alternate directory with the verified Microsoft font files. The fixed bootstrap seed is 20261123. Input recordings, checkpoints and baseline code are only read. [Checkpoint identities](../paper_observations/00_inventory/checkpoints.csv)
