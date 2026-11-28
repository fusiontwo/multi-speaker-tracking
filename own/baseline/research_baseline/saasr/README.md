# Common-protocol target-speaker ASR table

`summary.csv` and `per_session.csv` are produced by `research_baseline/saasr_common.py` from the stored outputs of the official
DiCoW and Dixtral runs, with no new inference.

These are not published numbers, and they are not the official reproduction results; those are in `../../master_evaluation.csv`
and on the cards in `../BASELINE_CARDS.md`. The table puts both systems on one protocol. Both repositories ship the same scorer
(TS-ASR-Whisper `utils/wer_utils.py`, MeetEval concatenated minimum-permutation WER) and the same `whisper_nsf` normalisation.
A row is written only when the per-session reference word counts of the systems on that manifest are identical.

The cpWER and tcpWER (5 s collar) columns are computed by the official scorer. The official reproduction scores DiCoW by tcpWER
and Dixtral by cpWER.
