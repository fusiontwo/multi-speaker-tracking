# Manifest contract

`enrollment.csv` and `evaluation.csv` are canonical oracle records. The key is (meeting_id, utterance_id). The utterance ID is the zero-padded index in that meeting's original JSON transcript. Speaker letters identify participants within a meeting. The candidate mapping comes exclusively from enrollment and stays fixed.

The L, S and V directories contain materialized projections. Predictors accept an exact column allowlist and read only their own projection. L receives text and a JSON list of at most ten prior transcripts. S receives the ordered JSON list of seven paths. V receives one path. All sample IDs, times and durations are copied from the same records. Labels occur only in enrollment projections. Times in L are passed through to the CSV writer and excluded from the prompt.

`cohort_flow.csv` records inclusion counts for all meetings, including those with no eligible evaluation samples. `subsets.csv` stores pre-inference membership. Empty linguistic labels mean unassessed. `blind_review.csv` contains the information available to an independent text reviewer, including enrollment examples, previous text and the current utterance. A reviewer can enter a comma-separated set of plausible enrolled IDs and their reviewer identifier. Longer identity-ambiguous passages are eligible. A future independently annotated cohort should get a new output directory and lock before scoring.

From this directory, `sha256sum -c frozen.sha256` checks the frozen input tables. The build script refuses to replace differing manifests. Keep a fresh study directory for a changed protocol.

The offline subset builder uses the reference roster to attach the enrolled direction gap of the true speaker to each evaluation key. This reference join is required by the requested Spatial Ambiguity definition. The three inference programs have no subset-file argument and never load this join. The independent raw-prompt audit reconstructs the actual L prompt hashes and responses using the L projection and the frozen tokenizer.
