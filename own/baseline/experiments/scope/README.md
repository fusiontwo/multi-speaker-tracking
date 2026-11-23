# SCOPE feasibility study

The primary evaluation covers 60 consecutive ten-second decisions from six NOTSOFAR meetings. All six were previously exposed in the baseline project. The four fit meetings, three calibration meetings and six evaluation meetings have distinct meeting IDs. The registered protocol and final policy live in `results/scope`. The results apply to one array, one current-turn anchor per block, this action menu and a frozen Community-1 first pass.

## Reproduce

Run these commands from `own/baseline`.

```bash
bash scripts/independent_audit.sh verify
bash scripts/scope_feasibility.sh verify
bash scripts/scope_feasibility.sh verify --private
bash scripts/scope_feasibility.sh report
bash scripts/scope_feasibility.sh measure /path/to/new/scope-run
```

The public verification checks the study code, registrations, aggregate data, anonymous per-decision scores, figures and report. Private verification also checks the ASR, speaker embeddings, physical features and complete case records stored on the research machine. The report command regenerates the figure, tables and report from saved decisions. An independent timing run needs a fresh destination, the existing synchronized recordings and the cached model environments. Do not run a second producer on the same destination. The script runs each GPU stage in sequence. Raw counterfactual waveforms use about 192 MiB in a dedicated shared-memory directory. Its path can also be supplied through `SCOPE_SCRATCH` when running modules directly. The original audio and baseline weights are read-only inputs.

The run uses local Community-1 and Qwen2.5-3B-Instruct at the exact repository revisions in `inputs.json`, the frozen 10k SpatialNet checkpoint, official PhaseCoder and the cached faster-whisper-large-v3-turbo checkpoint. The launcher uses the existing research machine environments. Exact versions are recorded in `runtime.json`. `SCOPE_MODELS` overrides the parent directory containing the Community-1 and text models. The ASR path is the Hugging Face cache under the user's home. Wall-clock timings, policy time limits fitted from development timings, and timestamps can differ on a new host. The archived budget replays are the record of this run.

## Evidence

| File under results/scope | Content |
|---|---|
| protocol.json, endpoints.json | Recording selection, roles, decision deadline, hypotheses, dev-only amendment |
| inputs.json, runtime.json | Model and data hashes, package versions, hardware |
| frozen_policy.json | Dev-only weights, calibration thresholds, cost reserves and budgets |
| evaluation/detection.csv, A_events.json | Severe-error detection, fixed operating points and matched-FPR results |
| evaluation/verification.csv, B_events.json | Correct and incorrect speaker edits, missing flags and verifier decisions |
| evaluation/compute.csv, C_sessions.json, C_events.json | Costs, gains, damage, DER/WER, macro recall, tokens and policy choices |
| evaluation/judgment.json, evaluation/checks.json | Paired intervals, case IDs, endpoint decisions, prompt and cost audit |
| receipt.json | SHA-256 hashes of deliverables and machine-local evidence |

The aggregate WER is chronological single-stream WER with 10 s boundaries. Whole-block reprocessing can suppress other talkers. Diarization error saved uses a frozen common first-pass identity map. Ordinary DER uses a fresh optimal identity map per system and meeting. Recovered and damaged counts measure correctness of reference speaker activity. False-alarm changes also contribute to net error saved. Only the offline scorer and development fitting read reference labels. No policy sees later audio, unchosen ASR outputs or current ground truth.

One test meeting had two timing captures. Before scoring, the finalized runtime values were adopted after comparing all text, menus and estimates. A no-spatial ablation reserved time for a feature it did not run. Unreserving it changed zero decisions in the five budget replays. The implemented allowance is fully available at the start of each meeting with actual cost debited after each decision. The audit records this clarification to the original protocol wording.

The six frozen baseline weights and earlier audit records are verified independently by `scripts/independent_audit.sh verify`. This study uses Beyond DER only as a documented limited reproduction in that earlier audit.
