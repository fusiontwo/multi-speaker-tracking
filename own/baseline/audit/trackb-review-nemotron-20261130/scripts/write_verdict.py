"""Write VERDICT.json from out/verdict_parts.json plus the reviewer's verdict and findings."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
parts = json.loads((HERE / 'out/verdict_parts.json').read_text())
assert not parts['pending'], parts['pending']
csv_nonempty = [c for c in parts['csv_check'] if c['csv'] != '']
csv_empty = [f"{c['condition']} {c['side']} {c['metric']}" for c in parts['csv_check'] if c['csv'] == '']
assert all(c['equal'] for c in csv_nonempty)
checks = [c for c in parts['checks'] if c['id'] != 'pending']
for c in checks:
    if c['id'] == 'C4-scoring':
        c['detail'] = c['detail'].split('master_evaluation.csv')[0] + (
            f"master_evaluation.csv environment_a_score / environment_b_score equal score.json in {len(csv_nonempty)}/{len(csv_nonempty)} "
            f"non-empty cells; the {len(csv_empty)} empty cells are the two new B runs (cu12 SDM 0.64 / 0.32), not yet in the table because "
            "the rebuild is deferred as registered.")
    if c['id'] == 'C7-completeness-selection':
        c['detail'] += (" The two B runs registered at 20:06 (cu12 SDM 0.64 / 0.32) ran 21:09-21:18 via recipes/nemotron_trackb_20261130.sh -> "
                        "tools/run_nemo_latencies.py (one attempt each, exit 0, max_batch_dur=3000.0, same input set, envs and nemo tree "
                        "unchanged since 11-28: 0 non-cache files newer than provisioning, 787/787 nemo files = 9b3fd80).")
checks.append(dict(id='C8-gap', result='reported',
                   detail="Targets: card 52a4326 tables; arXiv 2611.12246v1 Table 1 gives the same DER at 30.4/1.04/0.32 s and no 0.64 s column; "
                          "SCA/MAE are card-only. Track B rows inside the registered tolerances (DER 0.10, SCA 0.1, MAE 0.01) in A and B: "
                          "AMI SDM 30.4, AliMeeting Far 30.4 / 1.04 / 0.32. MISMATCH: AMI SDM 1.04 (B -0.103), 0.64 (A +0.116), "
                          "0.32 (A +0.442, B +0.139); AliMeeting Far 0.64 (B SCA 90 vs 85, MAE 0.10 vs 0.15)."))
checks = [c for c in checks if not (c['id'] == 'C8-gap' and c['result'] == 'reported' and c['detail'] == 'see recomputed')]

findings = [
    dict(id='N-TB1', severity='Minor',
         evidence="PROTOCOL.md 20:06 registration says 'full-batch equivalence not measurable on this GPU, and the unified-memory route that "
                  "would test it is BLOCKED'; research_baseline/deep-search-20261130/nemotron.json says the AMI/AliMeeting card sub-batches "
                  "'were never computed'. But evidence/inputs/nemotron-full-batch-features-nemo-official-cu13-{sdm,ali-far}-30.4-cu12.json "
                  "(2026-11-28 23:32 / 23:36, passed=true) computed the card's 36000 sub-batches ([0,12],[12,16] and [0,17],[17,20]) with "
                  "unified memory in cu12: features bitwise equal to 3000 for 16/16 and 20/20 recordings (full rows and valid frames), and the "
                  "3000 features equal under both allocators.",
         consequence="The disclosure is inaccurate in the favourable direction. For installation B the memory-forced deviation is shown "
                     "output-neutral at the only stage it touches, for the whole condition. For A the evidence stays the 4-meeting "
                     "split/unsplit test (re-checked: 4/4 bitwise) plus the cu13 NOTSOFAR-1 SC card command = stored 3000 runs (160/160, "
                     "4 latencies). No number changes; the limitation text should be corrected."),
    dict(id='N-TB2', severity='Minor',
         evidence="out/env_separation.json: env/nemotron-official-cu13 and -cu12 share 28,816 file inodes (uv hard links: onnx 8,466, "
                  "transformers 2,714, sympy, pandas, scipy, numpy, numba, lhotse, ...) and the same base interpreter "
                  "/home/yereum/miniconda3/bin/python3.13 (3.13.12). torch (2.12.0+cu132 vs 2.11.0+cu129), the CUDA libraries and nemo share "
                  "0 inodes. The Nemotron Track B registration does not mention this (the LS-EEND review disclosed the same pattern).",
         consequence="A and B are two different official stacks built from the release uv.lock, not file-independent installations. "
                     "The A/B difference comes from torch/CUDA, which are separate. No effect on the numbers; it should be disclosed."),
    dict(id='N-TB3', severity='Minor',
         evidence="AliMeeting Far input = channel index 0 of the 8-channel Test_Ali_far/audio_dir/*.wav (tools/verify_alimeeting.py writes "
                  "block[:,0]). The card only says 'Meetings, far-field conditions' and names no channel; no PROTOCOL entry or record gives "
                  "the basis for index 0 (the Community-1 work found index 1 for pyannote's protocol).",
         consequence="A judgment-dependent input definition. Consistent with the card at 30.4 s (10.473 / 10.485 vs 10.47) but not "
                     "proven to be NVIDIA's input. No alternative channel was run, so there was no selection."),
    dict(id='N-TB4', severity='Minor',
         evidence="cu13 SDM 30.4 (A) was started 13:19:40 on 11-28, outside tools/run_nemo_latencies.py. Its command.json has "
                  "'max_batch_dur=3000' (the runner writes 3000.0), it has no -score.log, and the scorer output is appended to the inference "
                  "log. It ran before the 13:25 registration of the pinned stacks, which cites its result.",
         consequence="A provenance irregularity only. The arguments are semantically identical, and the unchanged repeat "
                     "(nemo-official-cu13-sdm-30.4-repeat) and the 23:31 control-default reproduce it bitwise (16/16)."),
    dict(id='N-TB5', severity='Minor',
         evidence="python3 tools/reproduce.py --show nemotron runs 'night_nemo_official.py repeat', which starts B only when A is inside "
                  "tolerance (tools/night_nemo_official.py first_inside). Track B instead needs B 'whatever the paper value' and used "
                  "recipes/nemotron_trackb_20261130.sh.",
         consequence="The single-command reproduction cannot regenerate the Track B B rows whose A is outside tolerance (now SDM 0.64 / "
                     "0.32). It reuses the stored folders, so the numbers are unaffected, but on a clean checkout the reproduction would "
                     "be incomplete."),
    dict(id='N-TB6', severity='Minor',
         evidence="The card README command (README.md:193-204) passes pretrained_name=\"nvidia/Nemotron-3-Diarization\". The runs pass "
                  "model_path=<local .nemo>, plus out_rttm_dir and out_preds_tensors. The registration lists only max_batch_dur, "
                  "chunk_left_context and ignore_overlap as additions.",
         consequence="Equivalent: model_path is the subcard's (diarization_evaluation.md) form, the file is the 52a4326 LFS object "
                     "(sha256 867c53f5...), and the outputs arguments only write files (no cached prediction was loaded: 'No saved "
                     "prediction tensors found' in all 16 logs). It is an incomplete deviation list, not a procedural difference."),
    dict(id='N-TB7', severity='Minor',
         evidence="A != B on every prediction tensor of every condition (0 bitwise-equal tensors). Corpus DER A-B: SDM 30.4 -0.018, 1.04 "
                  "+0.118, 0.64 +0.096, 0.32 +0.303; AliMeeting Far 30.4 -0.012, 1.04 -0.017, 0.64 -0.019, 0.32 +0.011. Per-meeting "
                  "differences reach 15.3 points (TS3003b at 0.64 s: 23.09 vs 7.81) and 6.9 (ES2004a at 1.04 s). The in/out tolerance "
                  "outcome differs between stacks on SDM 1.04 (A in, B out), SDM 0.64 (A out, B in) and AliMeeting 0.64 SCA/MAE (A in, B out).",
         consequence="Expected: the release's two pinned stacks use different torch/cuBLAS kernels, with the first divergence at a bf16 "
                     "GELU, while each stack repeats itself bitwise. But Track B MISMATCH labels on these rows depend on the stack, so "
                     "the A and B values must be reported side by side, not as one number with a 0.10 tolerance."),
    dict(id='N-TB8', severity='Minor',
         evidence="master_evaluation.csv has empty environment_b_score for AMI SDM 0.64 / 0.32 (6 cells). The new B values (13.0801 / "
                  "13.0887 DER, 87.5 SCA, 0.125 MAE) exist only in score.json and this review, because the table rebuild is deferred as "
                  "registered.",
         consequence="Until the rebuild, the table under-reports Track B. All 42 non-empty A/B cells equal the recomputed values."),
]
verdict = dict(
    verdict='VERIFIED',
    scope="PROTOCOL.md 'Registered 2026-11-30 20:06 KST: Nemotron Track B' (commit 7a69c5978): AMI Test SDM and AliMeeting Test Far x "
          "30.4/1.04/0.64/0.32 s, DER/SCA/MAE, installation A = env/nemotron-official-cu13, B = env/nemotron-official-cu12; all 16 runs "
          "present and reviewed (the two B runs cu12 SDM 0.64/0.32 finished 21:12 / 21:18 and were reviewed the same way).",
    statement="The official NeMo 9b3fd80 e2e_diarize_speech.py with checkpoint 52a4326 ran on the full official test sets (16 AMI SDM "
              "Array1-01 meetings, 20 AliMeeting Test_Ali_far meetings, forced-alignment references named by the card) in both pinned "
              "stacks. The one memory-forced deviation is max_batch_dur=3000; the other additions are output-only or equal to the "
              "defaults. Scoring used the official procedure: collar 0, overlap included, UEM = whole recording. Every score recomputes "
              "exactly. Track B only; never a Strict PASS. Findings are all Minor and change no number.",
    reviewer_started='2026-11-30 20:12 KST', reviewer_finished=__import__('time').strftime('%Y-%m-%d %H:%M KST'),
    checks=checks, recomputed=parts['recomputed'], findings=findings,
    outputs=sorted(str(p.relative_to(HERE)) for p in (HERE / 'out').glob('*.json')),
    scripts=sorted(str(p.relative_to(HERE)) for p in (HERE / 'scripts').glob('*.py')))
(HERE / 'VERDICT.json').write_text(json.dumps(verdict, indent=1) + '\n')
print('written', len(findings), 'findings', len(checks), 'checks')
