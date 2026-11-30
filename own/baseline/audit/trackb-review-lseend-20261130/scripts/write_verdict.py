"""Assemble VERDICT.json from the reviewer's outputs (out/*.json) and the findings written below."""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1]
O = D / 'out'
rc = {s: json.loads((O / f'recompute_{s}.json').read_text()) for s in ('test', 'dev')}
it = {s: json.loads((O / f'independent_truncated_{s}.json').read_text()) for s in ('test', 'dev')}
un = json.loads((O / 'unmodified_rerun_compare.json').read_text())
prep = json.loads((O / 'unmodified_rerun_prepare.json').read_text())
env = json.loads((O / 'env_independence.json').read_text())
registered = {'test': 21.21262, 'dev': 21.56796}
paper = {'test': 20.76, 'dev': 20.97}

recomputed = {}
for s in ('test', 'dev'):
    off = rc[s]['official_metrics_py']
    ind = it[s][f'lseend-native-{s}']
    recomputed['AMI eval (test)' if s == 'test' else 'AMI dev'] = dict(
        official_metrics_py_gen_ref_A=off['A']['DER_percent'], official_metrics_py_gen_ref_B=off['B']['DER_percent'],
        components_A=off['A']['components'], equals_stored_score_json_A=off['A']['equals_stored'],
        equals_stored_score_json_B=off['B']['equals_stored'],
        independent_frame_counter_official_100ms_grid=ind['DER_percent'], independent_counts=ind['totals'],
        independent_frame_counter_full_wav_length=rc[s]['independent_frame_counter']['DER_percent'],
        registered=registered[s], paper=paper[s],
        difference_to_paper_pp=round(off['A']['DER_percent'] - paper[s], 5),
        official_test_step_preliminary_DER_percent_reviewer_rerun=(100 * float(un[s]['printed_preliminary_DER'])
                                                                   if un[s]['printed_preliminary_DER'] else None))

checks = [
    dict(id=1, name='Official code', result='PASS', evidence=(
        'Scored runs: src/lseend at adcdde13 (git HEAD), working tree = commit + patches/lseend-real-checkpoint.patch only for '
        'train_dia_fintun_real.py (reviewer applied the patch to the commit blob: byte-equal, sha256 da58a54d...); test step '
        'train/oln_tfm_enc_dec_spk_pit_on_the_fly.py and metrics.py equal the commit (8b78a2b5..., 4979bcaa...). The only other '
        'tracked change, sad_post_process.py:61, is not imported by the raw path. The patch renames dec.attractor_decoder.layers. '
        '-> dec.layers. exactly as streaming_infer_dia.py:128-129 does (plus map_location=cpu, .get("state_dict") and removal of a '
        'line that is a no-op on this defaultdict checkpoint). Reviewer re-ran the UNMODIFIED first release abb1e53 (git archive, '
        f'{prep["tracked_files"]} files equal to the blobs, no extra files) on all 34 meetings in installation B: '
        f'test {sum(1 for v in un["test"]["per_recording"].values() if isinstance(v, dict) and v["A"])}/16 and dev '
        f'{sum(1 for v in un["dev"]["per_recording"].values() if isinstance(v, dict) and v["A"])}/18 logits bit-identical to the '
        'stored A and B logits and to the equivalence record. Lightning overlays = uv --no-deps --target installs of '
        'locks/lseend-lightning-overlay.txt (pytorch-lightning 1.8.2 as pinned by the release requirements.txt, torchmetrics 0.10.3, '
        'tensorboard 2.11.0, ...); all 14 dist RECORDs verify, no official module shadowed, no base-env package shadowed: dependency '
        'provision only, no code patching.')),
    dict(id=2, name='Checkpoint', result='PASS', evidence=(
        f'models/lseend/ami.ckpt sha256 {prep["checkpoint_sha256"]}, 49,977,074 bytes = locks/direct.json; Drive id '
        '1Zbc-8fXr_9kydjYS5SAeIaYDr6O1Ik74 = the README link for AMI Dev/Eval; git blob 303155da... = the recorded third-party '
        'copy; zip root = init_ckpt file name of the released ami_infer.yaml:22; 229 float32 CPU tensors, old decoder key names. '
        'Drive metadata not re-fetched (no network).')),
    dict(id=3, name='Real new inference in two installations', result='PASS (with Minor wording finding LS-3)', evidence=(
        'All h5, npy, recordings.json, segments, utt2spk, reco2dur of A and B are byte-identical (34/34); runs at different times '
        '(A 2026-11-26 08:35-09:05, B 11:17-11:59) with different interpreters/overlays, distinct tfevents/PIDs. Reviewer\'s own '
        're-run of the unmodified release reproduces the logits bit for bit. But A and B share '
        f'{env["shared_inodes"]["A_site&B_site"]} site-packages inodes and {env["shared_inodes"]["A_overlay&B_overlay"]} overlay '
        'inodes (uv hard links), the same CPython 3.10.22, source tree, checkpoint file and /usr/bin/ffmpeg; no symlinks; every '
        'RECORD verifies.')),
    dict(id=4, name='Evaluator', result='PASS', evidence=(
        'README "4. Evaluation" names metrics.py; README:35 no collar and no median filter for AMI. Reviewer scored the stored h5 of '
        'A and B with the pinned metrics.py gen_ref (DiarizationErrorRate(collar=0, skip_overlap=False), threshold 0.5, median 1, '
        '10 ms labels from the release KaldiDiarizationDataset) on a re-created Kaldi dir: identical DER and component counts to '
        'score.json for both runs and splits; an independent numpy/Hungarian frame counter gives the same counts once the release\'s '
        '100 ms grid truncation is applied. h5 T_hat equals sigmoid(stored logits) bit for bit (gen_h5_output.py formula).')),
    dict(id=5, name='Coverage', result='PASS', evidence=(
        'test 16/16 and dev 18/18 meetings of the BUT AMI-diarization-setup lists (2509d89; = AMI Full-corpus-ASR eval/dev) in '
        'recordings.json, h5, preds and wav.scp of both runs; no duplicates, nothing extra; raw Mix-Headset sha256 = manifest = '
        'Edinburgh mirror record (evidence/inputs/ami-both-ihm-edinburgh.json, 34/34).')),
    dict(id=6, name='8 kHz input', result='PASS as disclosed (with Minor finding LS-4)', evidence=(
        'ffmpeg 6.1.1 (/usr/bin/ffmpeg) -af aresample=8000:resampler=soxr -c:a pcm_s16le from the 16 kHz Edinburgh Mix-Headset WAV '
        '(recipes/lseend_ami.py prepare()); reviewer re-created all 34 files: sha256 equal to recordings.json of A and B. Disclosed as '
        'the open Strict blocker 1 (UNKNOWN) in PROTOCOL 14:13 and lseend.json. Not changed after 2026-11-26 although the upstream SoX '
        'control gave lower values (kept diagnostic). It was introduced at the package rebuild f6e6617eb (2026-11-25 22:58) after a '
        'pre-reset pipeline had measured 21.93 % (test) with scipy resample_poly(1,2); no reason recorded.')),
    dict(id=7, name='Label not misleading', result='PASS with Minor disclosures (LS-1, LS-2)', evidence=(
        'MISMATCH holds under the README evaluator, which the first author also names as the final scorer (FS-EEND issues #5 '
        '2023-10-26 and #14 2024-12-03). The same official run prints test/preliminary_DER 20.736 / 21.051 (100 ms), inside 0.10 of '
        'the paper; that coincidence is disclosed in master_evaluation.csv and root_cause_report.md but not in the Track B entry.')),
]

findings = [
    dict(id='LS-1', severity='Minor', evidence=(
        'The Track B entry (PROTOCOL.md 14:13, lseend.json track_b_implementation, OPEN_MODELS.md row) does not say that the same '
        f'official run prints test/preliminary_DER {recomputed["AMI eval (test)"]["official_test_step_preliminary_DER_percent_reviewer_rerun"]:.5f} / '
        f'{recomputed["AMI dev"]["official_test_step_preliminary_DER_percent_reviewer_rerun"]:.5f} (100 ms labels; reviewer rerun), '
        'within 0.10 of 20.76 / 20.97, and its blocker list shortens deep-search blocker 4 ("reference_collar_overlap_uem_scorer: '
        'PARTIAL ... which scorer and label resolution produced Table VII remains unstated") to "reference PARTIAL".'),
        consequence=('The MISMATCH is specific to the README evaluator; the 10 ms vs 100 ms resolution alone is about 0.48 / 0.52 pp. '
                     'Not a reason to change the label (closeness is not evidence; README and author statements name metrics.py), '
                     'but the Track B row should carry one sentence with both facts so the label is not read as "the released '
                     'model cannot reach Table VII".')),
    dict(id='LS-2', severity='Minor', evidence=(
        'The registration calls the evaluator "README evaluator (metrics.py ...)". The literal README commands cannot run '
        '(gen_h5_output.py and metrics.py __main__ hard-code /mnt/home/liangdi paths; metrics.py __main__ uses collar=50 frames and '
        'median 11 and ignores --median/--preds_dir). The runs call the official gen_ref function with the README:35 AMI settings and '
        'write h5 with the gen_h5_output.py formula (disclosed in audit/lseend-divergence/REPORT.md rows 9-10, not in the Track B entry).'),
        consequence='Wording: "official metrics.py gen_ref with the README\'s AMI settings (collar 0, median 1)".'),
    dict(id='LS-3', severity='Minor', evidence=(
        f'env/lseend and env/lseend-independent site-packages share {env["shared_inodes"]["A_site&B_site"]} of '
        f'{env["A_site"]["files"]} files by inode, the overlays {env["shared_inodes"]["A_overlay&B_overlay"]} of '
        f'{env["A_overlay"]["files"]} (uv hard links from one cache); both use the same uv CPython 3.10.22 binary, the same '
        'src/lseend tree (same patched file), the same checkpoint file and /usr/bin/ffmpeg. The project\'s DiCoW rule (P2A-m3, '
        'P2B-m3) would not count this as "other files". All RECORD hashes verify.'),
        consequence=('"Two separately provisioned installations" overstates independence: A = B shows run-to-run determinism of '
                     'identical content, not independent copies. The reviewer\'s unmodified re-run from a separate exported tree '
                     'closes the source-tree part. Reword, e.g. "two separately created venvs from one lock (uv hard links, shared '
                     'interpreter, tree, checkpoint, ffmpeg)".')),
    dict(id='LS-4', severity='Minor', evidence=(
        'ffmpeg soxr first appears in recipes/lseend_ami.py at f6e6617eb (2026-11-25 22:58). Before the reset, '
        'own/baseline/results/audit_16/confirm_20261125/ls_2025_test.json (commit 6d2779a17, 2026-11-25 05:08) had measured AMI '
        'eval DER 21.927 % with scipy resample_poly(raw, 1, 2). The package records no reason for the change and does not mention '
        'that earlier value.'),
        consequence=('The conversion was chosen after an earlier conversion\'s score was known (the first soxr score came later, '
                     '2026-11-26). It cannot have produced the MISMATCH (the earlier value is further from the paper), but it is '
                     'a judgment-dependent input choice and should be disclosed with the Track B value.')),
    dict(id='LS-5', severity='Minor', evidence=(
        '"only the key rename" (registration): patches/lseend-real-checkpoint.patch also adds map_location="cpu", '
        'state.get("state_dict", state), and removes the official line torch.load(...)["state_dict"] (a no-op here because the '
        'released file is a defaultdict(float)). The official tree also carries the sad_post_process.py:61 edit and untracked '
        '__pycache__ (not used by the raw path).'),
        consequence='Behaviour-neutral (bit-identical to unmodified abb1e53, re-run by the reviewer); wording only.'),
]

verdict = dict(
    verdict='VERIFIED',
    scope=('LS-EEND Track B, PROTOCOL.md "Registered 2026-11-30 14:13 KST" (commit 5c6f67a01): AMI eval (test) and dev, mixed '
           'headsets, 8 kHz, no median filter; oracle-SAD rows excluded. Label: OFFICIAL IMPLEMENTATION - VERIFIED, RESULT MISMATCH. '
           'Never a Strict PASS or BASELINE READY.'),
    reviewer=('fresh-context reviewer, 2026-11-30, CPU only (CUDA_VISIBLE_DEVICES empty), nice 10, <= 2 threads per process, '
              'read-only on the package and .artifacts; scratch under the session scratchpad; no commit'),
    summary=('Every element of the registered basis was checked and holds: official code (adcdde13 + behaviour-neutral checkpoint-'
             'key patch; the unmodified first release abb1e53 re-run by the reviewer gives bit-identical logits on all 34 meetings), '
             'released checkpoint 5b1df8f0..., A and B outputs byte-identical, README evaluator re-run on the stored outputs giving '
             'exactly 21.21262 / 21.56796, all 16 + 18 meetings, the 8 kHz input re-created bit for bit and disclosed as unknown '
             'relative to the authors. No Critical or Major finding. Five Minor wording/disclosure findings (LS-1..LS-5); none '
             'changes a number or the label.'),
    checks=checks,
    recomputed=recomputed,
    findings=findings,
    unmodified_release_rerun={s: {k: v for k, v in un[s].items() if k != 'per_recording'} for s in ('test', 'dev')},
    environment_independence=dict(shared_inodes=env['shared_inodes'], record_summary=env['record_summary'],
                                  files={k: env[k]['files'] for k in ('A_site', 'B_site', 'A_overlay', 'B_overlay')}),
    files=dict(scripts=sorted(str(p.relative_to(D)) for p in (D / 'scripts').glob('*.py')),
               outputs=sorted(str(p.relative_to(D)) for p in O.iterdir())),
)
(D / 'VERDICT.json').write_text(json.dumps(verdict, indent=1, ensure_ascii=False) + '\n')
print(json.dumps(dict(verdict=verdict['verdict'], recomputed=recomputed), indent=1))
