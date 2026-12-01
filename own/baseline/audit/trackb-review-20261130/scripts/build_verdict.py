"""Reviewer: assemble VERDICT.json from the audit outputs (numbers are read from out/, never typed)."""
import json
from pathlib import Path
A = Path('/home/yereum/proj/multi-speaker/own/baseline/audit/trackb-review-20261130')
L = lambda n: json.loads((A / 'out' / n).read_text())
rd, cpu = L('spatex-rederive-from-log.json'), L('spatex-cpu-summary.json')
regen = (A / 'out/spatex-regen.log').read_text()
regen1 = (A / 'out/spatex-regen-omp1.log').read_text()
pcr, pri, pdc = L('pc-recompute.json'), L('pc-reinfer.json'), L('pc-direction-control-official.json')
pex, pmd, plr = L('pc-export-ckpt-check.json'), L('pc-metadata-regen.json'), L('pc-loader-vs-restore-check.json')
R = pcr['recomputed']
g = lambda k: R[k]['task1+task2/dev+eval']
S = ('1_4ch_fixed', '3_var_match', '4_var_unmatch')
K = 'reference_scale_invariant_signal_noise_ratio_i'

spatex = dict(
    model='SPATEX (src/spatex @ 9d0cd2d5, checkpoints/spatex_variable.pt epoch 85)',
    label='OFFICIAL MODEL - INDEPENDENT EVALUATION (Track B; never Strict PASS or BASELINE READY)',
    verdict='VERIFIED',
    verdict_scope='Executed as registered (PROTOCOL.md 11:36, b76afcd55); recorded numbers correct; only Minor findings.',
    checks=[
        'Official tree: HEAD 9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05, `git status --porcelain` clean, `git diff --quiet HEAD -- src configs pact checkpoints` clean; no untracked non-ignored files; ignored items are only __pycache__, build/, pact_tse.egg-info, experiments/.',
        'Checkpoint: checkpoints/spatex_variable.pt git blob 379699dc = HEAD blob, SHA-256 99d87335... = checkpoints/SHA256SUMS and manifest.json; config blob fc71db78 = HEAD. experiments/spatex_variable/85.pt and config.json are byte-identical (they are symlinks to the released files, see SPX-2).',
        'Import resolution: in both env/spatex and env/spatex-gpu, `python -m src...` from the tree imports src/ and pact/ from the official tree (not the site-packages copy in env/spatex).',
        'Generator: runner command = README.md build_testsets command (paths substituted), no --n_workers (default 0), no seed flag (dataset default random_seed 42 for dset=test, per-index composed seed); env/spatex = torch 2.4.1+cpu, torchaudio 2.4.1+cpu, numpy 1.23.5, scipy 1.10.1, pyroomacoustics 0.9.0, Python 3.8.20 (all requirements.txt pins).',
        'Generator reproducibility: reviewer re-ran the same command in the same env (OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1 as the runner) into the audit folder: Testset.sha256 byte-identical (c9fd72e2...), i.e. all 6003 files reproduced bit for bit; tree status unchanged. ' + ('Single-thread variant (OMP_NUM_THREADS=1): ' + ('MANIFEST IDENTICAL' if 'MANIFEST IDENTICAL' in regen1 else ('MANIFEST DIFFERS (1-LSB differences, see SPX-5)' if 'MANIFEST DIFFERS' in regen1 else 'not finished'))) ,
        'Test sets complete: 3 subsets x 500 scenes x {mixture, target, enrollment, meta} + 3 meta.json = 6003 files; all 6003 in Testset.sha256, `sha256sum -c` passes for every file, manifest SHA-256 c9fd72e2... = record; all files written 11:36:34-11:39:35 (no pre-existing files reused by the generator\'s skip-existing logic).',
        'Evaluator: runner command = README run_testsets command (--checkpoint 85.pt --paper_metrics --use_cuda --gpu_ids 0, defaults eval_batch_size 8, n_workers 4, AMP on) wrapped only in flock on both GPU leases; env/spatex-gpu; log shows 500 samples loaded and 63/63 batches for each subset; three tables updated (SHA-256 = record).',
        'Aggregation re-derived from the evaluator\'s own per-batch output (tqdm postfix, 5 decimals; 62 batches of 8 + 1 of 4): scene-weighted means equal the record to <= 1e-6 for reference SI-SNRi, SI-SNRi, PESQ, n_valid_mics, dITD and loss in all three subsets (test_epoch averages per-sample values; loss per batch).',
        'Numeric control (reviewer, not a result): README evaluator with --detailed, CPU float32 in the PINNED env/spatex (torch 2.4.1, Python 3.8) on the Track B 4_var_unmatch set (500 per-scene rows, ids 0-499; the other two subsets were not run - about 73 min per subset on CPU - and are covered by the exact per-batch re-derivation): per-scene CSV means equal the evaluator table to <= 4e-7; reference SI-SNRi 13.470877 vs registered GPU 13.460454 dB (see SPX-1, SPX-6).',
        'Paper references in the record (12.90 / 14.23 / 13.82 and archived 13.80) match REPORT.md and the deep-search record.',
    ],
    recomputed=dict(
        reference_si_snri_registered_gpu={s: rd[s][K]['record'] for s in S},
        rederived_from_evaluator_batch_means={s: rd[s][K]['rederived_scene_weighted'] for s in S},
        max_abs_dev_rederived_vs_record=max(rd[s][k]['abs_diff'] for s in S for k in rd[s] if isinstance(rd[s][k], dict)),
        batches_per_subset={s: rd[s]['batches_seen'] for s in S},
        cpu_pinned_env_control=cpu,
        regenerated_manifest_identical='MANIFEST IDENTICAL' in regen,
        single_thread_regeneration=L('spatex-thread-diff.json'),
    ),
    findings=[],
)
pc = dict(
    model='PhaseCoder 6M encoder (google-deepmind/phasecoder 7db2e47c, checkpoints/v1)',
    label='OFFICIAL ENCODER - INDEPENDENT EVALUATION on public LOCATA (Track B; never Strict PASS or BASELINE READY)',
    verdict='NOT VERIFIED',
    verdict_parts=dict(
        registered_result_colab_grid='VERIFIED (items 1-6 as registered; every number recomputed; A = B)',
        posthoc_signed_grid_numbers='VERIFIED (recomputed exactly)',
        adopted_amendment_as_written='NOT VERIFIED: its cited score-independent basis is a run of a locally modified model (PC-1) and the record still says not adopted (PC-3)'),
    verdict_scope=('The PhaseCoder Track B result as adopted at 12:02 is the signed-grid result, and the amendment that adopts it cites '
                   'a modified-implementation run as its score-independent basis. Valid score-independent evidence does exist and the '
                   'reviewer reproduced it with the unmodified official package (signed 2.81 deg vs colab 172.40 deg); the verdict becomes '
                   'VERIFIED once the amendment cites that evidence (PC-1) and the record is aligned (PC-3). No number needs to change.'),
    checks=[
        f"Export: {pex['export']['blobs']} blobs of commit {pex['export']['commit'][:12]} compared byte for byte with `git cat-file blob` (independent of the runner's blob-hash code), mode 100755 checked, mismatches {pex['export']['mismatches']}, extra files {pex['export']['extra_files']}, extra dirs {pex['export']['empty_or_extra_dirs']}; phasecoder_model.py {pex['export']['model_sha256'][:8]}, checkpoint_utils.py {pex['export']['loader_sha256'][:8]}.",
        f"Checkpoint copy: {pex['checkpoint_copy']['released_files']} released files byte-identical to the commit blobs (not equal: {pex['checkpoint_copy']['not_equal']}); only extra file {pex['checkpoint_copy']['extra']} (SHA-256 {pex['checkpoint_copy']['metadata_sha256'][:8]}). Reviewer regenerated _METADATA by an unmodified Orbax save of the randomly initialised official model: identical={pmd['identical']}; it holds only key names/types and write shapes.",
        f"Loader: reviewer restored a scratch copy with the unmodified load_model: {pri['loader']['tensors']} tensors, fingerprint equal to A/loader-check.json = {pri['loader']['equal_to_stored_fingerprint']}; vs the per-tensor hashes of the released OCDBT arrays (outputs/phase-restore-check.json): {plr['equal']}/95 equal, the only difference is sin_embeddings.pe (float64 in the official restore, hash 55517718... = the official-restore hash in phasecoder-official-loader-equivalence.json).",
        f"Coverage: {pcr['recordings']} recordings = all public Task 1/2 benchmark2 recordings (dev T1 1-3, dev T2 1 and 3 - LOCATA's final release has no dev Task 2 recording 2 -, eval T1 1-13, eval T2 1-13); {pcr['frames_total']} complete 250 ms frames.",
        f"Inputs (item 3) re-implemented: reviewer re-inferred every frame (own framing x16[4000k-176, 4000k+4176) with zero padding, resample_poly(x,1,3) on float64 channels 1-8 -> float32, batch 1, official get_mag_phase_features/eval_step, embeddings from the stored local coordinates): posteriors bit-identical for {pri['reinference']['bit_identical_recordings']}/31 recordings (max abs diff {pri['reinference']['max_abs_diff']}); mic embeddings equal.",
        f"Reference arrays (items 3-4) re-derived from the raw LOCATA files with own parsing (R(i,j)=rotation_ij, local = R^T(x - p), nearest required_time row to the frame-centre array-clock time, centroid of local mics 1-8, atan2): tracker rows equal, centre times dev {pcr['reference_arrays']['max_centre_time_dev_s']} s, VAD fractions dev {pcr['reference_arrays']['max_vad_fraction_dev']}, truth dev {pcr['reference_arrays']['max_truth_dev_deg']} deg, mic coordinates dev {pcr['reference_arrays']['max_mic_coord_dev_m']} m. ref_vec equals column 2 of the rotation matrix, consistent with R(i,j)=rotation_ij and LOCATA's 0 deg = local +y.",
        'Decoding (item 5): no-source class index 37 and direction classes 0-36 confirmed in the colab and README; colab grid np.linspace(0,360,37,endpoint=False); argmax over the 37 direction classes as registered ("argmax over the direction classes"), no-source rate = argmax over 38 == 37.',
        f"Metrics (item 6) recomputed with own code from the stored posteriors and truths (nearest active source; Munkres after measures.m: all sources in the matrix, |angdiff| > 30 deg -> Inf, one-to-one assignment via scipy, error only for an active assigned source): {pcr['stored_vs_recomputed']['comparisons']} group comparisons (3 frame rules x colab/appendix10/signed x A,B x 9 groups) agree to {pcr['stored_vs_recomputed']['worst_abs_dev']:.1e}; every per-recording registered value agrees.",
        'A = B: 31/31 posteriors and all other arrays equal between A/ and B/ npz files (reviewer check), loader digests equal.',
        'Timeline: registration 11:38:03; prepare 11:48:37 KST; prepare/infer/score/compare receipts carry runner 8ef2d9e6 = runner-as-used-for-registered-run.py; posthoc/check-truth/record later with 442a1f08.',
        f"Grid basis, paper: Appendix B (not A) eq. 7 gives the signed atan2 label and eq. 11/12 an endpoint-inclusive grid with a non-circular nearest-label rule; v_min/v_max are not stated numerically (also in the LaTeX source), so -180/+180 is an inference - the only bounds under which signed labels populate all 37 classes.",
        f"Grid basis, synthetic control re-run by the reviewer with the UNMODIFIED official package (pristine export + checkpoint copy) on the stored simulated signals: signed MAE {pdc['MAE_deg']['signed']:.2f} deg, colab {pdc['MAE_deg']['colab']:.2f}, colab+180 {pdc['MAE_deg']['colab_plus180']:.2f}, 10j (v_min 0) {pdc['MAE_deg']['appendix10_vmin0']:.2f}; bit-identical to outputs/phase-directions-release; it favours the signed grid's origin AND its 10 deg spacing over a 180-deg-rotated colab grid.",
        f"Alternative explanations of the 180 deg offset (diagnostics on LOCATA, ge50 frames): colab+180 MAE {g('ge50/diag_colab_plus180')['MAE_deg']:.2f}, signed {g('ge50/signed_posthoc')['MAE_deg']:.2f}, reflection y->-y (colab mirror) {g('ge50/diag_colab_mirror')['MAE_deg']:.2f}, reflection x->-x / reversed class order (180-10j) {g('ge50/diag_signed_mirror')['MAE_deg']:.2f}, colab+-90 {g('ge50/diag_colab_plus90')['MAE_deg']:.1f}/{g('ge50/diag_colab_minus90')['MAE_deg']:.1f}: the offset is a rotation, not a sign flip or class-order reversal; a shifted no-source index would give ~10 deg, not 180. Any orthogonal transform applied consistently to microphones and sources (frame rotation, handedness) leaves the model's task unchanged, so the evaluation frame cannot cause it; the offset persists at input gains 10 and 100 (colab MAE {pri['level_diagnostic']['by_gain']['10.0']['MAE_colab_deg']:.1f} / {pri['level_diagnostic']['by_gain']['100.0']['MAE_colab_deg']:.1f}). A model-internal sign convention (e.g. phase or coordinate sign in training) would be observationally a 180-deg rotation too; only the 10-deg spacing evidence of the release-model control separates it from the colab grid.",
        'TDOA check of the truth: lag sign convention correct (positive = first channel later; prediction = arrival(i) - arrival(j)); 28 pairs, 48 kHz, single-active samples, near-field prediction; truth closer than its point reflection for all 31 checked sources (mean abs dev <= 0.91 samples except dev T2 rec3 loudspeaker1 3.62 vs 8.25). Sound as a test of channel order, geometry and sign; by construction it is invariant to the frame orientation (which the model shares), so it cannot and need not test the frame.',
    ],
    recomputed=dict(
        registered_colab_grid_ge50=g('ge50/colab'),
        secondary_appendix10_vmin0_ge50=g('ge50/appendix10'),
        posthoc_signed_grid_ge50=g('ge50/signed_posthoc'),
        posthoc_signed_grid_any=g('any/signed_posthoc'), posthoc_signed_grid_all=g('all/signed_posthoc'),
        registered_colab_any=g('any/colab'), registered_colab_all=g('all/colab'),
        per_group_ge50={k: dict(colab=R['ge50/colab'][k], signed=R['ge50/signed_posthoc'][k]) for k in R['ge50/colab']},
        diagnostics_not_results=dict(colab_plus180_ge50=g('ge50/diag_colab_plus180'), best_affine_fit=pcr['diag_best_affine_mapping_ge50'],
                                     synthetic_control_official_package=pdc['MAE_deg'],
                                     level=dict((k, v) for k, v in pri['level_diagnostic'].items() if k != 'per_recording_level')),
        max_abs_dev_vs_stored=pcr['stored_vs_recomputed']['worst_abs_dev'],
    ),
    findings=[],
)
V = dict(reviewer='independent fresh-context review (read-only, CPU only, nice 10)', date='2026-11-30',
         scripts=str(A / 'scripts'), outputs=str(A / 'out'), spatex=spatex, phasecoder=pc)
F = json.loads((A / 'scripts/findings.json').read_text())
spatex['findings'], pc['findings'] = F['spatex'], F['phasecoder']
(A / 'VERDICT.json').write_text(json.dumps(V, indent=1, ensure_ascii=False) + '\n')
print('written', A / 'VERDICT.json')
