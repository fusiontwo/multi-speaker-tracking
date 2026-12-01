"""Re-audit SPATEX Strict 2026-12-01: assemble audit/reaudit-spatex/VERDICT.json from this audit's own outputs (out/a0*.json).
Numbers are copied programmatically from the recomputations; the judgement text is the auditor's.
Usage: python3 a08_verdict.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / 'out'
a01 = json.loads((OUT / 'a01_manifests_identity.json').read_text())
a02 = json.loads((OUT / 'a02_rebuild_sample.json').read_text())
a03 = json.loads((OUT / 'a03_doa_recompute.json').read_text())
a04 = json.loads((OUT / 'a04_tables.json').read_text())
a05 = json.loads((OUT / 'a05_env_inodes.json').read_text())
a06 = json.loads((OUT / 'a06_per_scene_falsification.json').read_text())
TOL = 0.10


def gate(metric, published, a, b, tol, basis, status=None):
    row = dict(metric=metric, published=published, A=a, B=b, diff_A=a - published, diff_B=b - published, tolerance=tol,
               inside_A=None if tol is None else abs(a - published) <= tol,
               inside_B=None if tol is None else abs(b - published) <= tol, recompute_basis=basis)
    if status:
        row['gate_status'] = status
    return row


def table_row(cond, metric):
    g = a04['gate']['%s | %s' % (cond, metric)]
    return gate(metric, g['published'], g['A'], g['B'], g['tolerance'],
                'evaluator table only (run_testsets without --detailed: no per-scene output exists); table == log final line == record; A table == B table')


def doa(inst, subset, off):
    return a03['runs']['%s %s %+d' % (inst, subset, off)]


per_scene = 'recomputed from per_sample.csv of A and B (500 rows each; drift re-derived per scene with the official geometry_aware_error_deg; label caches rebuilt on CPU byte-identical)'
conditions = []
c = dict(condition_id='spatex-17bb419231e73579', condition='4ch fixed (1_4ch_fixed, seg_2s, 500 scenes)', gated=[], reported=[])
c['gated'].append(table_row('4ch fixed', 'reference_scale_invariant_signal_noise_ratio_i'))
c['gated'].append(gate('Figure2_reference_SI_SNRi_dB', a03['fixed0']['A']['published'], doa('A', '1_4ch_fixed', 0)['SI_SNRi'], doa('B', '1_4ch_fixed', 0)['SI_SNRi'], TOL, per_scene))
c['gated'].append(gate('DOA_drift_deg', a03['fixed0']['A']['published_drift'], doa('A', '1_4ch_fixed', 0)['DOA_drift'], doa('B', '1_4ch_fixed', 0)['DOA_drift'], TOL, per_scene))
for m in ('delta_IPD_mean', 'delta_ITD_gccphat_mean'):
    c['reported'].append(table_row('4ch fixed', m))
c['all_gated_inside_A_and_B'] = all(r['inside_A'] and r['inside_B'] for r in c['gated'])
c['auditor_status'] = 'gate met in A and B; measurement verified (scene identity under the CE1 label only)'
conditions.append(c)

c = dict(condition_id='spatex-6d9b1c1a7c521169', condition='2-8 matched (3_var_match, seg_2s, 500 scenes)', gated=[], reported=[])
for m in ('reference_scale_invariant_signal_noise_ratio_i', 'reference_signal_noise_ratio_i', 'stoi'):
    c['gated'].append(table_row('2–8 matched', m))
c['gated'].append(gate('DOA_drift_deg', a03['matched']['A']['published'], doa('A', '3_var_match', 0)['DOA_drift'], doa('B', '3_var_match', 0)['DOA_drift'], TOL, per_scene))
for m in ('pesq_nb', 'delta_IPD_mean', 'delta_ITD_gccphat_mean', 'delta_ILD_mean'):
    c['reported'].append(table_row('2–8 matched', m))
c['reported'].append(gate('Pres_at_5_percent', a03['matched']['A']['published_pres5'], a03['matched']['A']['Pres5'], a03['matched']['B']['Pres5'], None, per_scene))
c['all_gated_inside_A_and_B'] = all(r['inside_A'] and r['inside_B'] for r in c['gated'])
c['auditor_status'] = 'gate met in A and B; measurement verified (scene identity under the CE1 label only)'
conditions.append(c)

for cid, e in (('spatex-18c7b341d8772d86', 5), ('spatex-48b93757a3b2f5aa', 10), ('spatex-1ae8bb6c607b5a19', 15)):
    ca, cb = a03['cue_errors']['A %d' % e], a03['cue_errors']['B %d' % e]
    basis = per_scene + '; |e| = mean of signed offsets -%d and +%d (main.tex:590)' % (e, e)
    c = dict(condition_id=cid, condition='4ch fixed, absolute DOA cue error %d deg' % e, gated=[
        gate('reference_scale_invariant_signal_noise_ratio_i', ca['published'], ca['SI_SNRi'], cb['SI_SNRi'], TOL, basis,
             status='inside on the substitute route (eval_doa_preservation); the registered eval_doa_mismatch cannot run on 85.pt; '
                    'adoption of the post-hoc command amendment is pending the user decision (record: "NOT a gate result until the user decides")'),
        gate('DOA_drift_deg', ca['published_drift'], ca['DOA_drift'], cb['DOA_drift'], TOL, basis)], reported=[],
        signed_offsets=dict(A=ca['signed_only'], B=cb['signed_only']))
    c['all_gated_inside_A_and_B'] = all(r['inside_A'] and r['inside_B'] for r in c['gated'])
    c['auditor_status'] = ('values inside in A and B; DOA drift gate met as registered; SI-SNRi gate NOT yet a registered gate result '
                           '(post-hoc command amendment awaiting the user decision)')
    conditions.append(c)

scene_identity = {
    'scope_note': ('Evaluated scenes = 1000 seg_2s scenes (500 1_4ch_fixed, 500 3_var_match). The only waveform-level author records '
                   'are two seg_6s demo scenes (fixed index 0, matched index 9); with seed 42 + index the seg_6s and seg_2s scenes of the '
                   'same index are DIFFERENT scenes (other crop draw, so other azimuth / RT60 / SIR / count; e.g. fixed index 0 azimuth '
                   '321.18 at seg_6s vs 212.58 at seg_2s). No evaluated scene was compared with an author waveform.'),
    'source_utterance': dict(
        compared=('seg_6s demo scenes only (2 scenes): built PCM within +-1 LSB of the authors\' published demo PCM (mixture 530 and 530, '
                  'target 106 and 187 samples differ by one step; author files tie to manifest source_hashes and to the per-mic demo WAVs '
                  'committed at 9d0cd2d5), which implies the same target/interferer utterances.'),
        implied=('all 1000 evaluated seg_2s scenes: same official code + recovered seed rule + same LibriSpeech test-clean roster. The '
                 'utterance draws precede the microphone-count draw, so the 3_var_match count fingerprint (500/500) checks the stream '
                 'position, not the utterance identities themselves; 1_4ch_fixed shares the pre-array draws with 3_var_match by construction.'),
        unverifiable='the utterance actually used in any evaluated seg_2s scene (the authors\' per-scene CSV has no utterance field).'),
    'segment_offset': dict(
        compared='seg_6s demo scenes only, implied by the +-1 LSB PCM equality (2 scenes).',
        implied=('evaluated seg_2s scenes: randint crop with the seg_2s max_start, before the count draw; consistent with the 500/500 '
                 'count fingerprint of 3_var_match (a different crop consumption would shift the stream).'),
        unverifiable='the crop offset of any evaluated seg_2s scene (seg_6s crops are different draws).'),
    'rir_room': dict(
        compared=('seg_6s demo scenes: RT60 and input SIR exactly equal to the published manifest values; room / RIR implied by the '
                  '+-1 LSB target PCM (every differing sample within 0.004 LSB of the rounding boundary, rebuilt here).'),
        implied='evaluated seg_2s scenes: RT60, room size, source distance and SIR are post-array draws, consequences of code + seed only.',
        unverifiable=('room / RT60 / SIR / source distance of every evaluated seg_2s scene in both subsets (no author per-scene datum); '
                      'check (i) compares them only with our own earlier metadata regeneration (same code), not with an author record.')),
    'geometry': dict(
        compared=('3_var_match seg_2s: microphone count 500/500 against the authors\' pact_full/3_var_match.csv (chance about 1e-422; the '
                  'released seed rule gives 73/500); seg_6s demos: count, geometry type and mic_xyz equal to the published manifest '
                  '(max error 0.0 m). 1_4ch_fixed: count is the constant 4 (no fingerprint).'),
        implied=('3_var_match seg_2s geometry type, spacing and coordinates (drawn at/after the count draw, no author datum); '
                 '1_4ch_fixed coordinates are fixed by the subset config (4 cm linear), so geometry there is fixed by construction.'),
        unverifiable='per-scene geometry type and coordinates of the 500 evaluated 3_var_match scenes.'),
    'target_reference_waveform': dict(
        compared='seg_6s demo scenes only: within +-1 LSB of the authors\' PCM16 (fixed 106 / 192000, matched 187 / 288000 samples differ).',
        implied=('evaluated seg_2s targets: same code + seed; the independent CPU rebuild in this audit reproduces 40/40 sampled seg_2s '
                 'scenes and both demo scenes byte for byte, so the files are what the rule produces; thread count changes about 0.07 % '
                 'of target samples by one LSB (1 vs 4 threads).'),
        unverifiable='every evaluated seg_2s target waveform against the authors\' (no author waveform for any evaluated scene).'),
    'rng': dict(
        compared=('seed rule seed = 42 + index: 3_var_match counts 500/500 against the authors\' CSV; demo seeds 42 (fixed index 0) and '
                  '51 (matched index 9) reproduce every published field and the PCM within +-1 LSB.'),
        implied=('1_4ch_fixed indices 1-499 follow the same rule (shared builder code and base seed 42, confirmed only at index 0 via '
                 'the demo); Python random / torch.Generator streams identical across library versions (earlier search finding).'),
        unverifiable='the authors\' actual seed function at build time (the released function is different and gives chance-level '
                     'counts); the authors\' thread / library state (+-1 LSB pattern differs from both our 1- and 4-thread builds).'),
    'falsification_check_score_based_not_identity_evidence': dict(
        description=('Post-hoc, score-based diagnostic run by this audit (NOT admissible as score-independent identity evidence): '
                     'per-scene SI-SNRi of the offset-0 eval_doa_preservation runs against the authors\' per-scene CSV.'),
        **{k: {kk: v[kk] for kk in ('corr', 'median_abs_diff', 'max_abs_diff', 'n_over_0p1', 'n_over_1', 'shifted_by_one_median_abs_diff')}
           for k, v in a06.items()},
        reading=('Per-scene agreement to a median 0.017-0.018 dB (correlation 0.9999) against 3.4-3.5 dB for a one-index shift: the '
                 'scenes are not grossly different from the authors\' in either subset, including 1_4ch_fixed, which has no '
                 'score-independent per-scene check. It cannot show equality.')),
}

checks = dict(
    manifests=dict(Testset=a01['manifests']['Testset'], demo_seg6=a01['manifests']['demo_seg6']),
    check_i=dict(note='compares the built meta with OUR OWN metadata-only regeneration (audit/spatex-strict-search-20261201/regen_metadata.py, '
                      'same official code and rule); a build-consistency check, not an author comparison',
                 equal={s: a01['check_i'][s]['equal'] for s in ('1_4ch_fixed', '3_var_match')}),
    check_ii={s: dict(n_valid_equal=a01['check_ii'][s]['n_valid_equal'], histogram=a01['check_ii'][s]['author_n_valid_histogram']) for s in ('1_4ch_fixed', '3_var_match')},
    check_iii={k: {r: {kk: a01['check_iii'][k][r][kk] for kk in ('differing', 'max_abs', 'author_file_matches_manifest_hash', 'author_pcm_equals_committed_per_mic_demo_wavs')}
                   for r in ('mixture', 'target')} for k in ('fixed', 'matched')},
    rounding_boundary=a02['demos'],
    independent_rebuild=dict(seg2_indices={k: v['indices'] for k, v in a02['seg2_sample'].items()},
                             all_identical={k: v['all_identical'] for k, v in a02['seg2_sample'].items()},
                             released_rule_control=a02['released_rule_control']),
    doa_runs={k: {kk: v[kk] for kk in ('SI_SNRi', 'DOA_drift', 'Pres5_percent', 'n_valid', 'summary_matches', 'record_matches',
                                         'drift_rederived_max_abs_diff')} for k, v in a03['runs'].items()},
    doa_A_equals_B=a03['A_equals_B'],
    tables_A_equals_B=a04['A_equals_B'],
    env_b=a05,
    timeline=dict(registration_commit='f89896e5c 2026-12-01 03:01:12', build_start='03:10:28', build_seg2_end='03:13:58',
                  identity_main_json='03:14:23', thread_control_json='03:18:55', label_cache_start='03:19:04',
                  first_gpu_output='03:22:00 (eval-A run_testsets 1_4ch_fixed table)', gpu_done='04:12:03',
                  collect_script_mtime='03:26 (after the A run_testsets tables and the eval_doa_mismatch failure existed)',
                  amendment_and_record='13:47 (all values known)', recipes_committed='333fbf5c2 13:47:57 (after the run; hashes in the record match)'),
)

findings = [
    dict(id='SPX-M1', severity='Major',
         title='Cue-error SI-SNRi (3 of 5 conditions) has no registered gate result yet; the documents disagree on its status',
         evidence=('Registration (f89896e5c) names eval_doa_mismatch for the +-5/10/15 deg cue errors; it stops at eval_doa_mismatch.py:53 '
                   '(KeyError; 85.pt has val_metrics={} and the script has no checkpoint argument, lines 157-170) in A and B. The record '
                   '(conditions[*].metrics, deviations[0]) says the substitute eval_doa_preservation values are "NOT a gate result until '
                   'the user decides" (gate_status NOT EVALUABLE AS REGISTERED), while PROTOCOL.md "Outcome 2026-12-01 13:47" calls the '
                   'amendment "registered now" and commit 333fbf5c2 says "all gated metrics of the 5 approved conditions inside". The '
                   'amendment was written at 13:47, after every value was known (GPU_DONE 04:12).'),
         substance=('Factually correct and free of selection by score: (a) eval_doa_mismatch cannot run unmodified on the released '
                    'checkpoint; (b) docs/DATA_AND_METRICS.md@9d0cd2d5 lines 84-91 and 105-106 give eval_doa_preservation with '
                    '--offsets -15 -10 -5 0 5 10 15 on 1_4ch_fixed for cue-error tests and say the released weights need explicit '
                    'checkpoint paths ("best" needs a full training checkpoint); (c) the eval_doa_preservation runs used were registered '
                    'before any result (for the cue-error DOA drift and "Figure 2 offsets"), one run per offset, all reported; no other '
                    'unmodified official route produces a number, so there was no choice between values. Two disclosures are missing: '
                    'the registration itself lists "Figure 2 offsets" under eval_doa_preservation (ambiguous registration), and the '
                    'substitute is a different numeric path from the registered tool (eval_doa_mismatch runs test_epoch with AMP float16 '
                    'by default, eval.py:126; eval_doa_preservation runs fp32, no AMP); effect about 0.01 dB, margins >= 0.090 dB.'),
         consequence=('Until the user adopts the amendment (and it is entered as post hoc), spatex-18c7b341d8772d86, -48b93757a3b2f5aa and '
                      '-1ae8bb6c607b5a19 are not Strict PASS, so SPATEX cannot be BASELINE READY. PROTOCOL.md, the record and the commit '
                      'message must use one status.')),
    dict(id='SPX-M2', severity='Major',
         title='Existing verdict code has no reported-only path: a None-tolerance metric blocks PASS',
         evidence=('tools/results.py:41-51 registered_tolerance returns None for delta_IPD_mean, delta_ITD_gccphat_mean, delta_ILD_mean, '
                   'pesq_nb and Pres_at_5_percent, so within() gives None (results.py:71-72). But tools/publish_protocol_audit.py:924-926 '
                   'asserts, for every metric row of a PASS condition, absolute_tolerance not empty; tools/master_evaluation.py:189-190 '
                   'asserts first/independent_within_tolerance is True for every metric of a PASS unit; tools/status_levels.py:114 '
                   'counts a condition as numerically inside only if every row is "True". The 14 empty-tolerance rows of the whole '
                   'master table are all SPATEX rows; no existing PASS has one. 4ch fixed has 2 and 2-8 matched has 5 such rows.'),
         consequence=('The premise "treated as reported-only under the existing verdict code" is wrong: the current code cannot emit PASS '
                      'for 4ch fixed or 2-8 matched (AssertionError). The registered rule (gate only registered metrics; the others '
                      'reported) needs a reviewed verdict-code change. Because verdict-code hashes are part of every REAUDIT fingerprint '
                      '(status_levels.py VERDICT_CODE), that change marks the four READY models "VERIFIED but stale" until reconfirmed.')),
    dict(id='SPX-M3', severity='Major',
         title='The short label overstates what was compared; it must say which scenes were checked against author records',
         evidence=('Label "recovered-rule scenes, equal to the authors\' at most up to PCM16 rounding, seed rule unpublished, post hoc". '
                   'The +-1 LSB comparison covers only the two seg_6s demo scenes, which are different scenes from the evaluated seg_2s '
                   'ones (fixed index 0: azimuth 321.18 / RT60 0.278 at seg_6s vs 212.58 / 0.165 at seg_2s). For the 1000 evaluated '
                   'scenes the only author datum compared is the 3_var_match microphone count (500/500); 1_4ch_fixed seg_2s has none '
                   '(constant 4). Check (i) compares with our own regeneration, not with the authors.'),
         consequence=('"Equal ... up to PCM16 rounding" reads as shown for the evaluated scenes; it is an upper bound inferred from code + '
                      'seed. With required_label_text the evidence does support the CE1 claim (consistent with every published author '
                      'datum, equality at most up to rounding, not proven).')),
    dict(id='SPX-M4', severity='Major',
         title='The post-hoc decisions are not yet in the registers the master table reads',
         evidence=('research_baseline/post_hoc_decisions.json has no SPATEX entry (record deviations[6] says so); '
                   'tools/publish_protocol_audit.py:541-545 writes protocol_verified "verified_post_hoc_disclosed" only when an adopted '
                   'decision exists, otherwise "verified". research_baseline/approved_scope.json has no "spatex" model entry (status_levels '
                   'readiness reports "no approved scope").'),
         consequence=('If the verdict code made the five conditions PASS now, the master table would label them protocol "verified" without '
                      'the post-hoc disclosure. CE1 (and the cue-error amendment, once adopted) must be entered as adopted post-hoc decisions, '
                      'and the 5-condition scope entered in approved_scope.json, before READY.')),
    dict(id='SPX-m1', severity='Minor',
         title='A = B bitwise is expected and limits what the pair proves',
         evidence=('Same RTX 5080, driver and CUDA 12.8 / cuDNN 91002; B is a byte copy of the same wheels from the same uv cache (0 shared '
                   'inodes, 0 multi-link files, freeze == lock 84421449...); both run the single official tree and the single checkpoint '
                   'file; inputs and batches identical. Every table value and every per_sample.csv are byte-identical (8/8).'),
         consequence=('The pair shows installation independence and run repeatability only; it gives no evidence about other GPUs, drivers '
                      'or the release pins (Python 3.8 / torch 2.4.1 vs 3.12 / 2.8.0 in both). Disclose with the result.')),
    dict(id='SPX-m2', severity='Minor',
         title='Gated table metrics cannot be recomputed per scene',
         evidence=('run_testsets was run with the README command (no --detailed), so no per-scene file exists for reference SI-SNRi '
                   '(4ch fixed, 2-8 matched), reference SNRi and STOI; tqdm postfixes are abbreviated running values.'),
         consequence=('These 4 gated values were checked at table level only (table == final log line == record; A == B). Margins are wide '
                      '(<= 0.0044 dB / 0.000005 STOI from the published values), so no gate depends on it.')),
    dict(id='SPX-m3', severity='Minor',
         title='4ch-fixed dITD / dIPD: the authors\' fixed export matches eval batch 2, not the release default 8',
         evidence=('evidence/inputs/spatex-golden-comparison.json: the 2026-11-28 CUDA batch-2 run equals the authors\' fixed dITD on '
                   '500/500 scenes (mean 5.0000004) and dIPD to a median 0.0003; the release-default batch-8 run here gives dITD 5.291667 '
                   'and dIPD 0.616182. For 3_var_match the authors\' export matches batch 8.'),
         consequence=('Reported-only metrics, gated values inside on both paths. The record attributes the dITD gap to the GCC-PHAT near-tie '
                      'effect; for 4ch fixed the batch size is the documented cause. Correct the explanation.')),
    dict(id='SPX-m4', severity='Minor',
         title='Deviations checked: none affects a gated value',
         evidence=('n_workers 0 (run_testsets / eval_doa_preservation defaults 4): SavedTSETestset has no random operation, loader order '
                   'kept. Thread control 1 vs 4 (spec said 1 vs default): reporting only, recounted here exactly (seg_2s mixtures 44,797 / '
                   '54,771 and targets 23,459 / 28,096 samples off by one LSB, none by more). OOM: 5 A runs failed in the first forward '
                   'pass (0/500), wrote no output, re-run with the unchanged command. eval_doa_preservation batch 2 / no AMP / cuda:0 are '
                   'its own argparse defaults (lines 979, 984, 983); the docs example uses --device cpu, so the DOA path is the CUDA '
                   'fp32 path, not the documented CPU one.'),
         consequence='Disclosure only.'),
    dict(id='SPX-m5', severity='Minor',
         title='Wording: "against the paper" for Figure-2 / DOA values',
         evidence=('Figure-2 SI-SNRi, 4ch-fixed DOA drift and the cue-error targets are the authors\' archived figure2_signed.csv values '
                   '(9f9f2b5; the paper\'s Figure 2 is a plot), the same values as the master table; PROTOCOL.md calls them "the paper".'),
         consequence='Say "authors\' archived Figure-2 CSV".'),
    dict(id='SPX-m6', severity='Minor',
         title='Recipes not committed before the run; collect script finished after first results',
         evidence=('Recipes were committed only in 333fbf5c2 (13:47); their file times (03:10-03:26) and the record hashes match. '
                   'collect.py (03:26) was written after the A run_testsets tables (03:22, 03:24) existed.'),
         consequence=('No effect found: this audit recomputed every value independently and agrees to <= 1e-12. Disclosure only.')),
]

verdict = dict(
    model='spatex', checkpoint='checkpoints/spatex_variable.pt (85.pt) sha256 99d873350c1346f6ded2bb1fc45c055381412b8f2d1bf1f2e4f2f7324896d815',
    official_tree='Wenanzhi/SPATEX 9d0cd2d5 (no tracked change, no untracked file; ignored experiments/ symlinks content-equal)',
    record='evidence/inputs/spatex-strict-20261201.json', auditor='independent fresh-context re-auditor, 2026-12-01', date='2026-12-01',
    verdict='NOT VERIFIED',
    verdict_summary=('Measurement verified: every gated and reported value recomputes from the outputs (DOA values per scene, table values at '
                     'table level), A = B, all 13 gated values of the 5 conditions are inside the registered tolerance in A and B (smallest '
                     'margin 0.0905 dB, cue error 10 deg SI-SNRi), scene identity checks (i)-(iii) ran before any evaluation output and '
                     're-run here, and an independent CPU rebuild reproduces the evaluated scenes. Not VERIFIED for Strict PASS / BASELINE '
                     'READY now because (SPX-M1) the cue-error SI-SNRi of 3 of the 5 conditions rests on a post-hoc command amendment that '
                     'the record itself leaves to the user decision, (SPX-M2) the existing verdict code cannot emit PASS for a condition '
                     'with un-toleranced rows, and (SPX-M3, SPX-M4) the post-hoc label is incomplete and not yet in the registers. '
                     'All four are decision, label or machinery items; none needs a new measurement.'),
    path_to_verified=['User decision adopting the cue-error command amendment (this audit finds its official basis correct and no selection '
                      'by score), recorded as post hoc in research_baseline/post_hoc_decisions.json together with CE1; PROTOCOL.md, the '
                      'record and the commit text aligned on that status.',
                      'Verdict-code change implementing "gate on registered metrics only, others reported" for these rows, reviewed, then '
                      'reconfirmation of the four READY fingerprints.',
                      'approved_scope.json entry for the 5 SPATEX conditions; the required label text carried in metric_notes / cards.',
                      'Fingerprint-bound re-audit (status_levels.py --fingerprint spatex) after those changes.'],
    conditions=conditions,
    scene_identity=scene_identity,
    checks=checks,
    findings=findings,
    required_label_text=(
        "SPATEX released variable-array model (85.pt), Strict reproduction on RECOVERED-RULE scenes (user decision CE1, POST HOC). "
        "The 2-s test scenes (4ch fixed, 2-8 matched; 500 each) were regenerated with the official builder (9d0cd2d5) using the "
        "unpublished seed rule seed = 42 + index, recovered by us, in place of the released one; the rule was adopted after "
        "recovered-seed scores had already been compared with the authors' per-scene results. The scenes are consistent with every "
        "published author datum but are NOT shown to be the authors' scenes: per evaluated scene only the 2-8 matched microphone count "
        "was compared (500/500); 4ch-fixed scenes have no per-scene author datum; the waveform comparison (+-1 PCM16 step, every "
        "differing sample within 0.009 LSB of the rounding boundary) covers only two published 6-s demo scenes, which are different "
        "scenes from the evaluated 2-s ones. Equality with the authors' scenes is therefore at most up to PCM16 rounding and is inferred, "
        "not verified. Cue-error SI-SNRi from eval_doa_preservation with signed offsets averaged (official docs), not the registered "
        "eval_doa_mismatch, which cannot run on the released checkpoint [post-hoc amendment; valid only once adopted by the user]. "
        "Installations A and B are byte-identical copies on one RTX 5080 with torch 2.8.0+cu128 (not the release pins), and agree bit for "
        "bit. dIPD, dITD, dILD, PESQ and Pres@5 are reported without a tolerance (dITD 5.29 vs 5.0 at the release batch 8; 6.26 vs 6.0)."),
)
(HERE / 'VERDICT.json').write_text(json.dumps(verdict, indent=1, ensure_ascii=False) + '\n')
print('written', HERE / 'VERDICT.json')
for c in conditions:
    for r in c['gated']:
        print('%-26s %-48s pub %.6f A %.6f B %.6f diff %+.6f tol %s in %s/%s' % (c['condition_id'], r['metric'], r['published'], r['A'], r['B'],
                                                                                 r['diff_A'], r['tolerance'], r['inside_A'], r['inside_B']))
