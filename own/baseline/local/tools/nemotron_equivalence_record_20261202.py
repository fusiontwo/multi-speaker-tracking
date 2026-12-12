"""Nemotron NEM stream record (PROTOCOL.md "Registered 2026-12-02 10:10 KST: Nemotron patch equivalence vs unmodified default path
(NEM)"): writes evidence/inputs/nemotron-equivalence-20261202.json from
  - .artifacts/outputs/nemotron-equivalence-20261202/equivalence-summary.json (tools/nemotron_equivalence_20261202.py summarize),
  - .artifacts/outputs/nemotron-equivalence-20261202/code-diff/ (tools/nemotron_equivalence_diff_20261202.py),
  - the registered paper-faithful record evidence/inputs/nemotron-paperfaithful-20261202.json (A = cu13, B = cu12, as registered),
  - stored RTTMs of A, B and the torch 2.8.0+cu128 runs (per-recording speaker counts; CPU only, no inference),
  - the earlier check / end-to-end records of the paper-faithful track (what they compared).
CPU only.  python3 tools/nemotron_equivalence_record_20261202.py
"""
import hashlib
import json
import os
from pathlib import Path

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
OUT = root/'outputs/nemotron-equivalence-20261202'
PF = root/'outputs/nemotron-paperfaithful-20261202'
TOL = dict(DER_percent=0.10, SCA_percent=0.10, speaker_count_MAE=0.01)  # tools/results.py registered_tolerance (DER_*, SCA .10; MAE .01)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tol(metric):
    return 0.01 if metric == 'speaker_count_MAE' else 0.10


def n_speakers(rttm, end):
    found = set()
    for line in open(rttm):
        f = line.split()
        if len(f) >= 8 and f[0] == 'SPEAKER' and float(f[4]) > 0 and float(f[3]) < end and float(f[3]) + float(f[4]) > 0:
            found.add(f[7])
    return len(found)


def counts(run):
    """uid -> (reference count, hypothesis count) over the whole recording (NeMo _count_speakers_in_manifest_region with the
    manifest region = whole recording: a speaker counts when one of its segments has positive overlap with the region)."""
    out = {}
    for line in (run/'audio.jsonl').read_text().splitlines():
        r = json.loads(line)
        uid, end = Path(r['audio_filepath']).stem, r['offset'] + r['duration']
        out[uid] = (n_speakers(r['rttm_filepath'], end), n_speakers(run/'rttm'/f'{uid}.rttm', end))
    return out


def runs_for(channel, latency):
    o = root/'outputs'
    env = {'A': o/f'nemo-official-cu13-{channel}-{latency}', 'B': o/f'nemo-official-cu12-{channel}-{latency}', 'torch280': o/f'nemo-{channel}-{latency}'}
    if channel == 'nsf-sc':
        env.update(A=o/f'nemo-card-card-default-cu13-{channel}-{latency}', B=o/f'nemo-card-card-default-cu12-{channel}-{latency}')
    if channel == 'nsf-mhm':
        env.update(A=PF/f'card-default-cu13-{channel}-{latency}', B=PF/f'card-default-cu12-{channel}-{latency}')
    if (channel, latency) == ('ali-near', '30.4'):
        env.update(B=PF/f'trackb-cu12-{channel}-{latency}')
    if (channel, latency) == ('sdm', '30.4'):
        env.update(torch280=o/'nemo-independent-sdm-30.4')  # the torch 2.8.0 primary at 30.4 s is the tiled run (nemo-sdm-tiled)
    return {k: v for k, v in env.items() if (v/'rttm').is_dir() and (v/'score.json').is_file()}


# Causes per failing (condition, metric, stack). Fixed categories from the brief; evidence named per entry.
CATEGORIES = ('cuda_pytorch_stack', 'gpu_architecture', 'precision', 'feature_extraction', 'speaker_count_threshold',
              'official_postprocessing', 'scoring', 'dataset_channel_selection')
COMMON_EXCLUSIONS = {
    'feature_extraction': 'EXCLUDED: features bitwise equal across cu13/cu12 (first differing operation is a bf16 GELU in the encoder, '
                          'evidence/inputs/nemotron-first-divergence-ops-nemo-official-cu13-sdm-30.4-EN2002b.json) and across the 3000, card '
                          'and patched compositions (check-<stack>-<channel>, 10/10); the CPU featurizer is never used',
    'precision': 'EXCLUDED as a deviation: bf16 and compile_encoder=false as in the card command in every stack (the model is precision-'
                 'sensitive, NeMo PR #16276, but no run here differs from the card in precision)',
    'official_postprocessing': 'EXCLUDED: bypass branch (onset=offset=0.5, no min duration) re-applied to the stored posteriors reproduces all '
                               '3,136 RTTMs byte for byte (evidence/inputs/nemo-timestamp-mode-full.json)',
    'scoring': 'EXCLUDED: NeMo score_labels and _count_speakers_in_manifest_region (recipes/nemo_score.py), regression-tested '
               '(evidence/inputs/nemo-count-export-regression.json); counts recomputed here from the RTTMs agree with every score.json',
    'speaker_count_threshold': 'EXCLUDED as an implementation cause: the official rule counts any speaker with positive overlap (no minimum '
                               'duration); alternative thresholds would be tuning (evidence/inputs/nemotron-speaker-count-first-divergence.json '
                               'single_rule_test is exploratory only)',
    'gpu_architecture': 'NOT SEPARABLE here: one GPU (RTX 5080, sm_120); the card names an RTX PRO 5000 only for its speed table, the '
                        'accuracy hardware is unpublished',
}


def main():
    pfrec = json.loads((base/'evidence/inputs/nemotron-paperfaithful-20261202.json').read_bytes())
    conds = pfrec['conditions']
    table, failing = [], []
    for x in conds:
        ch, lat, paper = x['channel'], x['latency'], x['paper']
        mets = [m for m in paper if m in x['A']['metrics'] and m in x['B']['metrics']]
        row = dict(condition=f"{x['dataset']} {lat} s", channel=ch, latency=lat, paper=paper,
                   A={m: x['A']['metrics'][m] for m in mets}, B={m: x['B']['metrics'][m] for m in mets})
        for s in 'AB':
            row[f'pass_{s}'] = {m: abs(row[s][m] - paper[m]) <= tol(m) + 1e-12 for m in mets}
            row[f'DER_and_SCA_{s}'] = row[f'pass_{s}']['DER_percent'] and row[f'pass_{s}']['SCA_percent']
            row[f'all_metrics_{s}'] = all(row[f'pass_{s}'].values())
        table.append(row)
        if not (row['all_metrics_A'] and row['all_metrics_B']):
            failing.append(row)

    def n(pred):
        return sum(1 for r in table if pred(r))
    joint = {
        'definition': 'tolerances of tools/results.py: DER_* and SCA 0.10 absolute, speaker_count_MAE 0.01 absolute; values as registered '
                      '(A = cu13, B = cu12 paper-faithful records); no environment chosen after the fact',
        'DER': dict(A=n(lambda r: r['pass_A']['DER_percent']), B=n(lambda r: r['pass_B']['DER_percent']),
                    both=n(lambda r: r['pass_A']['DER_percent'] and r['pass_B']['DER_percent'])),
        'SCA': dict(A=n(lambda r: r['pass_A']['SCA_percent']), B=n(lambda r: r['pass_B']['SCA_percent']),
                    both=n(lambda r: r['pass_A']['SCA_percent'] and r['pass_B']['SCA_percent'])),
        'DER_and_SCA': dict(A=n(lambda r: r['DER_and_SCA_A']), B=n(lambda r: r['DER_and_SCA_B']), both=n(lambda r: r['DER_and_SCA_A'] and r['DER_and_SCA_B'])),
        'DER_SCA_MAE': dict(A=n(lambda r: r['DER_and_SCA_A'] and r['pass_A']['speaker_count_MAE']), B=n(lambda r: r['DER_and_SCA_B'] and r['pass_B']['speaker_count_MAE']),
                            both=n(lambda r: r['DER_and_SCA_A'] and r['pass_A']['speaker_count_MAE'] and r['DER_and_SCA_B'] and r['pass_B']['speaker_count_MAE'])),
        'all_published_metrics_incl_subgroup_DERs': dict(A=n(lambda r: r['all_metrics_A']), B=n(lambda r: r['all_metrics_B']),
                                                        both=n(lambda r: r['all_metrics_A'] and r['all_metrics_B'])),
        'conditions': 24,
        'passing_all_metrics_both_stacks': [r['condition'] for r in table if r['all_metrics_A'] and r['all_metrics_B']],
    }

    analysis = []
    for r in failing:
        envs = runs_for(r['channel'], r['latency'])
        cs = {k: counts(v) for k, v in envs.items()}
        scores = {k: json.loads((v/'score.json').read_bytes()) for k, v in envs.items()}
        ids = sorted(next(iter(cs.values())))
        fails = [f"{s}:{m}" for s in 'AB' for m, ok in r[f'pass_{s}'].items() if not ok]
        nrec = len(ids)
        card_correct = round(r['paper']['SCA_percent'] * nrec / 100)  # card values are rounded to 2 decimals
        card_abs_err = round(r['paper']['speaker_count_MAE'] * nrec)
        entry = dict(condition=r['condition'], failing=fails, recordings=nrec,
                     environments={k: str(v.relative_to(root.parent)) if str(v).startswith(str(root.parent)) else str(v) for k, v in envs.items()},
                     DER={k: round(s['DER_percent'], 4) for k, s in scores.items()} | dict(paper=r['paper']['DER_percent']),
                     count_correct={k: sum(c[u][0] == c[u][1] for u in ids) for k, c in cs.items()} | dict(paper_implied=card_correct),
                     count_abs_error_sum={k: sum(abs(c[u][0] - c[u][1]) for u in ids) for k, c in cs.items()} | dict(paper_implied=card_abs_err),
                     scores_recomputed_match={k: sum(c[u][0] == c[u][1] for u in ids) * 100 / nrec == round(scores[k]['SCA_percent'], 9) or
                                              abs(sum(c[u][0] == c[u][1] for u in ids) * 100 / nrec - scores[k]['SCA_percent']) < 1e-9 for k, c in cs.items()},
                     hypothesis_count_differs={f'{a}_vs_{b}': sum(cs[a][u][1] != cs[b][u][1] for u in ids)
                                               for a, b in (('A', 'B'), ('A', 'torch280'), ('B', 'torch280')) if a in cs and b in cs})
        ders = [v for k, v in entry['DER'].items() if k != 'paper']
        entry['paper_DER_inside_local_environment_range'] = min(ders) <= r['paper']['DER_percent'] <= max(ders)
        entry['local_DER_range_pp'] = round(max(ders) - min(ders), 4)
        corr = [v for k, v in entry['count_correct'].items() if k != 'paper_implied']
        entry['paper_count_inside_local_environment_range'] = min(corr) <= card_correct <= max(corr)
        causes = dict(COMMON_EXCLUSIONS)
        der_fail = any(f.endswith('DER_percent') or ':DER_' in f for f in fails)
        cnt_fail = any('SCA' in f or 'MAE' in f for f in fails)
        ch = r['channel']
        flips = sum(entry['hypothesis_count_differs'].values())
        parts = []
        if der_fail:
            parts.append(f"DER: same inputs, command and checkpoint; A, B and torch 2.8.0 span {entry['local_DER_range_pp']} pp "
                         f"(paper inside the local range: {entry['paper_DER_inside_local_environment_range']}); same-stack repeats are bitwise "
                         'identical, features are equal across stacks, first divergence is a bf16 GELU in the encoder')
        if cnt_fail:
            parts.append(f"count: recordings whose hypothesis count differs between environments {entry['hypothesis_count_differs']}; "
                         f"paper count inside the local range: {entry['paper_count_inside_local_environment_range']}"
                         + ('' if flips else ' -> the stacks agree on every recording, so the stack is NOT the count cause'))
        causes['cuda_pytorch_stack'] = ('MAIN' if (der_fail or flips) else 'NOT the cause') + ' (measured): ' + '; '.join(parts)
        if cnt_fail and flips and not entry['paper_count_inside_local_environment_range'] and ch == 'nsf-sc':
            causes['cuda_pytorch_stack'] += ('; all local environments lie on the same side of the card, so a residual common offset '
                                             'remains that no local factor explains (author environment / GPU not separable)')
        if ch == 'nsf-mhm' and cnt_fail:
            odd = (round(card_correct) % 2 == 1) or (round(card_abs_err) % 2 == 1)
            causes['dataset_channel_selection'] = (
                'MAIN (necessary): the local headset mix maps the two device sessions of each meeting to the same waveform (80 unique WAVs '
                'for 160 rows; pairs give identical posteriors, RTTMs and counts, evidence/inputs/nemo-nsf-headset-native-batches-full.json), '
                f"so correct counts and error sums are even; the card's implied {card_correct} correct / {card_abs_err} error sum "
                f"{'is odd: unreachable with this input definition' if odd else 'is even'}; NVIDIA mix unpublished")
        elif ch == 'ali-near':
            causes['dataset_channel_selection'] = (
                'MAIN: A, B and torch 2.8.0 agree on every recording (19/20 correct vs the card 18/20), so no stack effect; the input is the '
                'local equal-weight mean of the near-field channels (8 meetings with unequal channel lengths zero-padded); NVIDIA mix '
                'unpublished (evidence/inputs/nemo-ali-headset-pcm.json, nemotron-speaker-count-first-divergence.json alimeeting_near)')
        elif ch == 'ali-far':
            causes['dataset_channel_selection'] = ('not separable: array channel 0 (card unspecified) in every environment; A and torch 2.8.0 '
                                                   'match the card on the same input, so the B-only count flip is a stack effect')
        elif ch in ('sdm',):
            causes['dataset_channel_selection'] = ('EXCLUDED: Array1-01 PCM equal to the Edinburgh release sample for sample '
                                                   '(evidence/inputs/nemo-ami-sdm-headset-events.json)')
        elif ch == 'nsf-sc':
            causes['dataset_channel_selection'] = 'EXCLUDED: the 160 official sc_*/ch0.wav recordings, as the card and the CHiME-8 layout define them'
        if ch == 'sdm':
            causes['cuda_pytorch_stack'] += ('; 1-LSB PCM dither alone moves AMI SDM 30.4 s DER over 11.03-12.02 (sd 0.30 pp, '
                                              'evidence/inputs/nemo-ami-sdm-dither-sensitivity.json)')
        entry['causes'] = causes
        entry['der_failure'] = der_fail
        entry['count_failure'] = cnt_fail
        analysis.append(entry)

    eq = json.loads((OUT/'equivalence-summary.json').read_bytes()) if (OUT/'equivalence-summary.json').is_file() else None
    diff_index = json.loads((OUT/'code-diff/index.json').read_bytes()) if (OUT/'code-diff/index.json').is_file() else None
    earlier = {}
    for d in sorted(PF.glob('check-*')):
        v = json.loads((d/'evidence.json').read_bytes())['verdict']
        earlier[d.name] = {k: v[k] for k in ('recordings', 'lean_card_equals_official_card', 'lean_card_equals_official_3000',
                                             'lean_3000_equals_official_3000', 'lean_card_equals_stored_official_card', 'patch_valid')}
    e2e = {}
    for d in sorted(PF.glob('card-lean-*')):
        rec = json.loads((d/'record.json').read_bytes())
        e2e[d.name] = dict(reference=rec.get('stored_run'), identical_to_reference=rec.get('identical_to_stored'))
    record = dict(
        title='Nemotron 16 GB compatibility patch: equivalence with the unmodified default path, mismatching conditions, Strict decision basis',
        registration='PROTOCOL.md "Registered 2026-12-02 10:10 KST: Nemotron patch equivalence vs unmodified default path (NEM)"',
        tools={p: sha(base/p) for p in ('tools/nemotron_equivalence_20261202.py', 'tools/nemotron_equivalence_diff_20261202.py',
                                        'tools/nemotron_equivalence_record_20261202.py', 'tools/nemotron_lean_frontend.py',
                                        'recipes/nemotron_equivalence_20261202_gpu.sh')},
        earlier_comparisons=dict(
            feature_checks_10=dict(
                summary=('NOTSOFAR-1 SC (both stacks, 160/160): patch at the card value == UNMODIFIED official default path (official_card; '
                         'the batch is never split there, so the patch\'s split code did not run) == official 3000. AMI SDM/MHM and '
                         'AliMeeting Far/Near: patch at the card value == UNMODIFIED official path at max_batch_dur=3000 (different '
                         'sub-batches, per-recording features equal), lean_3000 == official_3000; cu12 only: also == the stored 2026-11-28 '
                         'unified-memory features of the unmodified default path. cu13 AMI/AliMeeting: no unmodified-default reference.'),
                per_check=earlier),
            end_to_end_31=dict(
                summary=('32 patched card-composition runs (AMI SDM/MHM, AliMeeting Far/Near x 4 latencies x 2 stacks) compared with the '
                         'STORED max_batch_dur=3000 runs of the unmodified code (31) and with today\'s Track-B call (cu12 AliMeeting Near '
                         '30.4). None compared with the unmodified default (36000) path end to end; no NOTSOFAR-1 patched run existed.'),
                per_run=e2e)),
        code_diff=dict(index=diff_index, file='.artifacts/outputs/nemotron-equivalence-20261202/code-diff/patch-vs-official.diff',
                       classification=CLASSIFICATION),
        new_default_vs_patch=eq,
        joint_counts=joint,
        per_condition=table,
        mismatch_analysis=analysis,
        strict_decision_basis=strict_basis(table, eq),
    )
    target = base/'evidence/inputs/nemotron-equivalence-20261202.json'
    target.write_text(json.dumps(record, indent=1, default=str)+'\n')
    print(target, sha(target))
    print(json.dumps(joint, indent=1))
    for a in analysis:
        print(a['condition'], a['failing'], 'DER', a['DER'], 'correct', a['count_correct'], 'flips', a['hypothesis_count_differs'])


def strict_basis(table, eq):
    """Read-only reading of the EXISTING Strict machinery; nothing here changes or runs it."""
    scope = json.loads((base/'research_baseline/approved_scope.json').read_bytes())['models']['nemotron']
    scoped = [r for r in table if r['condition'].startswith(tuple(scope['datasets']))]
    would = [r['condition'] for r in scoped if r['all_metrics_A'] and r['all_metrics_B']]
    return dict(
        existing_criteria=[
            'tools/results.py nemo_card(): a Nemotron row takes its A/B values only from records of tools/nemo_card_full_runs.py at its current '
            'sha256, mode card-default (PyTorch allocator) or card-managed (unified-memory allocator), passed, allocator_active, exit 0, no '
            'guard, whole-condition recording count; status FULLY_REPRODUCED only if A and B are inside the tolerance on every metric row',
            'PROTOCOL.md "Nemotron: the card\'s command on a 16 GB GPU" (2026-11-28): the admitted 16 GB route changes only where bytes live '
            '("The official code runs unchanged"); steps 1-6 (compare selftest, allocator smoke, controls, full-batch feature equivalence, '
            'representatives); a host-memory feature path was explicitly abandoned there',
            'tools/results.py AUDIT_PROVISIONAL nemotron (finding N1): resolved only by the card\'s command on the whole condition in both stacks',
            'tolerances (tools/results.py registered_tolerance): DER_* and SCA 0.10 absolute, speaker_count_MAE 0.01; approved scope '
            f"(research_baseline/approved_scope.json): {scope['datasets']} x 4 latencies, every published metric",
            'READY (tools/status_levels.py readiness): every in-scope condition PASS on every metric row + a VERIFIED re-audit bound to the '
            'sha256 of the verdict code (tools/results.py among them)'],
        patch_route_admissible_as_is=False,
        why=[
            'the patched route replaces four official functions and the torch.stft call (code change, not an allocator change), so its runs '
            'are not "the card\'s command" and no existing record type (card-default / card-managed of tools/nemo_card_full_runs.py) can carry '
            'them; counting them needs a new registered criterion AND a change of tools/results.py (verdict code)',
            'any change of tools/results.py voids the verdict_code_sha256 binding of every VERIFIED re-audit, i.e. the 4 READY models would '
            'need new independent re-audits',
            'whole-condition equivalence with the UNMODIFIED default path is directly shown for NOTSOFAR-1 (both stacks) and, at feature level, '
            'for cu12 AMI/AliMeeting (2026-11-28 unified-memory features); for cu13 AMI SDM and AliMeeting Far the first card sub-batch '
            '([0,12) / [0,17), ~21 GiB unmodified) has no unmodified-default reference on this GPU: only the last sub-batch is shown directly '
            '(this stream), the rest by transitivity through the 3000 route (lean_card == official_3000 at features, 31/31 end to end)'],
        scope_conditions=[r['condition'] for r in scoped],
        scope_conditions_meeting_every_metric_tolerance_in_both_stacks=would,
        scope_conditions_failing_regardless_of_route=[dict(condition=r['condition'],
                                                           failing=[f"{s}:{m}" for s in 'AB' for m, ok in r[f'pass_{s}'].items() if not ok])
                                                      for r in scoped if not (r['all_metrics_A'] and r['all_metrics_B'])],
        ready_possible=False,
        ready_reason=f'{len(scoped) - len(would)} of {len(scoped)} in-scope conditions fail a tolerance in A or B whatever the route',
        new_default_vs_patch_all_equivalent=(eq or {}).get('all_equivalent'))


CLASSIFICATION = [
    dict(function='SortformerEncLabelModel.test_batch', change='waveform batch not moved to the GPU (lengths and targets moved as before); '
         'call counter', klass='device placement / allocation only', value_effect='none: the host tensor is moved unchanged inside the featurizer'),
    dict(function='SortformerEncLabelModel.process_signal', change='audio kept on host (.cpu() instead of .to(device)); featurizer instance '
         'switched to the lean body; offline-mode peak normalisation replaced by RuntimeError', klass='device placement + guard',
         value_effect='none in streaming mode (the card command); offline mode would stop with an error, never run differently'),
    dict(function='SortformerEncLabelModel.oom_safe_feature_extraction', change='verbatim split loop (same boundaries, local_max_length '
         'trimming, output dtype self.dtype, pad_value fill); sub-batch sliced on host; torch.cuda.empty_cache() after each sub-batch',
         klass='allocation only; batch composition verbatim', value_effect='none (spy records boundaries; equal to the official formula)'),
    dict(function='FilterbankFeatures.forward', change='host->GPU move at the top; del timemask; snip_edges branch replaced by assert '
         '(checkpoint snip_edges=False); nn.functional.pad spelled torch.nn.functional.pad (same object)', klass='allocation/lifetime only',
         value_effect='none'),
    dict(function='torch.stft (via FilterbankFeatures.stft)', change='replaced by _lean_stft: torch/functional.py centre padding '
         '(F.pad constant, n_fft//2), ATen stft core (window zero-padded to n_fft, as_strided framing, window product, at::_fft_r2c '
         'norm none onesided, transpose), intermediates freed early', klass='RE-IMPLEMENTATION of the STFT call (value-changing class in '
         'principle)', value_effect='same primitives on same shapes/strides/dtypes (float32, autocast off); bitwise equal on every '
         'recording checked (10/10 whole-condition checks; new default-vs-patch runs)'),
    dict(function='view_as_real(X).pow(2).sum(-1) in FilterbankFeatures.forward', change='_lean_power_sum: computed one batch row at a time '
         'into an output with the full reduction\'s layout (probed), complex spectrum freed before sqrt; sqrt(x + guard) with guard 0',
         klass='RE-IMPLEMENTATION of a reduction (value-changing class in principle)', value_effect='each element is one IEEE add a^2+b^2 '
         '(commutative), independent of chunking; bitwise equal as above'),
    dict(function='featurizer instance binding', change='featurizer.forward (instance attribute set by features.py:429) replaced by '
         'torch.no_grad()(MethodType(lean_featurizer_forward)); official bound wrapper kept and call-counted', klass='dispatch',
         value_effect='none; proves which body ran'),
    dict(function='everything else (checkpoint, manifest presort, loader, batch_size 32, bf16 model, encoder, streaming forward, '
         'posteriors, binarisation, RTTM writer, scorer)', change='none (official code, same process)', klass='unchanged', value_effect='none'),
]

if __name__ == '__main__':
    main()
