"""Record builder for stream P15 (PhaseCoder-1.5M INDEPENDENT RETRAIN, reduced scale): evidence JSON + Table-1 CSV.

Reads only files written by recipes/phasecoder_1p5m_{retrain,eval,rescore}_20261202.py; never edits the 6M records.
Usage: python3 -I -B recipes/phasecoder_1p5m_record_20261202.py
"""
import csv
import hashlib
import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
OUT = (PKG / '.artifacts/outputs/phasecoder-1p5m-retrain-20261202').resolve()
EVAL = OUT / 'eval'
TRAIN = OUT / 'train'
EVIDENCE = PKG / 'evidence/inputs/phasecoder-1p5m-retrain-20261202.json'
CSV = PKG / 'research_baseline/paper_faithful/phasecoder_1p5m_20261202.csv'
TRACK = 'INDEPENDENT RETRAIN (reduced scale)'
NOTE = ('registered model; synthetic validation azimuth at chance - training did not learn localization '
        '(never a working 1.5M PhaseCoder; not the authors\' checkpoint)')
PAPER = {'rsl_dev': (22.12, 28.03), 'rsl_test': (27.77, 45.73), 'locata_t12': (12.87, 40.00)}   # Table 1, Small row
NAMES = {'rsl_dev': ('RSL2019', 'dev (complete archive population)'), 'rsl_test': ('RSL2019', 'test (80 recordings)'),
         'locata_t12': ('LOCATA', 'Task 1+2, mean of dev and eval (16 + 15 public NAO recordings)')}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rec(path):
    p = Path(path)
    return dict(file=str(p.relative_to(PKG)) if str(p).startswith(str(PKG)) else str(p), sha256=sha(p)) if p.exists() else None


def readings(M, label, cond):
    A = M[label]
    out = {}
    for key in ('rsl_dev', 'rsl_test'):
        r = A[key][f'mode0__thr2of3__{cond}']['all']
        rm, po = r['recording_mean'], r['pooled']
        out[key] = dict(MAE=rm['conditional_MAE_deg'], Acc10=rm['conditional_Acc10_percent'],
                        coverage_recall_percent=rm['detection_recall_percent'],
                        acc10_all_speech_percent=rm['overall_Acc10_all_speech_percent'],
                        argmax37_all_speech_MAE=rm['argmax37_all_speech_MAE_deg'],
                        argmax37_all_speech_Acc10=rm['argmax37_all_speech_Acc10_percent'],
                        false_alarm_nonspeech_percent_pooled=po['false_alarm_rate_nonspeech_percent'],
                        nonspeech_frames=po['nonspeech_frames'], speech_frames=po['speech_frames'],
                        recordings=rm['recordings'], pooled_MAE=po['conditional_MAE_deg'], pooled_Acc10=po['conditional_Acc10_percent'])
        if key == 'rsl_test':
            out[key]['by_type'] = {t: {k: A[key][f'mode0__thr2of3__{cond}'][t]['recording_mean'][k]
                                       for k in ('conditional_MAE_deg', 'conditional_Acc10_percent', 'detection_recall_percent')}
                                   for t in ('type1', 'type2', 'type3', 'type4')}
    L = A['locata'][f'thr2of3__{cond}']
    for key, base in (('locata_t12', 't12'), ('locata_t3', 't3')):
        mm = L[f'mean_dev_eval_{base}']['recording_mean']
        po = L[f'all_{base}']['pooled']
        out[key] = dict(MAE=mm['conditional_MAE_deg'], Acc10=mm['conditional_Acc10_percent'],
                        coverage_recall_percent=mm['detection_recall_percent'],
                        acc10_all_speech_percent=mm['overall_Acc10_all_speech_percent'],
                        argmax37_all_speech_MAE=mm['argmax37_all_speech_MAE_deg'],
                        argmax37_all_speech_Acc10=mm['argmax37_all_speech_Acc10_percent'],
                        false_alarm_nonspeech_percent_pooled=po['false_alarm_rate_nonspeech_percent'],
                        nonspeech_frames=po['nonspeech_frames'], speech_frames=po['speech_frames'])
        for part in ('single_talker', 'overlap_2plus'):
            q = L[f'all_{base}__{part}']['pooled']
            out[key][part + '_pooled'] = dict(MAE=q['conditional_MAE_deg'], Acc10=q['conditional_Acc10_percent'],
                                              coverage_recall_percent=q['detection_recall_percent'], speech_frames=q['speech_frames'])
    return out


def main():
    M = json.loads((EVAL / 'metrics.json').read_text())
    state = json.loads((TRAIN / 'state.json').read_text())
    plan = json.loads((TRAIN / 'plan.json').read_text())
    final = [c for c in state['checkpoints'] if c['tag'] == state['final']][-1]
    labels = [l for l in ('A', 'B') if M.get(l) and M[l].get('rsl_test')]
    res = {l: {c: readings(M, l, c) for c in ('raw', 'gain')} for l in labels}
    resc = {l: json.loads((EVAL / f'rescore-{l}.json').read_text()) for l in labels if (EVAL / f'rescore-{l}.json').exists()}
    check = {}
    for l, r in resc.items():
        worst = 0.0
        for c in ('raw', 'gain'):
            pairs = [(r[c][k][m], res[l][c][k][m]) for k in ('rsl_dev', 'rsl_test', 'locata_t12') for m in ('MAE', 'Acc10')]
            pairs.append((r[c]['locata_t3']['MAE'], res[l][c]['locata_t3']['MAE']))
            for a, b in pairs:
                if (a is None) != (b is None):
                    worst = float('inf')                 # one scorer has a value, the other none
                elif a is not None:
                    worst = max(worst, abs(a - b))
        check[l] = dict(max_abs_difference=worst, equal_within_1e_9=worst < 1e-9)
    rows = []
    for c, track_c in (('raw', 'RAW (paper amplitude)'), ('gain', 'GAIN (research causal gain, not the paper\'s)')):
        for key, (pm, pa) in PAPER.items():
            ds, split = NAMES[key]
            for metric, pv, col in (('MAE deg', pm, 'MAE'), ('Acc@10 %', pa, 'Acc10')):
                oa = res['A'][c][key][col]
                ob = res['B'][c][key][col] if 'B' in res else None
                rnd = lambda v: (round(v, 4) if v is not None else 'n/a (no speech frame with a direction)')
                rows.append(dict(
                    model='PhaseCoder', component='1.5M encoder (Small)', paper_table='Table 1',
                    paper_condition='PhaseCoder-1.5M Small (ours), 250 ms non-overlapping frames where speech is detected',
                    dataset=ds, split=split, metric=metric, condition=track_c, paper_value=pv,
                    ours_A=rnd(oa), ours_B=(rnd(ob) if 'B' in res else ''),
                    abs_diff_A=(round(abs(oa - pv), 4) if oa is not None else ''),
                    signed_diff_A=(round(oa - pv, 4) if oa is not None else ''), track=TRACK, note=NOTE,
                    status=(f"MEASURED with the registered model ({final['tag']}), whose synthetic validation azimuth is at chance; "
                            f"primary reading: speech frames with a direction, mean over recordings; coverage "
                            f"{res['A'][c][key]['coverage_recall_percent'] or 0.0:.1f} %"),
                    official_checkpoint='no (authors\' 1.5M checkpoint unreleased)', official_dataset='yes',
                    source_record=str(EVIDENCE.relative_to(PKG))))
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    segs = state['segments']
    gpu_s = sum(s['seconds'] for s in segs)
    costs = {p.name: json.loads(p.read_text()) for p in sorted(EVAL.glob('cost-*.json'))}
    doc = dict(
        record='PhaseCoder-1.5M Small - INDEPENDENT RETRAIN (reduced scale), stream P15, 2026-12-02',
        label=TRACK + "; our re-implementation of the paper's data generation and training; NOT the authors' checkpoint; never a Strict PASS",
        note=NOTE,
        component_status=dict(component='(2) 1.5M Spatial Encoder', status='INCOMPLETE',
                              reason='registered independent retrain evaluated as registered, but it did not learn localization '
                                     '(synthetic validation azimuth at chance); the authors\' 1.5M checkpoint remains unreleased',
                              strict='unchanged (BLOCKED)'),
        outcome='PROTOCOL.md "## Outcome 2026-12-02 15:22 KST: PhaseCoder-1.5M independent retraining (P15) ..."',
        diagnosis=dict(
            question='azimuth at chance on the synthetic validation set: data/label pipeline bug or optimisation/scale?',
            released_6M_on_our_synthetic_validation=json.loads((OUT / 'diagnose-synthetic.json').read_text()),
            per_head_ce_on_training_batches=json.loads((OUT / 'diagnose-trainbatch.json').read_text()),
            srp_phat_label_check=(OUT / 'data-check-srp-phat.txt').read_text().strip(),
            verification_6m_training_forward=str((OUT / 'verify6m-cpu.json').relative_to(PKG)) if str(OUT).startswith(str(PKG)) else str(OUT / 'verify6m-cpu.json'),
            conclusion=('No pipeline bug found: the released 6M checkpoint localises on the same fixed synthetic validation set '
                        '(clean azimuth MAE 26.7 deg / Acc@10 64.6 %; 4-8 mics 20.0 -> 9.8 deg, 3 mics fail as in the paper '
                        'Appendix G) and a classical SRP-PHAT localiser recovers the labelled azimuth (median 3.3 deg). '
                        'Our 1.5M model learned label priors, no-source handling and distance (MAE 2.54 -> 1.45 m), but its '
                        'azimuth cross-entropy stayed at ln 36 for all 103,433 steps: an optimisation failure at reduced scale, '
                        'consistent with the paper (the Small model "did not learn to handle the microphone-invariant input '
                        'correctly"). No v2 retrain (no concrete bug); nothing tuned.')),
        registration='PROTOCOL.md "## Registered 2026-12-02 10:25 KST: PhaseCoder-1.5M independent retraining (P15) ..."',
        code={k: rec(PKG / f'recipes/{k}') for k in ('phasecoder_1p5m_retrain_20261202.py', 'phasecoder_1p5m_train_20261202.sh',
                                                     'phasecoder_1p5m_eval_20261202.py', 'phasecoder_1p5m_rescore_20261202.py',
                                                     'phasecoder_1p5m_record_20261202.py', 'phasecoder_paperfaithful_20261202.py')},
        verification_6m=json.loads((OUT / 'verify6m-cpu.json').read_text()),
        bench=json.loads((OUT / 'bench.json').read_text()) if (OUT / 'bench.json').exists() else None,
        plan=plan,
        training=dict(final_checkpoint=final, stage1_selected=state.get('stage1_selected'),
                      stage1_cutoff_applied=state.get('stage1_cutoff_applied'), stage2_note=state.get('stage2_note'),
                      final_note=state.get('final_note'),
                      steps=dict(stage1=max([c['step_in_stage'] for c in state['checkpoints'] if c['stage'] == 1]),
                                 stage2=max([c['step_in_stage'] for c in state['checkpoints'] if c['stage'] == 2], default=0),
                                 data_steps=state['data_step'], examples=state['data_step'] * 512),
                      gpu_segment_seconds=gpu_s, gpu_hours=round(gpu_s / 3600, 3),
                      peak_gpu_bytes=max((s.get('peak_gpu_bytes') or 0) for s in segs),
                      segments=[{k: v for k, v in s.items() if k != 'train_log'} for s in segs],
                      validation=state['val'], params_file=rec(TRAIN / final['params'])),
        ring=json.loads((OUT / 'ring-stats.json').read_text()) if (OUT / 'ring-stats.json').exists() else None,
        evaluation=dict(readings=res, paper=PAPER, independent_rescore=dict(values=resc, agreement=check),
                        metrics=rec(EVAL / 'metrics.json'), costs=costs),
        csv=dict(file=str(CSV.relative_to(PKG)), rows=len(rows)))
    EVIDENCE.write_text(json.dumps(doc, indent=1) + '\n')
    doc['csv']['sha256'] = sha(CSV)
    EVIDENCE.write_text(json.dumps(doc, indent=1) + '\n')
    print('wrote', EVIDENCE, CSV, len(rows), 'rows; rescore agreement', check)


if __name__ == '__main__':
    main()
