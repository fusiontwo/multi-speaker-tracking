"""Re-audit SPATEX Strict 2026-12-01, step 3 (CPU): recompute every eval_doa_preservation number from the per-scene
outputs of installations A and B.

  - per offset: SI-SNRi mean over all 500 rows, DOA drift mean over rows valid for label and output, Pres@5, n_valid;
    compared with the evaluator's summary.csv and with the record.
  - DOA drift re-derived per scene from label_est_azim_deg / output_est_azim_deg with the official
    geometry_aware_error_deg (imported from the tree) and the meta mic_xyz.
  - label cache rows used by the evaluator equal the cache files (label_est_azim_deg, label_doa_error_deg).
  - cue error |e| = mean of the signed offsets -e and +e (main.tex:590, docs/DATA_AND_METRICS.md:85), for SI-SNRi and
    DOA drift; compared with the authors' figure2_signed.csv (85.pt rows) and the master-table published values;
    tolerance 0.10 (tools/results.py registered_tolerance).
  - A vs B per-scene byte comparison.
Usage: env/spatex/bin/python -B -s a03_doa_recompute.py OUT_JSON
"""
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path('/home/yereum/speech-official-XyMSS1')
TREE = R / 'src/spatex'
O = R / 'outputs/spatex-strict-20261201'
BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
sys.path.insert(0, str(TREE))
from src.training import eval_doa_preservation as edp  # noqa: E402
assert Path(edp.__file__).resolve() == TREE / 'src/training/eval_doa_preservation.py'

OFFSETS = {'1_4ch_fixed': [0, -5, 5, -10, 10, -15, 15], '3_var_match': [0]}


def fsha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_dir(inst, subset, off):
    return O / ('eval-' + inst) / ('doa-' + subset) / ('offset-%+d' % off) / 'spatex_variable' / subset


def recompute(inst, subset, off, metas, labels):
    d = run_dir(inst, subset, off)
    ps = pd.read_csv(d / 'per_sample.csv')
    summ = pd.read_csv(d / 'summary.csv')
    man = json.loads((d / 'manifest.json').read_text())
    assert len(ps) == 500 and sorted(ps['sample_id'].astype(int)) == list(range(500))
    assert set(ps['doa_offset_deg']) == {float(off)}
    valid = ps['label_valid_estimation'].astype(str).str.lower().eq('true') & ps['output_valid_estimation'].astype(str).str.lower().eq('true')
    # re-derive drift per scene with the official function
    redrift = []
    for _, r in ps.iterrows():
        sid = int(r['sample_id'])
        xyz = np.asarray(metas[sid]['mic_xyz'], dtype=np.float32)
        if valid.loc[_]:
            e, _m = edp.geometry_aware_error_deg(r['output_est_azim_deg'], r['label_est_azim_deg'], xyz)
        else:
            e = float('nan')
        redrift.append(e)
    redrift = np.asarray(redrift)
    stored = ps['doa_drift_deg'].to_numpy(dtype=float)
    drift_rederive_maxabs = float(np.nanmax(np.abs(redrift - stored))) if valid.any() else None
    nan_pattern_equal = bool(np.array_equal(np.isnan(redrift), np.isnan(stored)))
    # label cache consistency
    lab = labels.set_index('sample_key')
    lab_rows = lab.loc[ps['sample_key']]
    label_consistent = bool(np.allclose(lab_rows['est_azim_deg'].to_numpy(float), ps['label_est_azim_deg'].to_numpy(float), rtol=0, atol=0, equal_nan=True))
    si = float(ps['reference_scale_invariant_signal_noise_ratio_i'].mean())
    drift = float(ps.loc[valid, 'doa_drift_deg'].mean())
    pres5 = float((ps.loc[valid, 'doa_drift_deg'] <= 5.0).mean())
    srow = summ.iloc[0]
    return dict(
        per_sample_sha256=fsha(d / 'per_sample.csv'), rows=len(ps), n_valid=int(valid.sum()),
        SI_SNRi=si, DOA_drift=drift, Pres5_percent=100 * pres5,
        summary_SI_SNRi=float(srow['reference_scale_invariant_signal_noise_ratio_i']),
        summary_drift=float(srow['mean_doa_drift_deg']), summary_pres5=float(srow['pres_at_5deg']), summary_n_valid=int(srow['n_valid']),
        summary_matches=bool(abs(si - srow['reference_scale_invariant_signal_noise_ratio_i']) < 1e-9 and abs(drift - srow['mean_doa_drift_deg']) < 1e-9
                             and abs(pres5 - srow['pres_at_5deg']) < 1e-12),
        drift_rederived_max_abs_diff=drift_rederive_maxabs, drift_nan_pattern_equal=nan_pattern_equal,
        label_rows_equal_cache=label_consistent,
        manifest=dict(checkpoint=man['checkpoint'], epoch=man['checkpoint_epoch'], use_amp=man['use_amp'], testset=man['testset'],
                      label_cache=man['label_cache'], offsets=man['offsets_deg'], estimator=man['estimator']),
        valid_rows_mean_SI_SNRi=float(ps.loc[valid, 'reference_scale_invariant_signal_noise_ratio_i'].mean()),
    ), ps


def main():
    rec = json.loads((BASE / 'evidence/inputs/spatex-strict-20261201.json').read_text())
    out = dict(runs={}, A_equals_B={}, cue_errors={}, matched={}, fixed0={})
    fig = subprocess.check_output(['git', '-C', str(TREE), 'show', '9f9f2b5:results/figure2_signed.csv'])
    fig_rows = [r for r in csv.DictReader(io.StringIO(fig.decode())) if r['model'] == 'PACT (variable-array training)']
    authors = {int(float(r['offset_deg'])): (float(r['si_snri_db']), float(r['output_label_doa_drift_deg'])) for r in fig_rows}
    out['figure2_csv_sha256'] = hashlib.sha256(fig).hexdigest()
    master = {(r['evaluation_condition'], r['metric']): float(r['published_score'])
              for r in csv.DictReader((BASE / 'master_evaluation.csv').open()) if r['model'] == 'spatex'}
    pers = {}
    for subset, offs in OFFSETS.items():
        metas = {i: json.loads((O / 'Testset/seg_2s' / subset / 'meta' / ('%06d.json' % i)).read_text()) for i in range(500)}
        for inst in ('A', 'B'):
            labels = pd.read_csv(O / ('eval-' + inst) / ('doa-' + subset) / 'labels.csv')
            for off in offs:
                key = '%s %s %+d' % (inst, subset, off)
                res, ps = recompute(inst, subset, off, metas, labels)
                recv = rec['evaluation'][inst]['eval_doa_preservation']['%s %+d' % (subset, off) if off else '%s +0' % subset]['values']
                res['record'] = recv
                res['record_matches'] = bool(abs(recv['SI_SNRi_dB'] - res['SI_SNRi']) < 1e-9 and abs(recv['DOA_drift_deg'] - res['DOA_drift']) < 1e-9
                                             and abs(recv['Pres_at_5_percent'] - res['Pres5_percent']) < 1e-9)
                out['runs'][key] = res
                pers[key] = ps
        for off in offs:
            a = run_dir('A', subset, off) / 'per_sample.csv'
            b = run_dir('B', subset, off) / 'per_sample.csv'
            pa, pb = pers['A %s %+d' % (subset, off)], pers['B %s %+d' % (subset, off)]
            cols = [c for c in pa.columns if c not in ('checkpoint',)]
            out['A_equals_B']['%s %+d' % (subset, off)] = dict(
                per_sample_bytes_equal=a.read_bytes() == b.read_bytes(),
                values_equal_excluding_paths=bool(pa[cols].equals(pb[cols])))
    tol = 0.10
    for inst in ('A', 'B'):
        r0 = out['runs']['%s 1_4ch_fixed +0' % inst]
        out['fixed0'][inst] = dict(
            SI_SNRi=r0['SI_SNRi'], published=master[('4ch fixed', 'Figure2_reference_SI_SNRi_dB')],
            inside=abs(r0['SI_SNRi'] - master[('4ch fixed', 'Figure2_reference_SI_SNRi_dB')]) <= tol,
            DOA_drift=r0['DOA_drift'], published_drift=master[('4ch fixed', 'DOA_drift_deg')],
            inside_drift=abs(r0['DOA_drift'] - master[('4ch fixed', 'DOA_drift_deg')]) <= tol,
            authors_csv_plus0=authors[0])
        m0 = out['runs']['%s 3_var_match +0' % inst]
        out['matched'][inst] = dict(DOA_drift=m0['DOA_drift'], published=master[('2–8 matched', 'DOA_drift_deg')],
                                    inside=abs(m0['DOA_drift'] - master[('2–8 matched', 'DOA_drift_deg')]) <= tol,
                                    Pres5=m0['Pres5_percent'], published_pres5=master[('2–8 matched', 'Pres_at_5_percent')])
        for e in (5, 10, 15):
            neg, pos = out['runs']['%s 1_4ch_fixed %+d' % (inst, -e)], out['runs']['%s 1_4ch_fixed %+d' % (inst, e)]
            si = (neg['SI_SNRi'] + pos['SI_SNRi']) / 2
            dr = (neg['DOA_drift'] + pos['DOA_drift']) / 2
            cond = '4ch fixed, absolute DOA cue error %d deg' % e
            p_si, p_dr = master[(cond, 'reference_scale_invariant_signal_noise_ratio_i')], master[(cond, 'DOA_drift_deg')]
            a_si = (authors[-e][0] + authors[e][0]) / 2
            a_dr = (authors[-e][1] + authors[e][1]) / 2
            out['cue_errors']['%s %d' % (inst, e)] = dict(
                SI_SNRi=si, published=p_si, authors_csv_signed_mean=a_si, diff=si - p_si, inside=abs(si - p_si) <= tol,
                DOA_drift=dr, published_drift=p_dr, authors_csv_drift_mean=a_dr, diff_drift=dr - p_dr, inside_drift=abs(dr - p_dr) <= tol,
                margin_SI=tol - abs(si - p_si), margin_drift=tol - abs(dr - p_dr),
                # what a single signed offset would give (to show the averaging rule matters)
                signed_only=dict(neg_SI=neg['SI_SNRi'], pos_SI=pos['SI_SNRi'], neg_drift=neg['DOA_drift'], pos_drift=pos['DOA_drift']))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float) + '\n')
    brief = dict(
        runs={k: dict(SI=v['SI_SNRi'], drift=v['DOA_drift'], pres5=v['Pres5_percent'], n_valid=v['n_valid'], summary_matches=v['summary_matches'],
                      record_matches=v['record_matches'], drift_rederived_max_abs_diff=v['drift_rederived_max_abs_diff'],
                      label_ok=v['label_rows_equal_cache'], amp=v['manifest']['use_amp'], ckpt=v['manifest']['checkpoint'][-40:])
              for k, v in out['runs'].items()},
        A_equals_B=out['A_equals_B'], fixed0=out['fixed0'], matched=out['matched'],
        cue={k: {kk: vv for kk, vv in v.items() if kk != 'signed_only'} for k, v in out['cue_errors'].items()})
    print(json.dumps(brief, indent=1, default=float))


if __name__ == '__main__':
    main()
