"""Collect the SPATEX fixed-4 INDEPENDENT RETRAIN (reduced scale) record (PROTOCOL.md "Registered 2026-12-02 10:19 KST").

Reads: training run folder (checkpoints' metrics, segment logs), memory profile + equivalence records, the evaluation outputs
of recipes/spatex_fixed4_eval_20261202.sh, master_evaluation.csv (read only, paper fixed-4 cells) and the authors' archived
per-scene pact_fixed4 export (src/spatex@9f9f2b5). Writes evidence/inputs/spatex-fixed4-retrain-20261202.json and
research_baseline/paper_faithful/spatex_fixed4_20261202.csv. Label on every row: INDEPENDENT RETRAIN (reduced scale), not the
authors' fixed-array checkpoint.
"""
import csv
import glob
import hashlib
import io
import json
import os
import re
import subprocess
from pathlib import Path

BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
R = Path('/home/yereum/speech-official-XyMSS1')
E = R / 'outputs/spatex-fixed4-retrain-20261202'
X = E / 'run'
F = E / 'eval'
TREE = R / 'src/spatex'
LABEL = "INDEPENDENT RETRAIN (reduced scale), not the authors' fixed-array checkpoint"
PAPER_SCALE = {'epochs': 99, 'scenes_per_epoch': 10000, 'global_batch': 8, 'gpus': 8,
               'scenes_total': 990000, 'optimizer_steps_total': 123750,
               'note': "release config spatex_fixed4.json (epochs 99, num_samples 10000, batch 8); the authors' archive path "
                       "names the fixed-4 run 'mctatt_logit_mean_fixed4_3090' (results/SOURCES.json)"}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def table_row(path):
    lines = [x for x in open(path) if not x.startswith('#') and x.strip()]
    head, vals = lines[0].split(), lines[1].split()
    return {k: (float(v) if re.match(r'^-?[0-9.eE+-]+$', v) else v) for k, v in zip(head, vals)}


def doa(off):
    d = F / 'doa-1_4ch_fixed' / ('offset-%+d' % off)
    s, = glob.glob(str(d / '*' / '1_4ch_fixed' / 'summary.csv'))
    row, = list(csv.DictReader(open(s)))
    return {'SI_SNRi_dB': float(row['reference_scale_invariant_signal_noise_ratio_i']),
            'DOA_drift_deg': float(row['mean_doa_drift_deg']), 'Pres_at_5_percent': 100 * float(row['pres_at_5deg']),
            'n_valid': int(row['n_valid']), 'summary_sha256': sha(s)}


def main():
    import torch
    cks = sorted(glob.glob(str(X / '[0-9]*.pt')), key=lambda p: int(os.path.basename(p)[:-3]))
    last = torch.load(cks[-1], map_location='cpu', weights_only=False)
    sel = json.load(open(F / 'selection.json'))
    epochs_done = len(cks)
    scenes_per_epoch = [3600 if e == 0 else 2400 for e in range(epochs_done)]  # amendment 11:11 (epochs >= 1: 2,400)
    training = {
        'label': LABEL,
        'official_tree': '9d0cd2d5 (byte-identical; overlay outside the tree)',
        'overlay': {'files': {p: sha(BASE / p) for p in ['tools/spatex_fixed4_compat/overlay.py',
                                                          'tools/spatex_fixed4_compat/train_overlay.py']},
                    'what': 'per-DeFTAN-block activation checkpointing (torch.utils.checkpoint, non-reentrant, RNG preserved)'},
        'config': {'path': str(X / 'config.json'), 'sha256': sha(X / 'config.json'),
                   'diff_vs_release': 'data paths; n_workers 64 -> 3; gradient_accumulation_steps 8 (micro-batch 1)'},
        'epochs_done': epochs_done, 'scenes_per_epoch': scenes_per_epoch,
        'optimizer_steps_per_epoch': [n // 8 for n in scenes_per_epoch],
        'scenes_seen': sum(scenes_per_epoch), 'optimizer_steps': sum(scenes_per_epoch) // 8,
        'paper_scale': PAPER_SCALE,
        'fraction_of_paper_steps': (sum(scenes_per_epoch) // 8) / PAPER_SCALE['optimizer_steps_total'],
        'train_loss_per_epoch': last['train_metrics'].get('loss'),
        'validation_si_snri_per_epoch': last['val_metrics']['scale_invariant_signal_noise_ratio_i'],
        'validation_all_metrics_last_epoch': {k: v[-1] for k, v in last['val_metrics'].items()},
        'selection': sel,
        'checkpoints': {os.path.basename(p): sha(p) for p in cks},
    }
    seg = []
    for p in sorted(glob.glob(str(X / 'segment-*.log'))):
        txt = open(p, errors='replace').read()
        acq = re.findall(r'== (\S+ \S+) L lease acquired', txt)
        rel = re.findall(r'== (\S+ \S+) trainer exit (\d+)', txt)
        pk = re.findall(r'SEGMENT peak_allocated_MiB=([0-9.]+) peak_reserved_MiB=([0-9.]+)', txt)
        seg.append({'log': os.path.basename(p), 'lease_acquired': acq, 'trainer_exit': rel,
                    'peak_allocated_MiB': float(pk[-1][0]) if pk else None,
                    'peak_reserved_MiB': float(pk[-1][1]) if pk else None})
    training['segments'] = seg
    # evaluation
    tab = table_row(F / 'run_testsets' / '1_4ch_fixed.txt')
    offs = {o: doa(o) for o in (0, -5, 5, -10, 10, -15, 15)}
    ours = {
        ('Table 3', 'reference_scale_invariant_signal_noise_ratio_i'): tab['reference_scale_invariant_signal_noise_ratio_i'],
        ('Table 3', 'delta_IPD_mean'): tab['delta_IPD_mean'],
        ('Table 3', 'delta_ITD_gccphat_mean'): tab['delta_ITD_gccphat_mean'],
        ('Figure 2', 'Figure2_reference_SI_SNRi_dB'): offs[0]['SI_SNRi_dB'],
        ('Figure 2', 'DOA_drift_deg'): offs[0]['DOA_drift_deg'],
    }
    for m in (5, 10, 15):
        ours[('Figure 2', 'cue %d SI-SNRi' % m)] = (offs[-m]['SI_SNRi_dB'] + offs[m]['SI_SNRi_dB']) / 2
        ours[('Figure 2', 'cue %d drift' % m)] = (offs[-m]['DOA_drift_deg'] + offs[m]['DOA_drift_deg']) / 2
    rows = []
    with open(BASE / 'master_evaluation.csv') as fh:
        for r in csv.DictReader(fh):
            if r['model'] != 'spatex' or r['paper_row'] != 'SPATEX fixed-4':
                continue
            col, tbl = r['paper_column'], r['paper_table']
            if tbl == 'Table 3':
                key = (tbl, col)
            else:
                m = re.search(r'cue error (\d+) deg', col)
                if m:
                    key = (tbl, 'cue %s %s' % (m.group(1), 'SI-SNRi' if 'SI_SNR' in col or 'signal_noise' in col else 'drift'))
                else:
                    key = (tbl, 'Figure2_reference_SI_SNRi_dB' if 'SI_SNRi' in col else 'DOA_drift_deg')
            v = ours[key]
            p = float(r['published_score'])
            rows.append({'condition_id': r['condition_id'], 'paper_table': tbl, 'paper_cell': col, 'paper': p,
                         'independent_retrain': v, 'diff': v - p, 'abs_diff': abs(v - p), 'label': LABEL,
                         'selected_epoch': sel['selected_epoch'], 'scenes_seen': training['scenes_seen'],
                         'optimizer_steps': training['optimizer_steps'],
                         'paper_optimizer_steps': PAPER_SCALE['optimizer_steps_total']})
    assert len(rows) == 11, len(rows)
    # per scene vs the authors' fixed-4 export (same 500 released scenes)
    txt = subprocess.run(['git', '-C', str(TREE), 'show', '9f9f2b5:results/per_scene/pact_fixed4/1_4ch_fixed.csv'],
                         capture_output=True, text=True, check=True).stdout
    au = {r['sample_id']: r for r in csv.DictReader(io.StringIO(txt))}
    ps, = glob.glob(str(F / 'per_scene' / 'seg_2s' / '1_4ch_fixed' / '*' / 'per_sample.csv'))
    ou = {r['sample_id']: r for r in csv.DictReader(open(ps))}
    per_scene = {}
    for k in ('reference_scale_invariant_signal_noise_ratio_i', 'reference_signal_noise_ratio_i', 'pesq_nb', 'stoi',
              'delta_IPD_mean', 'delta_ITD_gccphat_mean', 'delta_ILD_mean'):
        d = [float(ou[s][k]) - float(au[s][k]) for s in au]
        per_scene[k] = {'ours_mean': sum(float(ou[s][k]) for s in au) / len(au),
                        'authors_fixed4_mean': sum(float(au[s][k]) for s in au) / len(au),
                        'mean_diff': sum(d) / len(d), 'mean_abs_diff': sum(abs(x) for x in d) / len(d),
                        'scenes_ours_better': sum((x > 0) if k.startswith(('reference', 'pesq', 'stoi')) else (x < 0)
                                                  for x in d)}
    out = {'label': LABEL, 'registration': 'PROTOCOL.md "Registered 2026-12-02 10:19 KST"', 'training': training,
           'evaluation': {'commands': 'recipes/spatex_fixed4_eval_20261202.sh (same official commands as the 01:42 runs)',
                          'run_testsets_table': tab, 'doa_offsets': offs, 'paper_cells': rows,
                          'per_scene_vs_authors_fixed4_export': per_scene,
                          'logs': {p: sha(p) for p in glob.glob(str(F / '*.log'))}},
           'memory_profile': json.load(open(E / 'memprofile' / 'official_mb1.json'))['per_block'],
           'equivalence': {pr: json.load(open(E / 'equivalence' / ('gpu_%s_mb1_4000.json' % pr)))
                           for pr in ('fp32', 'amp')}}
    (BASE / 'evidence/inputs/spatex-fixed4-retrain-20261202.json').write_text(json.dumps(out, indent=1) + '\n')
    with open(BASE / 'research_baseline/paper_faithful/spatex_fixed4_20261202.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print('%-9s %-80s paper %8.4f retrain %8.4f |d| %.4f' % (r['paper_table'], r['paper_cell'][:80], r['paper'],
                                                               r['independent_retrain'], r['abs_diff']))
    print(json.dumps({k: training[k] for k in ('epochs_done', 'scenes_seen', 'optimizer_steps', 'fraction_of_paper_steps',
                                               'validation_si_snri_per_epoch')}, indent=1))


if __name__ == '__main__':
    main()
