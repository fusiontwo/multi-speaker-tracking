"""Reviewer: independent re-derivation of the PhaseCoder Track B reference arrays (frames, VAD fractions, geometry,
truth) from the raw LOCATA files, and of every registered and post-hoc metric from the stored per-frame posteriors.
Own code (does not import the runner). Read only; writes only to the audit folder."""
import csv, hashlib, io, json, sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment

ART = Path('/home/yereum/speech-official-XyMSS1')
DATA, OUT = ART / 'data/locata', ART / 'outputs/phasecoder-trackb-20261130'
AUD = Path(sys.argv[1])
FR48 = 12000

def table(path):
    with open(path) as f:
        rows = list(csv.reader(f, delimiter='\t'))
    head = rows[0]
    arr = np.array([[float(x) for x in r] for r in rows[1:] if r], dtype=float)
    return {h: arr[:, i] for i, h in enumerate(head)}

def tod(t):
    return t['hour'] * 3600 + t['minute'] * 60 + t['second']

def vad_file(path):
    with open(path) as f:
        assert f.readline().strip() == 'VAD'
        return np.array(f.read().split(), dtype=float)

def recs():
    man = json.loads((DATA / 'manifest.json').read_text())
    out = []
    for e in man:
        p = e['file'].split('/')
        if p[-1] == 'audio_array_benchmark2.wav' and p[1] in ('task1', 'task2'):
            out.append('/'.join(p[:-1]))
    key = lambda r: (r.split('/')[0], r.split('/')[1], int(r.split('/')[2][9:]))
    return sorted(out, key=key)

def circ(a, b):
    d = np.abs(np.mod(np.asarray(a, float) - np.asarray(b, float), 360.0))
    return np.minimum(d, 360.0 - d)

recordings = recs()
ref_cmp, per = [], {}
for rec in recordings:
    d = DATA / rec
    sr, x = wavfile.read(d / 'audio_array_benchmark2.wav', mmap=True)
    n48 = x.shape[0]
    n16 = int(np.ceil(n48 / 3))
    nfr = n16 // 4000
    with open(d / 'audio_array_timestamps_benchmark2.txt') as f:
        lines = f.read().splitlines()
    assert len(lines) == n48 + 1
    def ts(i):
        v = lines[i + 1].split()
        return float(v[3]) * 3600 + float(v[4]) * 60 + float(v[5])
    centre = np.array([0.5 * (ts(FR48 * k + 5999) + ts(FR48 * k + 6000)) for k in range(nfr)])
    req = table(d / 'required_time.txt'); treq = tod(req)
    arr = table(d / 'position_array_benchmark2.txt')
    row = np.array([int(np.argmin(np.abs(treq - c))) for c in centre])
    R = np.zeros((len(treq), 3, 3))
    for i in range(3):
        for j in range(3):
            R[:, i, j] = arr[f'rotation_{i+1}{j+1}']
    p = np.stack([arr['x'], arr['y'], arr['z']], 1)
    mics = np.stack([np.stack([arr[f'mic{m}_x'], arr[f'mic{m}_y'], arr[f'mic{m}_z']], 1) for m in range(1, 9)], 1)
    local = np.einsum('tij,tmi->tmj', R, mics - p[:, None])          # R^T (mic - p)
    coords = local.mean(0)
    names = sorted(f.name[len('position_source_'):-4] for f in d.glob('position_source_*.txt'))
    vadf, truth = [], []
    for s in names:
        v = vad_file(d / f'VAD_benchmark2_{s}.txt')
        assert len(v) == n48
        vadf.append(np.array([v[FR48 * k: FR48 * k + FR48].mean() for k in range(nfr)]))
        src = table(d / f'position_source_{s}.txt')
        h = np.stack([src['x'], src['y'], src['z']], 1)
        sl = np.einsum('tij,ti->tj', R[row], h[row] - p[row])
        c = local[row].mean(1)
        truth.append(np.degrees(np.arctan2(sl[:, 1] - c[:, 1], sl[:, 0] - c[:, 0])) % 360)
    vadf, truth = np.stack(vadf, 1), np.stack(truth, 1)
    tag = rec.replace('/benchmark2', '').replace('/', '-')
    with np.load(OUT / 'A' / f'{tag}.npz') as z:
        a = {k: z[k] for k in z.files}
    ref_cmp.append(dict(recording=rec, frames=nfr, stored_frames=int(len(a['posteriors'])),
                        sources=names == [str(s) for s in a['source_names']],
                        tracker_row_equal=bool(np.array_equal(row, a['tracker_row'])),
                        centre_time_max_dev_s=float(np.max(np.abs(centre - a['centre_time_of_day_s']))),
                        vad_fraction_max_dev=float(np.max(np.abs(vadf - a['vad_fraction']))),
                        truth_max_dev_deg=float(np.max(circ(truth, a['truth_paper_deg']))),
                        mic_coords_max_dev_m=float(np.max(np.abs(coords - a['mic_coordinates_m']))),
                        start16_ok=bool(np.array_equal(a['start16'], np.arange(nfr) * 4000))))
    per[rec] = dict(post=a['posteriors'].astype(np.float64), vad=vadf, truth=truth, split=rec.split('/')[0],
                    task=rec.split('/')[1], stored=a)

# ------------------------------------------------------------------ metrics
J = np.arange(37)
GRIDS = {
    'colab': 360.0 * J / 37,                    # np.linspace(0, 360, 37, endpoint=False)
    'appendix10': 10.0 * J,
    'signed_posthoc': -180.0 + 10.0 * J,
    # reviewer diagnostics only (never results):
    'diag_colab_plus180': (360.0 * J / 37 + 180.0) % 360,
    'diag_signed_mirror': (180.0 - 10.0 * J) % 360,          # class order reversed / azimuth sign flipped
    'diag_colab_mirror': (-360.0 * J / 37) % 360,
    'diag_colab_plus90': (360.0 * J / 37 + 90.0) % 360,
    'diag_colab_minus90': (360.0 * J / 37 - 90.0) % 360,
}

def frame_rows(rule, grid):
    rows = []
    for rec, r in per.items():
        post, vad, truth = r['post'], r['vad'], r['truth']
        cls = post[:, :37].argmax(1)
        pred = GRIDS[grid][cls]
        act = vad >= 0.5 if rule == 'ge50' else (vad > 0 if rule == 'any' else vad >= 1.0)
        for k in range(len(post)):
            if not act[k].any():
                continue
            D = circ(pred[k], truth[k])
            nearest = D[act[k]].min()
            # measures.m: all sources in the matrix, gate > 30 -> Inf, one-to-one assignment (one track)
            G = np.where(D > 30.0, np.inf, D)
            mk = np.nan
            if np.isfinite(G).any():
                big = np.where(np.isfinite(G), G, 1e9)[:, None]
                ri, ci = linear_sum_assignment(big)
                s = int(ri[0])
                if np.isfinite(G[s]) and act[k, s]:
                    mk = D[s]
            rows.append(dict(rec=rec, split=r['split'], task=r['task'], k=k, nearest=nearest, munkres=mk,
                             nosrc=int(post[k].argmax() == 37), nact=int(act[k].sum())))
    return rows

def agg(rows):
    if not rows:
        return None
    ne = np.array([r['nearest'] for r in rows]); mk = np.array([r['munkres'] for r in rows])
    ok = np.isfinite(mk)
    return dict(scored_frames=len(rows), MAE_deg=float(ne.mean()), Acc10_le_percent=float(100 * np.mean(ne <= 10)),
                Acc10_lt_percent=float(100 * np.mean(ne < 10)), munkres_associated=int(ok.sum()),
                munkres_association_rate_percent=float(100 * ok.mean()),
                munkres_MAE_associated_deg=float(mk[ok].mean()) if ok.any() else None,
                munkres_Acc10_le_percent_of_scored=float(100 * np.mean(np.where(ok, mk, np.inf) <= 10)),
                no_source_rate_percent_of_scored=float(100 * np.mean([r['nosrc'] for r in rows])))

GROUPS = {'task1/dev': ('task1', 'dev'), 'task1/eval': ('task1', 'eval'), 'task1/dev+eval': ('task1', None),
          'task2/dev': ('task2', 'dev'), 'task2/eval': ('task2', 'eval'), 'task2/dev+eval': ('task2', None),
          'task1+task2/dev': (None, 'dev'), 'task1+task2/eval': (None, 'eval'), 'task1+task2/dev+eval': (None, None)}
result = {}
for rule in ('ge50', 'any', 'all'):
    for grid in GRIDS:
        rows = frame_rows(rule, grid)
        result[f'{rule}/{grid}'] = {g: agg([r for r in rows if (t is None or r['task'] == t) and (s is None or r['split'] == s)])
                                    for g, (t, s) in GROUPS.items()}

# compare with the stored metrics
stored = {l: json.loads((OUT / f'metrics-{l}.json').read_text())['metrics'] for l in 'AB'}
posth = {l: json.loads((OUT / f'posthoc-signed-grid-{l}.json').read_text())['metrics'] for l in 'AB'}
cmp, worst = [], 0.0
for rule in ('ge50', 'any', 'all'):
    for grid, src in (('colab', 'm'), ('appendix10', 'm'), ('signed_posthoc', 'p')):
        for l in 'AB':
            S = (stored[l][f'frames_{rule}__grid_{grid}'] if src == 'm'
                 else posth[l][f'frames_{rule}__grid_appendix10_signed_posthoc'])['groups']
            for g in GROUPS:
                mine, st = result[f'{rule}/{grid}'][g], S[g]
                pairs = [(mine['scored_frames'], st['scored_frames']), (mine['MAE_deg'], st['primary_nearest']['MAE_deg']),
                         (mine['Acc10_le_percent'], st['primary_nearest']['Acc10_le_percent']),
                         (mine['Acc10_lt_percent'], st['primary_nearest']['Acc10_lt_percent']),
                         (mine['munkres_associated'], st['munkres_gate30']['associated_frames']),
                         (mine['munkres_MAE_associated_deg'], st['munkres_gate30']['MAE_associated_deg']),
                         (mine['munkres_Acc10_le_percent_of_scored'], st['munkres_gate30']['Acc10_le_percent_of_scored']),
                         (mine['no_source_rate_percent_of_scored'], st['no_source']['rate_percent_of_scored'])]
                for a_, b_ in pairs:
                    if a_ is None or b_ is None:
                        bad = (a_ is None) != (b_ is None)
                        dev = float('inf') if bad else 0.0
                    else:
                        dev = abs(a_ - b_)
                    worst = max(worst, dev)
                cmp.append(dict(rule=rule, grid=grid, label=l, group=g, max_abs_dev=max(
                    (abs(a_ - b_) if a_ is not None and b_ is not None else (0.0 if a_ is None and b_ is None else float('inf')))
                    for a_, b_ in pairs)))
# per-recording registered table, A
pr_dev = 0.0
rows = frame_rows('ge50', 'colab')
for rec in recordings:
    mine = agg([r for r in rows if r['rec'] == rec])
    st = stored['A']['frames_ge50__grid_colab']['per_recording'][rec]
    if mine is None:
        assert st['scored_frames'] == 0, rec
        continue
    pr_dev = max(pr_dev, abs(mine['MAE_deg'] - st['primary_nearest']['MAE_deg']), abs(mine['scored_frames'] - st['scored_frames']))

# best-fit affine mapping (diagnostic only): angle = offset + step * j, over ge50 frames, primary nearest MAE
best = None
for step in np.arange(9.5, 10.51, 0.01):
    for off in np.arange(-200, 200.01, 0.5):
        errs = []
        for rec, r in per.items():
            act = r['vad'] >= 0.5
            cls = r['post'][:, :37].argmax(1)
            pred = (off + step * cls) % 360
            D = circ(pred[:, None], r['truth'])
            D = np.where(act, D, np.inf).min(1)
            errs.append(D[act.any(1)])
        m = float(np.concatenate(errs).mean())
        if best is None or m < best[0]:
            best = (m, float(step), float(off))

summary = dict(
    recordings=len(recordings), recording_list=recordings,
    frames_total=int(sum(r['frames'] for r in ref_cmp)),
    reference_arrays=dict(all_frame_counts_equal=all(r['frames'] == r['stored_frames'] for r in ref_cmp),
                          all_sources_equal=all(r['sources'] for r in ref_cmp),
                          all_tracker_rows_equal=all(r['tracker_row_equal'] for r in ref_cmp),
                          all_start16_ok=all(r['start16_ok'] for r in ref_cmp),
                          max_centre_time_dev_s=max(r['centre_time_max_dev_s'] for r in ref_cmp),
                          max_vad_fraction_dev=max(r['vad_fraction_max_dev'] for r in ref_cmp),
                          max_truth_dev_deg=max(r['truth_max_dev_deg'] for r in ref_cmp),
                          max_mic_coord_dev_m=max(r['mic_coords_max_dev_m'] for r in ref_cmp), rows=ref_cmp),
    stored_vs_recomputed=dict(comparisons=len(cmp), worst_abs_dev=worst, per_recording_registered_worst_abs_dev=pr_dev),
    recomputed=result,
    diag_best_affine_mapping_ge50=dict(MAE_deg=best[0], step_deg=best[1], offset_deg=best[2],
                                       note='diagnostic only; chosen on the evaluation scores, never a result'))
(AUD / 'pc-recompute.json').write_text(json.dumps(summary, indent=1))
show = {k: {g: (None if v is None else {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
            for g, v in result[k].items() if g == 'task1+task2/dev+eval'} for k in result}
print(json.dumps({k: v for k, v in summary.items() if k not in ('recomputed', 'reference_arrays', 'recording_list')}, indent=1))
print(json.dumps({k: v for k, v in summary['reference_arrays'].items() if k != 'rows'}, indent=1))
print(json.dumps(show, indent=1))
