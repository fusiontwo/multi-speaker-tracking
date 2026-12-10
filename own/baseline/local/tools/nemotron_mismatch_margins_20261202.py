"""Nemotron NEM 9.2 (CPU only, existing outputs): floating-point sensitivity of the mismatching conditions measured as the margin of the
stored posteriors to the official decision threshold, plus the card-scorer consistency of our counts.
    CUDA_VISIBLE_DEVICES= nice -n 10 taskset -c 14-15 <cu13 python> -I tools/nemotron_mismatch_margins_20261202.py OUT.json
Official decision (card command): bypass_postprocessing=True (e2e_diarize_speech.py:101) -> onset = offset = 0.5, no padding, no
minimum duration (vad_utils.py:2139-2146); a frame (10 ms: output_subsampling_factor 1 in the stored metadata) is speech when p > 0.5; a speaker is counted when one of its segments overlaps the recording
(der.py:221-241). So a track's presence is decided by max_t p(t) > 0.5 and each frame by p(t) > 0.5. Margins are expressed in units of
the bf16 spacing at 0.5 (2^-8 = 0.00390625 above, 2^-9 below), the model's output precision.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import torch

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0, str(base/'tools'))
from nemo_compare_runs import load  # noqa: E402

O = root/'outputs'
PF = O/'nemotron-paperfaithful-20261202'
STEP = 2.0 ** -8
CONDS = [('sdm', '1.04'), ('sdm', '0.64'), ('sdm', '0.32'), ('ali-far', '0.64'), ('ali-near', '30.4'),
         ('nsf-sc', '30.4'), ('nsf-sc', '1.04'), ('nsf-sc', '0.64'), ('nsf-sc', '0.32'), ('nsf-mhm', '1.04'), ('nsf-mhm', '0.64'), ('nsf-mhm', '0.32')]


def runs(ch, lat):
    env = {'A': O/f'nemo-official-cu13-{ch}-{lat}', 'B': O/f'nemo-official-cu12-{ch}-{lat}', 'torch280': O/f'nemo-{ch}-{lat}'}
    if ch == 'nsf-sc':
        env.update(A=O/f'nemo-card-card-default-cu13-{ch}-{lat}', B=O/f'nemo-card-card-default-cu12-{ch}-{lat}')
    if ch == 'nsf-mhm':
        env.update(A=PF/f'card-default-cu13-{ch}-{lat}', B=PF/f'card-default-cu12-{ch}-{lat}')
    if (ch, lat) == ('ali-near', '30.4'):
        env.update(B=PF/f'trackb-cu12-{ch}-{lat}')
    return {k: v for k, v in env.items() if (v/'predictions.pt').is_file() or (v/'predictions.pt.zst').is_file()}


def rttm_count(path, end):
    spk = set()
    for line in open(path):
        f = line.split()
        if len(f) >= 8 and f[0] == 'SPEAKER' and float(f[4]) > 0 and float(f[3]) < end and float(f[3]) + float(f[4]) > 0:
            spk.add(f[7])
    return len(spk)


def logged(run):
    """The official script's own 'Spk. Count Acc.' / DER line (der.py:656), i.e. the card scorer's printed result."""
    for p in [run/'inference.log', root/'logs'/f'{run.name}.log'] + sorted(run.parent.glob(f'{run.name}.log')):
        if p.is_file():
            lines = [l for l in p.read_text(errors='replace').splitlines() if 'Spk. Count Acc.' in l and '| DER:' in l]
            if lines:
                v = dict(zip(('FA', 'MISS', 'CER', 'DER', 'SCA', 'MAE'), map(float, re.findall(r'[0-9]+\.[0-9]+', lines[-1]))))
                return dict(source=str(p.relative_to(root.parent)) if str(p).startswith(str(root.parent)) else str(p), **v)
    return None


def analyse(run):
    data = load(run)
    ids = list(data['meta']['recording_ids'])
    rows = {Path(json.loads(l)['audio_filepath']).stem: json.loads(l) for l in (run/'audio.jsonl').read_text().splitlines()}
    out, frames_total, near1, near4, dtypes = {}, 0, 0, 0, set()
    for uid, pred in zip(ids, data['predictions']):
        p = pred.float().reshape(-1, pred.shape[-1])
        dtypes.add(str(pred.dtype))
        row = rows[uid]
        n = min(p.shape[0], math.ceil(row['duration'] / (0.01 * int(data['meta'].get('output_subsampling_factor', 8)))))
        p = p[:n]
        m = p.max(0).values
        present = (m > 0.5)
        dist = (p - 0.5).abs()
        frames_total += dist.numel()
        near1 += int((dist <= STEP).sum())
        near4 += int((dist <= 4 * STEP).sum())
        ref = rttm_count(row['rttm_filepath'], row['offset'] + row['duration'])
        hyp_rttm = rttm_count(run/'rttm'/f'{uid}.rttm', row['offset'] + row['duration'])
        out[uid] = dict(ref=ref, hyp_rttm=hyp_rttm, hyp_from_posteriors=int(present.sum()), track_max=[round(float(x), 6) for x in m],
                        count_margin_steps=round(float((m - 0.5).abs().min()) / STEP, 3),
                        weakest_present_track_steps=round(float((m[present] - 0.5).min()) / STEP, 3) if present.any() else None)
    return dict(per_recording=out, frames=frames_total, fraction_frames_within_1_bf16_step=near1 / frames_total,
                fraction_frames_within_4_bf16_steps=near4 / frames_total, posterior_dtypes=sorted(dtypes),
                predictions_sha256=hashlib.sha256((run/('predictions.pt' if (run/'predictions.pt').is_file() else 'predictions.pt.zst')).read_bytes()).hexdigest())


def frame_flips(a, b):
    da, db = load(a), load(b)
    rows = {Path(json.loads(l)['audio_filepath']).stem: json.loads(l) for l in (a/'audio.jsonl').read_text().splitlines()}
    tot = diff = 0
    for uid, pa, pb in zip(da['meta']['recording_ids'], da['predictions'], db['predictions']):
        n = min(pa.reshape(-1, pa.shape[-1]).shape[0], math.ceil(rows[uid]['duration'] / (0.01 * int(da['meta'].get('output_subsampling_factor', 8)))))
        xa, xb = pa.float().reshape(-1, pa.shape[-1])[:n] > 0.5, pb.float().reshape(-1, pb.shape[-1])[:n] > 0.5
        tot += xa.numel()
        diff += int((xa != xb).sum())
    return dict(frames=tot, decisions_differing=diff, fraction=diff / tot)


def main():
    result = dict(definition=__doc__.strip(), bf16_step_at_0_5=STEP, conditions={})
    for ch, lat in CONDS:
        env = runs(ch, lat)
        entry = dict(runs={k: str(v.relative_to(root.parent)) for k, v in env.items()})
        stats = {}
        for k, v in env.items():
            stats[k] = analyse(v)
            score = json.loads((v/'score.json').read_bytes())
            lg = logged(v)
            stats[k]['score_json'] = {m: score[m] for m in ('DER_percent', 'SCA_percent', 'speaker_count_MAE')}
            stats[k]['card_scorer_logged'] = lg
            pr = stats[k]['per_recording']
            stats[k]['count_from_posteriors_equals_rttm'] = sum(r['hyp_from_posteriors'] == r['hyp_rttm'] for r in pr.values())
            stats[k]['recordings'] = len(pr)
            stats[k]['our_SCA_equals_logged'] = None if not lg else abs(100 * sum(r['ref'] == r['hyp_rttm'] for r in pr.values()) / len(pr) - 100 * lg['SCA']) < 0.01
            stats[k]['count_margin_steps_quantiles'] = [round(float(q), 2) for q in torch.tensor([r['count_margin_steps'] for r in pr.values()]).quantile(torch.tensor([0.1, 0.5, 0.9])).tolist()]
        flips = {}
        if 'A' in stats and 'B' in stats:
            pa, pb = stats['A']['per_recording'], stats['B']['per_recording']
            changed = [u for u in pa if pa[u]['hyp_rttm'] != pb[u]['hyp_rttm']]
            flips = dict(recordings_count_differs_A_B=len(changed),
                         margins_of_changed_A_B_steps={u: [pa[u]['count_margin_steps'], pb[u]['count_margin_steps']] for u in changed},
                         max_margin_of_changed_steps=max([min(pa[u]['count_margin_steps'], pb[u]['count_margin_steps']) for u in changed], default=None),
                         recordings_with_A_margin_le_4_steps=sum(r['count_margin_steps'] <= 4 for r in pa.values()),
                         frame_decisions=frame_flips(env['A'], env['B']))
        miscount = {k: {u: dict(ref=r['ref'], hyp=r['hyp_rttm'], margin_steps=r['count_margin_steps'], weakest_present_steps=r['weakest_present_track_steps'])
                        for u, r in s['per_recording'].items() if r['ref'] != r['hyp_rttm']} for k, s in stats.items()}
        entry.update(stats={k: {x: y for x, y in s.items() if x != 'per_recording'} for k, s in stats.items()}, A_vs_B=flips, miscounted=miscount)
        result['conditions'][f'{ch}-{lat}'] = entry
        print(ch, lat, {k: (s['count_from_posteriors_equals_rttm'], s['recordings'], s['our_SCA_equals_logged'], s['count_margin_steps_quantiles'],
                            round(s['fraction_frames_within_1_bf16_step'], 5)) for k, s in stats.items()},
              {k: v for k, v in flips.items() if k in ('recordings_count_differs_A_B', 'max_margin_of_changed_steps', 'recordings_with_A_margin_le_4_steps')},
              flips.get('frame_decisions'), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
