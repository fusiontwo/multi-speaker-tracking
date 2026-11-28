"""Protocols A/B/C of rescore.py for runs that only stored <uid>.npy logits (e.g. the upstream-SoX control)."""
import argparse, json, sys
from pathlib import Path
import h5py, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore as R

ap = argparse.ArgumentParser()
ap.add_argument('kaldi'); ap.add_argument('logits'); ap.add_argument('--sad', default=None); ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args()
torch.set_num_threads(1)
kd, ld = R.ROOT / 'outputs' / a.kaldi, R.ROOT / 'outputs' / a.logits
seg, utt2spk, dur, order = R.kaldi(kd)
acc, light = {}, {k: [] for k in ('diarization_error', 'speaker_scored')}
for rec in order:
    T = R.full_label(seg, utt2spk, dur, rec); T_ss = T[::R.SUB]
    logits = np.load(ld / (rec + '.npy'), allow_pickle=False)
    assert logits.shape == (T_ss.shape[0], R.MAX_SPK)
    post = 1 / (1 + np.exp(-logits))                       # recipes/lseend_ami.py:100, gen_h5_output.py:14
    posterior = torch.from_numpy(post).float()
    dec = (posterior > 0.5).numpy().astype(np.int64)
    sad, _ = torch.from_numpy(T).float()[::R.SUB].max(dim=-1, keepdim=True)
    mod = R.sad_func(torch.where(posterior > 0.5, 1, 0), sad, posterior).numpy()
    if a.sad and (R.ROOT / 'outputs' / a.sad / (rec + '.h5')).is_file():
        with h5py.File(R.ROOT / 'outputs' / a.sad / (rec + '.h5'), 'r') as f:
            assert np.array_equal(np.array(f['T_hat']), mod), rec
    mod = mod.astype(np.int64)
    st, _ = R.lightning_counts(logits, T_ss)
    for k in light: light[k].append(st[k])
    for k, v in {'A_raw_ref10ms': R.counts(T, np.repeat(dec, R.SUB, axis=0)), 'B_raw_ref100ms': R.counts(T_ss, dec),
                 'A_sad_ref10ms': R.counts(T, np.repeat(mod, R.SUB, axis=0)), 'B_sad_ref100ms': R.counts(T_ss, mod)}.items():
        R.add(acc.setdefault(k, {}), v)
res = dict(kaldi=str(kd), logits=str(ld), recordings=len(order),
           lightning_preliminary_DER=sum(light['diarization_error']) / sum(light['speaker_scored']),
           summary={k: R.rate(v) for k, v in acc.items()})
a.out.write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps({k: (round(v['DER'], 4), v['n_miss'], v['n_fa'], v['n_conf'], v['n_total']) for k, v in res['summary'].items()}), 'lightning', res['lightning_preliminary_DER'])
