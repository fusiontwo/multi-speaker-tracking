"""Independent CPU re-run with the unmodified official package (pristine export 7db2e47c, checkpoint copy = release +
_METADATA), own gain implementation, own decoding and metrics. Outputs only to the audit folder.

  synthetic : all 54 synthetic holdout streams, plain33 and frozen agc -> metrics (all, by level / SNR / geometry)
  locata REC: one LOCATA holdout recording, frozen agc at native level -> posteriors compared with the stored ones
Writes out/c6_<mode>.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path('/home/yereum/proj/multi-speaker/own/baseline')
ART = (PKG / '.artifacts').resolve()
PRISTINE = ART / 'src/phasecoder-pristine-7db2e47c'
CKPT = ART / 'outputs/phasecoder-trackb-20261130/checkpoint-v1-with-metadata'
OUT = ART / 'outputs/phasecoder-research-20261130'
AUD = PKG / 'audit/phasecoder-research-review-20261130/out'
D = json.loads((OUT / 'frozen-design.json').read_text())['design']
FR = 4000


def memcheck():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            kb = int(line.split()[1])
            if kb < 20 * 1024 * 1024:
                raise SystemExit(f'STOP MemAvailable {kb}')
            return kb


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ckpt_hashes():
    return {str(p.relative_to(CKPT)): sha(p) for p in sorted(CKPT.rglob('*')) if p.is_file()}


def my_gain(P):
    n = len(P)
    g = np.zeros(n)
    for k in range(1, n):
        L = max(P[max(0, k - D['N_frames']):k].max(), P[max(0, k - D['M_frames']):k].min() * 10 ** (D['D_db'] / 10))
        g[k] = min(max(D['T_dbfs'] - 10 * np.log10(L + 1e-30), D['G_min_db']), D['G_max_db'])
    g[0] = D['G0_db']
    return g


class Official:
    def __init__(self):
        sys.path.insert(0, str(PRISTINE))
        from phasecoder_jax import checkpoint_utils, model_hparams, phasecoder_model, utils
        import jax
        assert jax.default_backend() == 'cpu'
        for mod in (checkpoint_utils, model_hparams, phasecoder_model, utils):
            assert Path(mod.__file__).resolve().parent == (PRISTINE / 'phasecoder_jax').resolve(), mod.__file__
        self.cu, self.pm, self.ut = checkpoint_utils, phasecoder_model, utils
        self.hp = model_hparams.HParams()
        self.before = ckpt_hashes()
        self.model = checkpoint_utils.load_model(checkpoint_path=CKPT, hparams=self.hp)

    def emb(self, coords):
        return self.pm.arbitrary_mic_geometry_embeddings(np.asarray(coords, np.float64), embedding_dim=self.hp.transformer_embed_dim)

    def run(self, frames, emb, batch):
        out = []
        for i in range(0, len(frames), batch):
            xb = np.asarray(frames[i:i + batch], np.float32)
            n = len(xb)
            if n < batch:
                xb = np.concatenate([xb, np.zeros((batch - n,) + xb.shape[1:], np.float32)])
            feats = self.ut.get_mag_phase_features(xb, hparams=self.hp)
            assert feats.shape[1] == 33
            az = self.cu.eval_step(self.model, feats, emb)[0]
            out.append(np.asarray(az)[:n])
        return np.concatenate(out)

    def unchanged(self):
        return ckpt_hashes() == self.before


def metrics(post, truth, active, nonspeech):
    speech = active.any(1)
    pred = post.argmax(1) != 37
    deg = -180.0 + 10.0 * post[:, :37].argmax(1)
    err = np.where(active, np.abs((deg[:, None] - np.nan_to_num(truth) + 180) % 360 - 180), np.inf).min(1)
    tp, fa = pred & speech, pred & nonspeech
    s, ns, c = int(speech.sum()), int(nonspeech.sum()), int(tp.sum())
    r = lambda a, b: (100.0 * a / b) if b else None
    return dict(speech_frames=s, nonspeech_frames=ns, recall=r(c, s), precision=r(c, c + int(fa.sum())),
                false_alarm_rate=r(int(fa.sum()), ns), cond_MAE=float(err[tp].mean()) if c else None,
                cond_Acc10=r(int((err[tp] <= 10).sum()), c), overall_Acc10=r(int((tp & (err <= 10)).sum()), s))


def synthetic():
    m = Official()
    sdir = OUT / 'synthetic-holdout'
    meta = json.loads((sdir / 'streams.json').read_text())
    rows = []
    for st in meta['streams']:
        memcheck()
        assert sha(sdir / st['file']) == st['sha256']
        with np.load(sdir / st['file']) as z:
            audio, mask, seg, az, coords = z['audio'], z['mask'], z['segment'], z['azimuth_deg'], z['mic_coordinates_m']
        n = len(audio) // FR
        frac = mask[:n * FR].reshape(n, FR).mean(1)
        sg = seg[:n * FR].reshape(n, FR)
        maj = np.array([np.bincount(r[r >= 0]).argmax() if (r >= 0).any() else -1 for r in sg])
        truth = np.where(maj >= 0, az[np.clip(maj, 0, None)], np.nan)[:, None]
        active = (frac >= 0.5)[:, None] & ~np.isnan(truth)
        nonspeech = frac == 0
        fr = audio[:n * FR].reshape(n, FR, -1)
        P = np.mean(np.square(fr, dtype=np.float64), axis=(1, 2))
        g = my_gain(P)
        fra = (fr * (10 ** (g / 20)).astype(np.float32)[:, None, None]).astype(np.float32)
        e = m.emb(coords)
        rows.append(dict(info=dict(geometry=st['geometry'], level=st['level_dbfs'], snr=st['snr_db'], mics=st['mics']),
                         truth=truth, active=active, nonspeech=nonspeech,
                         post={'plain33': m.run(fr, e, 32), 'agc': m.run(fra, e, 32)},
                         clip={'plain33': int(np.sum(np.abs(fr) >= 1)), 'agc': int(np.sum(np.abs(fra) >= 1))}))
        print(st['file'], st['geometry'], st['level_dbfs'], st['snr_db'], n, rows[-1]['clip'], flush=True)

    def pool(sel):
        res = {}
        for v in ('plain33', 'agc'):
            S = 1
            res[v] = metrics(np.concatenate([r['post'][v] for r in sel]), np.concatenate([r['truth'] for r in sel]),
                             np.concatenate([r['active'] for r in sel]), np.concatenate([r['nonspeech'] for r in sel]))
            res[v]['clipped_samples'] = sum(r['clip'][v] for r in sel)
        return res
    groups = {'all': rows}
    for key in ('geometry', 'level', 'snr'):
        for val in sorted({r['info'][key] for r in rows}, key=str):
            groups[f'{key}={val}'] = [r for r in rows if r['info'][key] == val]
    doc = dict(streams=len(rows), checkpoint_unchanged=m.unchanged(), groups={k: pool(v) for k, v in groups.items()})
    (AUD / 'c6_synthetic.json').write_text(json.dumps(doc, indent=1) + '\n')
    for k in ('all',):
        print(k, json.dumps(doc['groups'][k]))


def locata(rec):
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    m = Official()
    b = OUT / 'locata-eval-holdout' / rec / 'benchmark2'
    sr, pcm = wavfile.read(b / 'audio_array_benchmark2.wav')
    x16 = resample_poly(pcm[:, :8].astype(np.float64), 1, 3, axis=0).astype(np.float32)
    n = len(x16) // FR
    z = np.load(OUT / 'holdout-locata' / (rec.replace('/', '-') + '.npz'))
    coords = z['mic_coordinates_m']
    fr = x16[:n * FR].reshape(n, FR, -1)
    P = np.mean(np.square(fr, dtype=np.float64), axis=(1, 2))
    g = my_gain(P)
    fra = (fr * (10 ** (g / 20)).astype(np.float32)[:, None, None]).astype(np.float32)
    post = m.run(fra, m.emb(coords), 1)
    stored = z['post__agc_off+0']
    doc = dict(recording=rec, frames=n, checkpoint_unchanged=m.unchanged(),
               posterior_max_abs_diff=float(np.max(np.abs(post - stored))),
               argmax_agreement=float(np.mean(post.argmax(1) == stored.argmax(1))),
               argmax_disagreements=int(np.sum(post.argmax(1) != stored.argmax(1))),
               gain_max_abs_diff_db=float(np.max(np.abs(g - z['gain__agc_off+0']))))
    (AUD / f"c6_locata_{rec.replace('/', '-')}.json").write_text(json.dumps(doc, indent=1) + '\n')
    print(json.dumps(doc))


if __name__ == '__main__':
    if sys.argv[1] == 'synthetic':
        synthetic()
    else:
        locata(sys.argv[2])
