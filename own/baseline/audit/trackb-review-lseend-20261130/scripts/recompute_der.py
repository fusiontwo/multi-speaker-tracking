"""Independent recomputation of the LS-EEND raw AMI DER (Track B review, read-only on the package).

For one split:
 1. checks every official-list meeting is in the stored runs (A and B), nothing extra, nothing dropped;
 2. re-creates the 8 kHz input from the raw AMI Mix-Headset WAV with the recorded ffmpeg command and compares
    its sha256 with recordings.json of both runs;
 3. re-derives the Kaldi files (segments, utt2spk, reco2dur) from the BUT only_words RTTMs and compares them
    byte-for-byte with the stored files;
 4. checks h5 T_hat == sigmoid(stored logits) and A/B identity of logits and h5;
 5. scores the stored h5 of A and of B with the pinned official metrics.py gen_ref (DiarizationErrorRate(collar=0,
    skip_overlap=False), threshold 0.5, median 1 = no median filter), in this process (not the package's code);
 6. scores the same h5 with an independent frame-counting DER (numpy + Hungarian), built straight from the RTTM
    and the wav length, as a cross-check of the official scorer path.
Run with the package's env/lseend interpreter, -I -B (no PYTHONPATH, no .pyc written).
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path

ROOT = Path('/home/yereum/speech-official-XyMSS1')
SOURCE = ROOT / 'src/lseend/LS-EEND'
sys.path.insert(0, str(SOURCE))

import h5py  # noqa: E402
import hyperpyyaml  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from metrics import gen_ref  # noqa: E402  (official, pinned adcdde13)
from pyannote.metrics.diarization import DiarizationErrorRate  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument('split', choices=('test', 'dev'))
ap.add_argument('--work', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
args = ap.parse_args()
split = args.split
runs = {'A': ROOT / f'outputs/lseend-native-{split}', 'B': ROOT / f'outputs/lseend-native-independent-{split}'}
dataset = ROOT / ('data/ami' if split == 'test' else 'data/ami-dev')
official_list = (ROOT / 'src/ami/lists' / f'{split}.meetings.txt').read_text().split()
rttm_dir = ROOT / 'src/ami/only_words/rttms' / split
work = args.work / split
if work.exists():
    shutil.rmtree(work)
work.mkdir(parents=True)
res = dict(split=split, runs={k: str(v) for k, v in runs.items()}, official_list=official_list)

# 1. coverage
manifest = [r for r in json.loads((dataset / 'manifest.json').read_text()) if r['channel'] == 'ihm']
mrows = {r['session']: r for r in manifest}
recs = {k: json.loads((v / 'recordings.json').read_text()) for k, v in runs.items()}
order = [line.split()[0] for line in (runs['A'] / 'wav.scp').read_text().splitlines()]
cov = {}
for k, v in runs.items():
    uids = [r['uid'] for r in recs[k]]
    h5s = sorted(p.stem for p in v.glob('*.h5'))
    npys = sorted(p.stem for p in (v / 'outputs').rglob('preds/*.npy'))
    scp = [line.split()[0] for line in (v / 'wav.scp').read_text().splitlines()]
    cov[k] = dict(recordings_json=len(uids), h5=len(h5s), npy=len(npys), wav_scp=len(scp),
                  equal_to_official_list=set(uids) == set(h5s) == set(npys) == set(scp) == set(official_list),
                  duplicates=len(uids) != len(set(uids)))
cov['manifest_equals_official_list'] = set(mrows) == set(official_list)
cov['official_list_count'] = len(official_list)
res['coverage'] = cov

# 2 + 3. regenerate the input and the Kaldi files
tables = {n: [] for n in ('segments', 'utt2spk', 'reco2dur')}
wavscp = []
inputs = {}
for uid in order:
    row = mrows[uid]
    raw = dataset / row['file']
    raw_sha = sha(raw)
    wav = work / (uid + '.wav')
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-threads', '1', '-i', str(raw),
                    '-af', 'aresample=8000:resampler=soxr', '-c:a', 'pcm_s16le', str(wav)], check=True)
    info = sf.info(wav)
    stored = {k: next(r for r in recs[k] if r['uid'] == uid) for k in runs}
    inputs[uid] = dict(raw_sha256=raw_sha, raw_matches_manifest=raw_sha == row['sha256'],
                       raw_matches_records={k: raw_sha == stored[k]['raw_sha256'] for k in runs},
                       pcm_8k_sha256=sha(wav),
                       pcm_8k_matches_records={k: sha(wav) == stored[k]['pcm_8k_wav_sha256'] for k in runs},
                       channels=info.channels, rate=info.samplerate, frames=info.frames)
    wavscp.append(f'{uid} {wav}')
    tables['reco2dur'].append(f'{uid} {info.frames/8000:.8f}')
    ref = rttm_dir / (uid + '.rttm')
    inputs[uid]['rttm_sha256'] = sha(ref)
    for idx, line in enumerate(ref.read_text().splitlines()):
        f = line.split()
        end = Decimal(f[3]) + Decimal(f[4])
        tables['segments'].append(f'{uid}-{idx} {uid} {f[3]} {end}')
        tables['utt2spk'].append(f'{uid}-{idx} {f[7]}')
for n, lines in tables.items():
    (work / n).write_text('\n'.join(lines) + '\n')
(work / 'wav.scp').write_text('\n'.join(wavscp) + '\n')
res['inputs'] = inputs
res['all_pcm_8k_match'] = {k: all(v['pcm_8k_matches_records'][k] for v in inputs.values()) for k in runs}
res['all_raw_match'] = all(v['raw_matches_manifest'] and all(v['raw_matches_records'].values()) for v in inputs.values())
res['kaldi_files_equal_to_stored'] = {k: {n: (work / n).read_bytes() == (v / n).read_bytes()
                                          for n in tables} for k, v in runs.items()}

# 4. h5 vs logits, A vs B
hcheck = {}
for uid in order:
    d = {}
    for k, v in runs.items():
        npy, = (v / 'outputs').rglob(f'preds/{uid}.npy')
        logits = np.load(npy, allow_pickle=False)
        with h5py.File(v / f'{uid}.h5', 'r') as h:
            t = h['T_hat'][:]
        d[k] = dict(npy_sha256=sha(npy), h5_sha256=sha(v / f'{uid}.h5'), shape=list(logits.shape), dtype=str(logits.dtype),
                    h5_equals_sigmoid=bool(np.array_equal(t, 1 / (1 + np.exp(-logits)))),
                    npy_matches_record=sha(npy) == next(r for r in recs[k] if r['uid'] == uid)['native_npy_sha256'])
    d['A_equals_B'] = d['A']['npy_sha256'] == d['B']['npy_sha256'] and d['A']['h5_sha256'] == d['B']['h5_sha256']
    hcheck[uid] = d
res['outputs'] = hcheck
res['all_outputs_A_equal_B'] = all(v['A_equals_B'] for v in hcheck.values())
res['all_h5_equal_sigmoid'] = all(v[k]['h5_equals_sigmoid'] for v in hcheck.values() for k in runs)

# 5. official scorer
cfg = hyperpyyaml.load_hyperpyyaml((runs['A'] / 'evaluation.yaml').read_text())
cfg['data']['val_data_dir'] = str(work)
official = {}
for k, v in runs.items():
    metric = DiarizationErrorRate(collar=0, skip_overlap=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        gen_ref(cfg, str(v), metric, threshold=0.5, median=1)
    comp = {kk: float(vv) for kk, vv in metric.accumulated_.items()}
    official[k] = dict(DER_percent=100 * float(abs(metric)), components=comp,
                       stored_score=json.loads((v / 'score.json').read_text()))
    official[k]['equals_stored'] = (official[k]['DER_percent'] == official[k]['stored_score']['DER_percent'] and
                                    all(comp[c] == official[k]['stored_score']['components'][c] for c in comp))
    (args.out / f'gen_ref_stdout_{split}_{k}.txt').write_text(buf.getvalue())
res['official_metrics_py'] = official

# 6. independent frame counter
def n_stft_frames(n):
    return n // 80 if n % 80 == 0 else 1 + n // 80


tot = dict(total=0, miss=0, fa=0, conf=0, correct=0)
per = {}
for uid in order:
    n = n_stft_frames(inputs[uid]['frames'])
    lines = (rttm_dir / (uid + '.rttm')).read_text().splitlines()
    spk = sorted({line.split()[7] for line in lines})
    R = np.zeros((n, len(spk)), dtype=np.int8)
    for line in lines:
        f = line.split()
        st = float(f[3]); et = float(Decimal(f[3]) + Decimal(f[4]))
        s = int(np.rint(st * 8000 / 80)); e = int(np.rint(et * 8000 / 80))
        R[s:e, spk.index(f[7])] = 1  # numpy clips e > n; s >= n gives nothing
    with h5py.File(runs['A'] / f'{uid}.h5', 'r') as h:
        H = (h['T_hat'][:] > 0.5).astype(np.int8)
    H = np.repeat(H, 10, axis=0)
    L = max(len(R), len(H))
    R = np.pad(R, ((0, L - len(R)), (0, 0))); H = np.pad(H, ((0, L - len(H)), (0, 0)))
    nr, ns = R.sum(1).astype(np.int64), H.sum(1).astype(np.int64)
    co = R.T.astype(np.int64) @ H.astype(np.int64)
    ri, ci = linear_sum_assignment(-co)
    correct = int(co[ri, ci].sum())
    d = dict(total=int(nr.sum()), miss=int(np.maximum(nr - ns, 0).sum()), fa=int(np.maximum(ns - nr, 0).sum()),
             correct=correct)
    d['conf'] = int(np.minimum(nr, ns).sum()) - correct
    per[uid] = dict(d, ref_speakers=len(spk), DER_percent=100 * (d['miss'] + d['fa'] + d['conf']) / d['total'])
    for kk in tot:
        tot[kk] += d[kk]
res['independent_frame_counter'] = dict(per_meeting=per, totals=tot,
                                        DER_percent=100 * (tot['miss'] + tot['fa'] + tot['conf']) / tot['total'])
(args.out / f'recompute_{split}.json').write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps(dict(split=split, coverage=cov, all_raw_match=res['all_raw_match'], all_pcm_8k_match=res['all_pcm_8k_match'],
                      kaldi=res['kaldi_files_equal_to_stored'], A_eq_B=res['all_outputs_A_equal_B'],
                      h5_sigmoid=res['all_h5_equal_sigmoid'],
                      official={k: (v['DER_percent'], v['equals_stored'], v['components']) for k, v in official.items()},
                      independent=(res['independent_frame_counter']['DER_percent'], tot)), indent=1))
