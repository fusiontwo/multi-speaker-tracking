"""Independent re-score of the LS-EEND AMI runs from the stored native logits (.npy) and the pyannote AMI
only_words reference RTTMs (read directly from src/pyami, not from the run folder).

Three scorers, all implemented here (numpy/scipy only):
  F10  : frame DER on 10 ms frames (released metrics.py construction: labels at 10 ms via rint(t*100),
         hypothesis 100 ms decisions repeated x10), collar 0, no median filter, optimal mapping.
  F100 : frame DER on 100 ms frames (labels[::10], the Lightning test-step construction), optimal mapping.
  CONT : exact continuous-time DER (hypothesis segments at 100 ms boundaries vs reference RTTM times),
         extent UEM = union of ref and hyp extents, collar 0, overlap scored.
Optionally an oracle-SAD variant (frames where the 100 ms reference has no speech are zeroed in the hypothesis, the
sad_func construction that the repository scores) is computed for F100 and F10.

Usage: python rescore_lseend.py OUT.json
"""
import hashlib, json, math, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from der import load_rttm, score_corpus

ROOT = Path('/home/yereum/speech-official-XyMSS1')
O = ROOT / 'outputs'
PYAMI = ROOT / 'src/pyami'
RUNS = {'test': ('lseend-native-test', 'lseend-native-independent-test'),
        'dev': ('lseend-native-dev', 'lseend-native-independent-dev')}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frame_labels(ref, n_frames, rate=8000, shift=80):
    spk = sorted(ref)
    T = np.zeros((n_frames, len(spk)), dtype=np.int8)
    for j, k in enumerate(spk):
        for s, e in ref[k]:
            a = int(np.rint(s * rate / shift)); b = int(np.rint(e * rate / shift))
            a = max(a, 0)
            if a < n_frames:
                T[a:min(b, n_frames), j] = 1
    return T


def frame_der(T, H):
    n = max(len(T), len(H))
    if len(T) < n:
        T = np.vstack([T, np.zeros((n - len(T), T.shape[1]), T.dtype)])
    if len(H) < n:
        H = np.vstack([H, np.zeros((n - len(H), H.shape[1]), H.dtype)])
    T = T.astype(np.int64); H = H.astype(np.int64)
    nr, nh = T.sum(1), H.sum(1)
    C = T.T @ H
    ri, ci = linear_sum_assignment(-C)
    mapped = C[ri, ci].sum()
    total = nr.sum(); miss = np.maximum(0, nr - nh).sum(); fa = np.maximum(0, nh - nr).sum()
    conf = np.minimum(nr, nh).sum() - mapped
    return dict(total=int(total), miss=int(miss), fa=int(fa), conf=int(conf))


def hyp_segments(H100, step=0.1):
    out = {}
    for j in range(H100.shape[1]):
        col = np.concatenate([[0], H100[:, j].astype(np.int8), [0]])
        d = np.diff(col)
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(starts):
            out[f'h{j}'] = [(s * step, e * step) for s, e in zip(starts, ends)]
    return out


def main(outp):
    res = {}
    for split, (a, b) in RUNS.items():
        meetings = (PYAMI / 'lists' / f'{split}.meetings.txt').read_text().split()
        for side, folder in (('A', a), ('B', b)):
            f = O / folder
            recs = {r['uid']: r for r in json.loads((f / 'recordings.json').read_text())}
            dur = {l.split()[0]: float(l.split()[1]) for l in (f / 'reco2dur').read_text().splitlines() if l.strip()}
            acc = {k: dict(total=0, miss=0, fa=0, conf=0) for k in ('F10', 'F100', 'F10_sad', 'F100_sad')}
            cont_ref, cont_hyp, cont_uem = {}, {}, {}
            per = {}
            for m in meetings:
                r = recs[m]
                npy = f / r['native_npy']
                assert sha(npy) == r['native_npy_sha256'], npy
                logits = np.load(npy)
                H100 = (logits > 0).astype(np.int8)   # sigmoid(x) > 0.5  <=>  x > 0
                # cross-check with the stored h5 decisions if h5py is available
                try:
                    import h5py
                    with h5py.File(f / f'{m}.h5', 'r') as h:
                        assert np.array_equal((h['T_hat'][:] > 0.5).astype(np.int8), H100)
                except ImportError:
                    pass
                ref = load_rttm(PYAMI / 'only_words/rttms' / split / f'{m}.rttm')[m]
                # the release dataset reads int(int(reco2dur*100)/10)*10 frames of 10 ms (diarization_dataset.py)
                n10 = int(int(dur[m] * 8000 / 80) / 10) * 10
                assert n10 == 10 * len(H100), (m, n10, len(H100))
                T10 = frame_labels(ref, n10)
                T100 = T10[::10]
                assert len(T100) == len(H100), (m, len(T100), len(H100))
                H10 = np.repeat(H100, 10, axis=0)
                c10 = frame_der(T10, H10)
                c100 = frame_der(T100, H100)
                # oracle-SAD (release sad_func construction on 100 ms labels): zero hypothesis where reference is silent
                sad100 = (T100.max(1) > 0).astype(np.int8)[:, None]
                Hs = H100 * sad100
                # release sad_func: frames with reference speech but no decision get the argmax-posterior speaker
                zero = (Hs.sum(1) == 0) & (sad100[:, 0] == 1)
                Hs = Hs.copy()
                Hs[np.where(zero)[0], np.argmax(logits[zero], axis=1)] = 1
                c100s = frame_der(T100, Hs)
                c10s = frame_der(T10, np.repeat(Hs, 10, axis=0))
                for k, c in (('F10', c10), ('F100', c100), ('F10_sad', c10s), ('F100_sad', c100s)):
                    for q in c:
                        acc[k][q] += c[q]
                cont_ref[m] = ref
                cont_hyp[m] = hyp_segments(H100)
                ons = [s for v in list(ref.values()) + list(cont_hyp[m].values()) for s, _ in v]
                offs = [e for v in list(ref.values()) + list(cont_hyp[m].values()) for _, e in v]
                cont_uem[m] = [(min(ons), max(offs))]
                per[m] = dict(F10=c10, F100=c100, F100_sad=c100s, n10=n10, n100=len(H100))
            out = {}
            for k, c in acc.items():
                out[k] = dict(DER=100.0 * (c['miss'] + c['fa'] + c['conf']) / c['total'], **c)
            der, tot, _ = score_corpus(cont_ref, cont_hyp, cont_uem, meetings)
            out['CONT'] = dict(DER=der, **tot)
            res[f'{split} {side}'] = dict(folder=str(f), n=len(meetings), scores=out, per_meeting=per)
            print(split, side, {k: round(v['DER'], 6) for k, v in out.items()}, {k: v['total'] for k, v in out.items()}, flush=True)
    Path(outp).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
