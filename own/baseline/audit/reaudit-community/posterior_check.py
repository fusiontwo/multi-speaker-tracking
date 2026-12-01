"""Independent check of the input-definition evidence (post-hoc decisions community-aishell4-channel0,
community-alimeeting-channel1, community-ava-excerpts) against the authors' published segmentation posteriors and
frame targets (huggingface aplaquet/IS2024-powerset-calibration @ f16484d; writer code FrenchKrab/powerset_calibration
@ 5be6d10 src/powerset_calibration/inference.py, sha256 2754c739...).

Inputs (prepared outside the repository, see FINDINGS.md):
  NPZ/<corpus>/<uri>.npz : per-file arrays converted from the parquet (uem, out_k, ref_k), parquet hash-checked
                           (AVA full file sha256 = HF LFS oid) or read by HTTP byte ranges (AliMeeting, AISHELL: columns
                           uem, out_0, out_1, ref_*, uri, dataset + footer).
  CKPT                   : pretrained@epoch109.ckpt, sha256 cf1c35fd... = HF LFS oid.
For each corpus: (1) frame targets of the local reference (the one the Community-1 run scored) versus the published
frame targets on every chunk; (2) posteriors of the published checkpoint on local audio candidates versus the published
posteriors on selected chunks.  CPU only.

Run: CUDA_VISIBLE_DEVICES= nice -n 19 <env/community python> -I posterior_check.py <repo> <NPZ dir> <CKPT> <safe_ckpt.py dir> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

BASE = Path(sys.argv[1]).resolve(); NPZ = Path(sys.argv[2]); CKPT = sys.argv[3]; sys.path.insert(0, sys.argv[4]); OUT = Path(sys.argv[5])
from safe_ckpt import load  # noqa: E402
from pyannote.core import Segment  # noqa: E402
from pyannote.database.util import load_rttm, load_uem  # noqa: E402
from pyannote.audio.models.segmentation import PyanNet  # noqa: E402

torch.set_num_threads(2)
ROOT = (BASE / '.artifacts').resolve(); OUTS = ROOT / 'outputs'
ck = load(CKPT)
hp = ck['hyper_parameters']
model = PyanNet(sincnet=hp['sincnet'], lstm=hp['lstm'], linear=hp['linear'], sample_rate=hp['sample_rate'], num_channels=hp['num_channels'])
model.specifications = ck['pyannote.audio']['specifications']
model.build()
missing = model.load_state_dict(ck['state_dict'], strict=True)
model.activation = torch.nn.Softmax(dim=-1)
model.eval()
DUR, NF, STEP, SR = 5.0, 293, 1.25, 16000
W, S = int(DUR * SR), int(STEP * SR)


def posteriors(chunks):
    with torch.inference_mode():
        x = torch.from_numpy(np.stack(chunks)[:, None, :].astype(np.float32))
        return model(x).numpy()  # (n, 293, 7)


def ref_targets(ref, uem, nchunks, labels):
    out = np.zeros((nchunks, NF, len(labels)), dtype=np.int8); u = np.zeros((nchunks, NF), dtype=np.int8)
    um = uem.support().to_annotation().rename_labels(mapping={l: 'uem' for l in uem.support().to_annotation().labels()})
    for i in range(nchunks):
        ext = Segment(i * STEP, i * STEP + DUR)
        out[i] = ref.discretize(support=ext, resolution=DUR / NF, duration=DUR, labels=labels).data > 0.5
        u[i] = (um.discretize(support=ext, resolution=DUR / NF, duration=DUR, labels=['uem']).data[:, 0] > 0.5)
    return out, u


def read_chunks(path, idx, channel):
    """channel: int index, 'mean' (pyannote downmix) or None (mono file)."""
    res = []
    if not Path(path).exists():  # e.g. dangling links into a cleared /dev/shm
        return None
    with sf.SoundFile(path) as f:
        for i in idx:
            f.seek(i * S); x = f.read(W, dtype='float32', always_2d=True)
            if x.shape[0] < W: return None
            res.append(x.mean(axis=1) if channel == 'mean' else x[:, 0 if channel is None else channel])
    return res


def compare(pub, uri, idx, cands):
    out = {}
    pubk = [k for k in ('out_0', 'out_1', 'out_2', 'out_3', 'out_4', 'out_5', 'out_6') if k in pub]
    P = np.stack([pub[k].reshape(-1, NF) for k in pubk], axis=-1)  # (chunks, 293, K)
    for name, (path, ch) in cands.items():
        x = read_chunks(path, idx, ch)
        if x is None: out[name] = None; continue
        mine = posteriors(x)[..., :len(pubk)]
        d = np.abs(mine - P[idx])
        out[name] = dict(mean_abs=float(d.mean()), max_abs=float(d.max()),
                         argmax_agree=float((mine.argmax(-1) == P[idx].argmax(-1)).mean()) if len(pubk) == 7 else None)
    return out


res = dict(checkpoint_sha256='cf1c35fd1e2579b19edcba43f1f3c2263c2fb73be8f8c290f6874daf2a91c073', load_state_dict=str(missing), corpora={})

# ---------------- AVA-AVD
ava = {}
prot = OUTS / 'community-benchmark-ava-excerpts/protocol'
uemA = load_uem(str(prot / 'test.uem'))
fixed = {r['uid']: r for r in json.load(open(ROOT / 'data/ava-avd/fixed-window/manifest.json'))}
toplvl = {}
for p in (ROOT / 'data/ava-avd').glob('*.clips.json'):
    for r in json.load(open(p)): toplvl[r['uid']] = r
for uri in sorted(json.load(open(NPZ / 'ava/index.json'))['files']):
    pub = np.load(NPZ / 'ava' / f'{uri}.npz'); n = len(pub['uem']) // NF
    ref = load_rttm(str(prot / 'truth' / f'{uri}.rttm'))[uri].crop(uemA[uri]); labels = sorted(ref.labels())
    pref = np.stack([pub[f'ref_{k}'].reshape(n, NF) for k in range(len(labels))], -1)
    extra = [k for k in range(16) if f'ref_{k}' in pub and k >= len(labels) and (pub[f'ref_{k}'] >= 0).any()]
    mine, mu = ref_targets(ref, uemA[uri], n, labels)
    idx = [i for i in (0, 100, 108) if i < n - 4]
    cands = {'benchmark_excerpt_timestamp_cut': (str(next((prot / 'audio').glob(uri + '.*')).resolve()), None),
             'fixed_window_sample_index': (fixed[uri]['file'], None),
             'ava_avd_repository_clip': (toplvl[uri]['file'], None) if uri in toplvl else None}
    cands = {k: v for k, v in cands.items() if v}
    ava[uri] = dict(chunks=n, labels=len(labels), extra_published_label_columns=extra,
                    ref_frames_differing=int((mine != pref).sum()), uem_frames_differing=int((mu != pub['uem'].reshape(n, NF)).sum()),
                    posteriors=compare(pub, uri, idx, cands))
res['corpora']['ava'] = ava
summ = {}
for c in ('benchmark_excerpt_timestamp_cut', 'fixed_window_sample_index', 'ava_avd_repository_clip'):
    v = [x['posteriors'][c]['mean_abs'] for x in ava.values() if x['posteriors'].get(c)]
    if not v: summ[c] = None; continue
    summ[c] = dict(files=len(v), median_mean_abs=float(np.median(v)), max_mean_abs=float(max(v)), files_below_1e_4=int(sum(x < 1e-4 for x in v)))
res['ava_summary'] = dict(posteriors=summ, ref_frames_differing_total=sum(x['ref_frames_differing'] for x in ava.values()),
                          uem_frames_differing_total=sum(x['uem_frames_differing'] for x in ava.values()),
                          files_ref_identical=sum(x['ref_frames_differing'] == 0 for x in ava.values()))
print('AVA', json.dumps(res['ava_summary']), flush=True)

# ---------------- AliMeeting and AISHELL-4 (multichannel)
for corpus, run, audio_of in (
        ('alimeeting', 'community-benchmark-alimeeting-channel1', lambda u: ROOT / 'data/alimeeting-far-8ch' / f'{u}.wav'),
        ('aishell', 'community-benchmark-aishell4', lambda u: ROOT / 'data/aishell4/test/wav' / f'{u}.flac')):
    prot = OUTS / run / 'protocol'; uem = load_uem(str(prot / 'test.uem'))
    per = {}
    for uri in sorted(json.load(open(NPZ / corpus / 'index.json'))['files']):
        pub = np.load(NPZ / corpus / f'{uri}.npz'); n = len(pub['uem']) // NF
        ref = load_rttm(str(prot / 'truth' / f'{uri}.rttm'))[uri].crop(uem[uri]); labels = sorted(ref.labels())
        pref = np.stack([pub[f'ref_{k}'].reshape(n, NF) for k in range(len(labels))], -1)
        mine, mu = ref_targets(ref, uem[uri], n, labels)
        idx = list(range(0, 12)) + [n // 2, n // 2 + 1]
        cands = {'channel_0': (str(audio_of(uri)), 0), 'channel_1': (str(audio_of(uri)), 1), 'downmix_mean': (str(audio_of(uri)), 'mean')}
        per[uri] = dict(chunks=n, labels=len(labels), ref_frames_differing=int((mine != pref).sum()),
                        uem_frames_differing=int((mu != pub['uem'].reshape(n, NF)).sum()), posteriors=compare(pub, uri, idx, cands))
        print(corpus, uri, per[uri]['ref_frames_differing'], {k: round(v['mean_abs'], 7) for k, v in per[uri]['posteriors'].items()}, flush=True)
    summ = {}
    for c in ('channel_0', 'channel_1', 'downmix_mean'):
        v = [x['posteriors'][c]['mean_abs'] for x in per.values()]
        best = sum(min(x['posteriors'], key=lambda k: x['posteriors'][k]['mean_abs']) == c for x in per.values())
        summ[c] = dict(files=len(v), median_mean_abs=float(np.median(v)), max_mean_abs=float(max(v)), files_where_best=int(best))
    res['corpora'][corpus] = per
    res[corpus + '_summary'] = dict(posteriors=summ, ref_frames_differing_total=sum(x['ref_frames_differing'] for x in per.values()),
                                    files_ref_identical=sum(x['ref_frames_differing'] == 0 for x in per.values()),
                                    uem_frames_differing_total=sum(x['uem_frames_differing'] for x in per.values()))
    print(corpus, json.dumps(res[corpus + '_summary']), flush=True)
OUT.write_text(json.dumps(res, indent=1) + '\n')
