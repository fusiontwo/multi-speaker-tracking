"""Reviewer: independent re-inference of PhaseCoder Track B. The unmodified official loader (pristine export) restores
a scratch copy of checkpoint-v1-with-metadata (so nothing is written next to the evaluated copy); own input pipeline
(registration item 3: resample_poly(x, 1, 3), 4000-sample frames, 4352-sample centred input, zero padding); the
stored posteriors are compared bit for bit. A reviewer-only level diagnostic (gains 10, 100) is added: it never
counts as a result. CPU only."""
import hashlib, json, os, shutil, sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
sys.dont_write_bytecode = True
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ART = Path('/home/yereum/speech-official-XyMSS1')
PRI = ART / 'src/phasecoder-pristine-7db2e47c'
OUT = ART / 'outputs/phasecoder-trackb-20261130'
AUD, SCR = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(PRI))
from phasecoder_jax import checkpoint_utils, model_hparams, phasecoder_model, utils  # noqa: E402
import jax, jax.numpy as jnp  # noqa: E402
from flax import nnx  # noqa: E402
assert Path(phasecoder_model.__file__).resolve().parent == (PRI / 'phasecoder_jax').resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(phasecoder_model.__file__) == '77ea50be4e6d3ec5f13fb7445bf65dadbc953aa4af529f513bb04ff2efeae125'
assert sha(checkpoint_utils.__file__) == '27a6956bb0b6e2896df81e8bd037a642f81457dbc688029f8bd9a6b12a83dbfb'
assert jax.default_backend() == 'cpu'

ck = SCR / 'ckpt-copy'
if ck.exists():
    shutil.rmtree(ck)
shutil.copytree(OUT / 'checkpoint-v1-with-metadata', ck)
hp = model_hparams.HParams()
model = checkpoint_utils.load_model(checkpoint_path=ck, hparams=hp)
_, state = nnx.split(model)
mine = {}
for path, leaf in jax.tree_util.tree_flatten_with_path(state)[0]:
    a = np.asarray(leaf)
    mine[jax.tree_util.keystr(path)] = (str(a.dtype), list(a.shape), hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
stored = {r['name']: (r['dtype'], r['shape'], r['sha256']) for r in json.loads((OUT / 'A/loader-check.json').read_text())['tensors_fingerprint']}
loader = dict(tensors=len(mine), equal_to_stored_fingerprint=mine == stored,
              differing=[k for k in mine if stored.get(k) != mine[k]],
              sin_embeddings_pe=mine.get("['sin_embeddings']['pe'].value"))

recs = json.loads((OUT / 'A/recordings.json').read_text())
rows, level = [], []
GAINS = (1.0, 10.0, 100.0)
J = np.arange(37)
circ = lambda a, b: np.minimum(np.abs((a - b) % 360), 360 - np.abs((a - b) % 360))
diag = {g: dict(nosrc=0, n=0, err_signed=[], err_colab=[], same_dir_class_as_gain1=0) for g in GAINS}
for r in recs:
    rec = r['recording']
    sr, x = wavfile.read(ART / 'data/locata' / rec / 'audio_array_benchmark2.wav')
    assert sr == 48000 and x.dtype == np.float64
    x16 = resample_poly(x[:, :8], 1, 3, axis=0).astype(np.float32)
    n = len(x16) // 4000
    with np.load(OUT / 'A' / f"{r['tag']}.npz") as z:
        st = z['posteriors']; vad = z['vad_fraction']; truth = z['truth_paper_deg']; emb_st = z['mic_embeddings']
        coords = z['mic_coordinates_m']
    emb = phasecoder_model.arbitrary_mic_geometry_embeddings(coords, embedding_dim=hp.transformer_embed_dim)
    post = {g: [] for g in GAINS}
    for k in range(n):
        lo, hi = 4000 * k - 176, 4000 * k + 4176
        seg = np.zeros((4352, 8), np.float32)
        a, b = max(lo, 0), min(hi, len(x16))
        seg[a - lo:b - lo] = x16[a:b]
        for g in GAINS:
            inp = (seg * np.float32(g))[None]
            az, _, _, _ = checkpoint_utils.eval_step(model, utils.get_mag_phase_features(jnp.array(inp), hparams=hp), emb)
            post[g].append(np.array(az[0]))
    P = {g: np.stack(v).astype(np.float32) for g, v in post.items()}
    scored = (vad >= 0.5).any(1)
    rms = float(np.sqrt(np.mean(x16[: n * 4000].astype(np.float64) ** 2)))
    level.append(dict(recording=rec, rms_16k=rms, rms_dbfs=20 * np.log10(rms)))
    rows.append(dict(recording=rec, frames=n, stored_frames=len(st), embeddings_equal=bool(np.array_equal(emb, emb_st)),
                     posteriors_bit_identical=bool(P[1.0].tobytes() == st.tobytes()),
                     max_abs_diff=float(np.max(np.abs(P[1.0].astype(np.float64) - st)))))
    c1 = P[1.0][:, :37].argmax(1)
    for g in GAINS:
        cls = P[g][:, :37].argmax(1)
        act = vad >= 0.5
        for k in np.flatnonzero(scored):
            d = diag[g]; d['n'] += 1
            d['nosrc'] += int(P[g][k].argmax() == 37)
            d['same_dir_class_as_gain1'] += int(cls[k] == c1[k])
            d['err_signed'].append(float(circ(-180 + 10.0 * cls[k], truth[k][act[k]]).min()))
            d['err_colab'].append(float(circ(360.0 * cls[k] / 37, truth[k][act[k]]).min()))
    print(rec, n, rows[-1]['posteriors_bit_identical'], flush=True)

# synthetic control level for comparison (release-layout control waveforms, fractional full scale)
syn = []
for f in sorted((ART / 'outputs/phase-directions-release').glob('*.npz')):
    with np.load(f) as z:
        syn.append(float(np.sqrt(np.mean(z['waveforms'].astype(np.float64) ** 2))))
summary = dict(
    loader=loader,
    reinference=dict(recordings=len(rows), frames=sum(r['frames'] for r in rows),
                     all_frame_counts_equal=all(r['frames'] == r['stored_frames'] for r in rows),
                     all_embeddings_equal=all(r['embeddings_equal'] for r in rows),
                     bit_identical_recordings=sum(r['posteriors_bit_identical'] for r in rows),
                     max_abs_diff=max(r['max_abs_diff'] for r in rows), rows=rows),
    level_diagnostic=dict(note='reviewer diagnostic only (input gain is not part of the registration; never a result)',
                          locata_rms_dbfs_min=min(l['rms_dbfs'] for l in level), locata_rms_dbfs_max=max(l['rms_dbfs'] for l in level),
                          locata_rms_dbfs_median=float(np.median([l['rms_dbfs'] for l in level])),
                          synthetic_release_control_window_rms_dbfs=[float(20 * np.log10(s)) for s in syn],
                          by_gain={str(g): dict(scored_frames=d['n'], no_source_rate_percent=100.0 * d['nosrc'] / d['n'],
                                                direction_class_same_as_gain1_percent=100.0 * d['same_dir_class_as_gain1'] / d['n'],
                                                MAE_signed_deg=float(np.mean(d['err_signed'])),
                                                Acc10_signed_percent=float(100 * np.mean(np.array(d['err_signed']) <= 10)),
                                                MAE_colab_deg=float(np.mean(d['err_colab']))) for g, d in diag.items()},
                          per_recording_level=level))
(AUD / 'pc-reinfer.json').write_text(json.dumps(summary, indent=1))
print(json.dumps({k: (v if k != 'reinference' else {kk: vv for kk, vv in v.items() if kk != 'rows'}) for k, v in summary.items()
                  if k != 'level_diagnostic'}, indent=1))
print(json.dumps({k: v for k, v in summary['level_diagnostic'].items() if k != 'per_recording_level'}, indent=1))
shutil.rmtree(ck)
