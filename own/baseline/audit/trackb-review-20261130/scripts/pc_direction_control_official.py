"""Reviewer: the 2026-11-26 synthetic-direction control re-run with the UNMODIFIED official package (pristine export
7db2e47c, unmodified load_model on a scratch copy of checkpoint-v1-with-metadata). Inputs are the stored simulated
microphone signals (model independent; identical in phase-directions-release and phase-directions-geometry), framed
as the control did (4000-sample clips, batch 8 zero-padded). Compared with both stored control outputs."""
import hashlib, json, os, shutil, sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['JAX_PLATFORMS'] = 'cpu'
sys.dont_write_bytecode = True
import numpy as np
ART = Path('/home/yereum/speech-official-XyMSS1')
PRI = ART / 'src/phasecoder-pristine-7db2e47c'
sys.path.insert(0, str(PRI))
from phasecoder_jax import checkpoint_utils, model_hparams, phasecoder_model, utils  # noqa
AUD, SCR = Path(sys.argv[1]), Path(sys.argv[2])
assert hashlib.sha256(Path(phasecoder_model.__file__).read_bytes()).hexdigest().startswith('77ea50be')
ck = SCR / 'ckpt-copy-dc'
if ck.exists(): shutil.rmtree(ck)
shutil.copytree(ART / 'outputs/phasecoder-trackb-20261130/checkpoint-v1-with-metadata', ck)
model = checkpoint_utils.load_model(checkpoint_path=ck, hparams=model_hparams.HParams())
coords = np.array([[.0243, .0243, .0241], [.0243, -.0243, -.0241], [-.0243, .0243, -.0241], [-.0243, -.0243, .0241]])
geom = phasecoder_model.arbitrary_mic_geometry_embeddings(coords)
J = np.arange(37)
grids = {'colab': 360 * J / 37, 'signed': -180 + 10.0 * J, 'colab_plus180': (360 * J / 37 + 180) % 360, 'appendix10_vmin0': 10.0 * J}
circ = lambda a, b: np.minimum(np.abs((a - b) % 360), 360 - np.abs((a - b) % 360))
err = {g: [] for g in grids}; rows = []; nos = 0
for d in range(0, 360, 45):
    rel = np.load(ART / f'outputs/phase-directions-release/{d}.npz'); geo = np.load(ART / f'outputs/phase-directions-geometry/{d}.npz')
    w = rel['waveforms']
    assert np.array_equal(w, geo['waveforms'])
    batch = np.zeros((8, 4000, 4), np.float32); batch[:4] = w
    p = np.asarray(checkpoint_utils.eval_step(model, utils.get_mag_phase_features(batch), geom)[0])[:4]
    cls = p[:, :37].argmax(1); nos += int((p.argmax(1) == 37).sum())
    for g, G in grids.items():
        err[g] += list(circ(G[cls], d))
    rows.append(dict(direction=d, classes=cls.tolist(), argmax38=p.argmax(1).tolist(),
                     equal_to_release_layout_control=bool(np.array_equal(p, rel['azimuth'])),
                     max_abs_diff_release_layout=float(np.max(np.abs(p - rel['azimuth']))),
                     same_classes_as_patched_geometry_control=bool(np.array_equal(cls, geo['azimuth'][:, :37].argmax(1)))))
res = dict(note='reviewer re-run with the unmodified official package; score-independent control (known synthetic directions)',
           windows=32, no_source_argmax_windows=nos,
           MAE_deg={g: float(np.mean(v)) for g, v in err.items()}, max_err_deg={g: float(np.max(v)) for g, v in err.items()},
           rows=rows)
(AUD / 'pc-direction-control-official.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
shutil.rmtree(ck)
