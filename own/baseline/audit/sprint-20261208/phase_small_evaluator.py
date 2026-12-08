"""Check the Small evaluator on centered arrays and on the archived benchmark geometries."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'recipes'))
import phasecoder_1p5m_eval_20261202 as small


def main():
    model = small.RetrainModel()
    def released(coords):
        with np.errstate(invalid='ignore'):
            return model.phasecoder_model.arbitrary_mic_geometry_embeddings(
                np.asarray(coords, dtype=np.float64), embedding_dim=model.hp.transformer_embed_dim)
    archived = {}
    for side in ('A','B'):
        inputs = ROOT/'.artifacts/outputs/phasecoder-paperfaithful-20261202'/side
        coords = [json.loads((inputs/'rsl/array-geometry.json').read_bytes())['meters']]
        for path in sorted((inputs/'locata').glob('*.npz')):
            with np.load(path, allow_pickle=False) as arrays:
                coords.append(arrays['mic_coordinates_m'])
        assert len(coords) == 40
        for xyz in coords:
            value = model.embeddings(xyz)
            assert np.isfinite(value).all()
            np.testing.assert_array_equal(value, released(xyz))
        archived[side] = dict(rsl_geometries=1, locata_recordings=len(coords)-1, exact=len(coords))
    development = ROOT/'.artifacts/data/librispeech-spatex-train/LibriSpeech/dev-clean'
    speakers = sorted(p for p in development.iterdir() if p.is_dir())
    rows = []
    for i, channels in enumerate((3,5,7)):
        xyz = np.array([[0,0,0], [1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]])[:channels]/32
        old, fixed = released(xyz), model.embeddings(xyz)
        assert np.count_nonzero(~np.isfinite(old)) == 128 and not fixed[0].any()
        np.testing.assert_array_equal(old[1:], fixed[1:])
        np.testing.assert_array_equal(fixed, model.embeddings(xyz+[1.5,-2,.5]))
        np.testing.assert_allclose(fixed, small.R.mpe_batch(xyz[None])[0], rtol=0, atol=1e-12)
        source = next(iter(sorted(speakers[i].rglob('*.flac'))))
        utterance, rate = sf.read(source)
        assert rate == 16000 and len(utterance) >= 8000
        # Use a reproducible voiced excerpt selected by dry energy, before model inference.
        blocks = utterance[:len(utterance)//8000*8000].reshape(-1,8000)
        start = 8000*int(np.argmax((blocks*blocks).mean(1)))
        mono = utterance[start:start+8000]
        distances = np.linalg.norm(np.array([2.,-1.,0.5])-xyz, axis=1)
        time = np.arange(len(mono))
        wave = np.stack([np.interp(time-rate*d/343, time, mono, left=0, right=0)/d for d in distances], axis=1)
        wave = wave[:8000].reshape(2,4000,channels).astype('f4')
        assert np.any(wave)
        previous = model.run(wave, old, batch=2)
        current = model.run(wave, fixed, batch=2)
        assert not np.isfinite(previous).any() and np.isfinite(current).all()
        np.testing.assert_allclose(current.sum(1), 1, atol=1e-6, rtol=0)
        rows.append(dict(channels=channels,source=source.stem,start_sample=start,old_nonfinite=int((~np.isfinite(previous)).sum()),
                         new_nonfinite=int((~np.isfinite(current)).sum()),posterior_values=current.size,
                         classes=current.argmax(1).tolist(),wave_sha256=hashlib.sha256(wave.tobytes()).hexdigest()))
    model.check_checkpoint_unchanged()
    (HERE/'phase-small-evaluator.json').write_text(json.dumps(dict(checkpoint=model.ckpt_sha,
        tag=model.meta['tag'], archived_geometry=archived, development=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
