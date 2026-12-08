"""Check the CLI SAD decisions against saved author outputs and ordered float channels."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import numpy as np
import soundfile as sf

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root))
from research_baseline.inference.run import lseend_oracle_activity, prepare_audio


def verify_sad():
    base = root / '.artifacts/outputs/lseend-paperfaithful-20261202'
    results = {}
    for side in ('A', 'B'):
        for split in ('test', 'dev'):
            folder = base / side / f'run-{split}-S5'
            counts = []
            for raw in sorted((folder/'h5').glob('*.h5')):
                with h5py.File(raw) as source, h5py.File(folder/'oracle-sad'/raw.name) as oracle:
                    active = lseend_oracle_activity(source['T_hat'][:], base/side/f'data-{split}/segments', raw.stem)
                    np.testing.assert_array_equal(active, oracle['T_hat'][:])
                counts.append(len(active))
            assert len(counts) == (16 if split == 'test' else 18)
            results[f'{side}-{split}'] = dict(recordings=len(counts), posterior_frames=sum(counts))
    with TemporaryDirectory() as folder:
        segments = Path(folder)/'segments'
        segments.write_text('')
        post = np.ones((5, 3))
        assert not lseend_oracle_activity(post, segments, 'silent').any()
        segments.write_text('utt another-recording 0 1\n')
        try:
            lseend_oracle_activity(post, segments, 'missing')
        except ValueError as exc:
            assert 'no oracle SAD segments' in str(exc)
        else:
            raise AssertionError('accepted the wrong recording ID')
    return results


def verify_channels():
    wave = np.random.default_rng(12530).uniform(-1.5, 1.5, (8000, 16)).astype('float32')
    selection = [14, 1, 5, 0]
    with TemporaryDirectory() as name:
        folder = Path(name)
        src = folder/'float.wav'
        sf.write(src, wave, 16000, subtype='FLOAT')
        path, count = prepare_audio(SimpleNamespace(audio=src, model='phasecoder', uma16_channels=selection), folder)
        observed, rate = sf.read(path, dtype='float32')
    reference = wave[:,selection]
    assert count == 4 and rate == 16000
    np.testing.assert_array_equal(observed, reference)
    return dict(samples=observed.size, formerly_clipped=int((np.abs(reference)>1).sum()),
                sha256=hashlib.sha256(observed.tobytes()).hexdigest())


if __name__ == '__main__':
    result = dict(official_oracle=verify_sad(), float_channels=verify_channels())
    (here/'audio-verification.json').write_text(json.dumps(result, indent=2)+'\n')
