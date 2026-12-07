"""Compare the analytical and image-source paths using physically identical arrays and source IDs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
TREE = BASE / '.artifacts/src/spatex'
REL = Path('src/training/dataset.py')
sys.path.insert(0, str(TREE))


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def peak(wave):
    first, last = np.asarray(wave)[[0, -1]]
    spectrum = np.fft.rfft(last) * np.fft.rfft(first).conj()
    corr = np.fft.irfft(spectrum / np.maximum(abs(spectrum), 1e-10))
    offsets = np.arange(-8, 9)
    return int(offsets[np.argmax(corr[offsets])])


def main():
    native = module('release_dataset', TREE / REL)
    patch = BASE / 'patches/spatex-freefield-arrival.patch'
    results = []
    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp) / REL
        copy.parent.mkdir(parents=True)
        shutil.copy(TREE / REL, copy)
        subprocess.run(['patch','--silent','-p1','-i',str(patch)], cwd=temp, check=True)
        fixed = module('fixed_dataset', copy)
        for subset, angles in [('train-clean-100', [45, 270]), ('dev-clean', [60, 240])]:
            files = sorted((BASE / '.artifacts/data/librispeech-spatex-train/LibriSpeech' / subset).rglob('*.flac'))
            from random import Random
            sources = [native._load_wav(str(files[k]), 8000, 16000, Random(742+k)) for k in [0, -1]]
            xyz = torch.zeros(4, 3)
            xyz[:, 0] = (torch.arange(4) - 1.5) * .04
            _, direct = native._generate_room_rirs(angles, room_dim=[7., 6., 3.], rt60=.18,
                        mic_xyz=xyz, source_distance=2., return_direct=True)
            for i,(speech,az) in enumerate(zip(sources, angles)):
                wave = native.spatialize_source(speech, az, mic_xyz=xyz, rir=direct[i])
                before = native.spatialize_source(speech, az, mic_xyz=xyz)
                after = fixed.spatialize_source(speech, az, mic_xyz=xyz)
                expected = -float(xyz[-1,0]-xyz[0,0])*np.sin(np.deg2rad(az))*8000/343
                reference = peak(wave)
                assert abs(reference-expected) <= .5 and peak(after)==reference and peak(before)==-reference
                assert torch.equal(wave, fixed.spatialize_source(speech, az, mic_xyz=xyz, rir=direct[i]))
                results.append(dict(split=subset, utterance=files[[0,-1][i]].stem, azimuth=az,
                    theoretical_samples=expected, direct_rir=reference, original=peak(before), corrected=peak(after)))
    print(json.dumps(dict(revision=subprocess.check_output(['git','-C',TREE,'rev-parse','HEAD'],text=True).strip(),
        patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(), rows=results),indent=2))


if __name__=='__main__':
    main()
