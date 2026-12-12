"""Test whether the author's released streaming prediction distinguishes two librosa STFT defaults."""
from collections import Counter
from functools import partial
import hashlib
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

import hyperpyyaml
import librosa
import torch

from lseend_ami import BASE, ROOT, SOURCE
from lseend_ami_resampling_probe import sha
from streaming_infer_dia import predict
from datasets.feature import extract_fbank


def main():
    evidence = BASE / 'evidence/inputs'
    reference = json.loads((evidence / 'lseend-independent-example.json').read_bytes())['sha256']
    author = SOURCE / 'test_samples'
    wav = author / 'mix_0000176.wav'
    golden = author / 'streaming_predicted.rttm'
    ckpt = ROOT / 'models/lseend/simu_1-8spk.ckpt'
    config = SOURCE / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_infer.yaml'
    defaults = json.loads((evidence / 'lseend-ami-librosa-padding.json').read_bytes())
    assert librosa.__version__ == defaults['comparison_librosa'] == '0.8.1'
    assert inspect.signature(librosa.stft).parameters['pad_mode'].default == 'reflect'
    assert (sha(wav), sha(golden), sha(ckpt), sha(config)) == tuple(
        reference[k] for k in ('source_audio', 'released_prediction', 'checkpoint', 'config'))
    constant = ROOT / 'outputs/ls-example.rttm'
    assert sha(constant) == reference['first_prediction'] == sha(ROOT / 'outputs/ls-example-independent.rttm')
    with config.open() as stream:
        cfg = hyperpyyaml.load_hyperpyyaml(stream)
    d = cfg['data']
    opts = dict(context_size=d['context_recp'], input_transform=d['feat_type'],
                frame_size=d['feat']['win_length'], frame_shift=d['feat']['hop_length'], subsampling=d['subsampling'])
    actual = extract_fbank(str(wav), **opts)
    with patch.object(librosa, 'stft', partial(librosa.stft, pad_mode='constant')):
        fixed = extract_fbank(str(wav), **opts)
    folder = ROOT / 'outputs/lseend-release-example-reflect'
    folder.mkdir(exist_ok=False)
    pyout = folder / 'predicted.rttm'
    predict(str(wav), cfg, str(ckpt), output_rttm=str(pyout), compare_with_batch=False)
    expected_lines = Counter(golden.read_text().splitlines())
    measured_lines = Counter(pyout.read_text().splitlines())
    metrics = dict(official_input_sha256=sha(wav), checkpoint_sha256=sha(ckpt), config_sha256=sha(config),
                   raw_environment=sys.executable, torch=str(torch.__version__), librosa=librosa.__version__,
                   source_sha256=sha(SOURCE / 'streaming_infer_dia.py'), feature_source_sha256=sha(SOURCE / 'datasets/feature.py'),
                   feature_shape=list(actual.shape), different_features=int(torch.count_nonzero(actual != fixed)),
                   feature_sha256={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in [('reflect',actual),('constant',fixed)]},
                   author_prediction_sha256=sha(golden), constant_prediction_sha256=sha(constant),
                   reflect_prediction_sha256=sha(pyout), official_segments=sum(expected_lines.values()),
                   reflect_segments=sum(measured_lines.values()), missing_lines=list((expected_lines-measured_lines).elements()),
                   new_lines=list((measured_lines-expected_lines).elements()),
                   applies_to='Released simulation input and simulation checkpoint. Author AMI 8 kHz conversion remains separate.')
    dest = evidence / 'lseend-release-example-stft-padding.json'
    tmp = dest.with_suffix('.pending')
    tmp.write_text(json.dumps(metrics, indent=2) + '\n')
    tmp.replace(dest)
    print(metrics, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
