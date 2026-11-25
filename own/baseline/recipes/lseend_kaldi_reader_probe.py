"""Compare the official Kaldi file and pipe readers on identical AMI development PCM."""
import hashlib
import json
from pathlib import Path
import shlex
import tempfile

import hyperpyyaml
import numpy as np
import torch

from lseend_ami import ROOT, SOURCE, load_model, prepare, validation_set
from datasets.kaldi_data import load_wav


base = Path(__file__).resolve().parents[1]
dataset = ROOT / 'data/ami-dev'
previous = ROOT / 'outputs/ls-ami-dev'
rows = [r for r in json.loads((dataset / 'manifest.json').read_text()) if r['channel'] == 'ihm']
row = min(rows, key=lambda r: r['frames'])
uid = row['session']
with (SOURCE / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml').open() as stream:
    config = hyperpyyaml.load_hyperpyyaml(stream)


def comparison(left, right):
    assert left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all()
    return dict(shape=list(left.shape), dtypes=[str(x.dtype) for x in (left, right)],
                sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in (left, right)],
                changed=int(np.count_nonzero(left != right)), max_abs=float(np.max(np.abs(left-right))))


with tempfile.TemporaryDirectory() as temp:
    path = Path(temp)
    prepare(path, [row], dataset, 'dev')
    wave = path / (uid + '.wav')
    wave_sha = hashlib.sha256(wave.read_bytes()).hexdigest()
    assert wave_sha == json.loads((previous / (uid + '.wav.sha256.json')).read_text())['original_sha256']
    pipe = f'cat -- {shlex.quote(str(wave))} |'
    x, y = load_wav(str(wave)), load_wav(pipe)
    pcm = comparison(x[0], y[0])
    assert x[1] == y[1] == 8000 and pcm['changed'] == 0
    read = lambda: validation_set(path, config['data'])[0, config['training']['seed']]
    direct, direct_labels, direct_id = read()
    (path / 'wav.scp').write_text(f'{uid} {pipe}\n')
    piped, piped_labels, piped_id = read()
    assert direct_id == piped_id == uid and torch.equal(direct_labels, piped_labels)
    features = comparison(direct.numpy(), piped.numpy())
    logits = None
    if features['changed']:
        net = load_model(config)
        with torch.inference_mode():
            prediction, _, _ = net.test([piped], [len(piped)], config['data']['max_speakers'] + 2)
        fresh = prediction[0][:, 1:-1].numpy()
        stored = np.load(previous / (uid + '.npy'), allow_pickle=False)
        logits = comparison(stored, fresh)
        logits['changed_activity_decisions_at_0_logit'] = int(np.count_nonzero((fresh > 0) != (stored > 0)))
    report = dict(uid=uid, split='development', selection='shortest headset-mix recording',
                  raw_16k_sha256=row['sha256'], wave_8k_sha256=wave_sha, input=pcm, features=features, logits=logits)
out = base / 'evidence/inputs/lseend-kaldi-reader.json'
out.write_text(json.dumps(report, indent=2) + '\n')
print(uid, features['changed'], logits)
