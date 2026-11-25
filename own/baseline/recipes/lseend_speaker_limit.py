"""Compare the released AMI upper bound with the paper's training-roster definition."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

import hyperpyyaml
import numpy as np
import torch
from lseend_ami import ROOT, SOURCE, load_model, prepare, validation_set

base = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--primary', type=Path, default=ROOT / 'outputs/ls-ami-dev')
parser.add_argument('--output', type=Path, default=ROOT / 'outputs/lseend-ami-dev-speaker-limit')
args = parser.parse_args()
setup = ROOT / 'src/ami'
train = (setup / 'lists/train.meetings.txt').read_text().split()
counts = {}
for meeting in train:
    reference = setup / 'only_words/rttms/train' / (meeting + '.rttm')
    counts[meeting] = len({s.split()[7] for s in reference.read_text().splitlines() if s.strip()})
assert len(counts) == 136 and max(counts.values()) == 5
dataset = ROOT / 'data/ami-dev'
row = min((r for r in json.loads((dataset / 'manifest.json').read_text()) if r['channel'] == 'ihm'),
          key=lambda r: r['frames'])
uid = row['session']
config = SOURCE / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
with config.open() as stream:
    cfg = hyperpyyaml.load_hyperpyyaml(stream)
released = cfg['data']['max_speakers']
assert released == 4
previous = args.primary.resolve()
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    prepare(folder, [row], dataset, 'dev')
    wave_hash = hashlib.sha256((folder / (uid + '.wav')).read_bytes()).hexdigest()
    primary_wave = previous / (uid + '.wav')
    expected = (hashlib.sha256(primary_wave.read_bytes()).hexdigest() if primary_wave.exists() else
                json.loads((previous / (uid + '.wav.sha256.json')).read_text())['original_sha256'])
    assert wave_hash == expected
    features, _, session = validation_set(folder, cfg['data'])[0, cfg['training']['seed']]
    assert session == uid
    with torch.inference_mode():
        net = load_model(cfg)
        prediction, _, _ = net.test([features], [len(features)], max(counts.values()) + 2)
    wider = prediction[0][:, 1:-1].numpy()
old = np.load(previous / (uid + '.npy'), allow_pickle=False)
assert wider.shape == (old.shape[0], released + 1) and old.shape[1] == released
assert np.isfinite(wider).all()
out = args.output.resolve()
out.mkdir()
np.save(out / (uid + '.npy'), wider)
report = dict(split='development', session=uid, yaml_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
              source_sha256=row['sha256'], wave_8k_sha256=wave_hash,
              features_sha256=hashlib.sha256(features.numpy().tobytes()).hexdigest(),
              training_speaker_counts=dict(Counter(counts.values())), five_speaker_training_sessions=sorted(
                  meeting for meeting, number in counts.items() if number == 5),
              released_max=released, paper_training_max=max(counts.values()), frames=len(old),
              four_speaker_logits_sha256=hashlib.sha256(old.tobytes()).hexdigest(),
              five_speaker_logits_sha256=hashlib.sha256(wider.tobytes()).hexdigest(),
              shared_heads_max_logit_difference=float(np.max(np.abs(wider[:, :released] - old))),
              shared_heads_changed_decisions=int(np.count_nonzero((wider[:, :released] > 0) != (old > 0))),
              fifth_head_active_frames=int(np.count_nonzero(wider[:, released] > 0)))
(base / 'evidence/inputs/lseend-speaker-limit.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report), flush=True)
