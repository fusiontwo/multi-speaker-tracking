"""Evaluate a given LS-EEND speaker upper bound on a whole AMI raw split (PROTOCOL.md 2026-12-01 registration: the third official
reading, max_speakers = 8). Same code path as recipes/lseend_training_max_eval.py (the 5 control); only the bound is a parameter.
    env/lseend/bin/python recipes/lseend_speaker_bound_eval.py test|dev OUT --bound 8
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import h5py
import hyperpyyaml
import numpy as np
import torch
from lseend_ami import ROOT, SOURCE, load_model, prepare, validation_set
from metrics import DiarizationErrorRate, gen_ref
from sad_post_process import sad_post_proposs

parser = argparse.ArgumentParser()
parser.add_argument('split', choices=('dev', 'test'))
parser.add_argument('output', type=Path)
parser.add_argument('--primary', type=Path)
parser.add_argument('--pilot-output', type=Path, default=ROOT / 'outputs/lseend-ami-dev-speaker-limit')
parser.add_argument('--bound', type=int, required=True)
args = parser.parse_args()
dest = args.output.resolve()
dest.mkdir(parents=True, exist_ok=True)
base = Path(__file__).resolve().parents[1]
pilot = json.loads((base / 'evidence/inputs/lseend-speaker-limit.json').read_text())
bound = args.bound
source = ROOT / 'data' / ('ami-dev' if args.split == 'dev' else 'ami')
rows = [r for r in json.loads((source / 'manifest.json').read_text()) if r['channel'] == 'ihm']
roster = (ROOT / 'src/ami/lists' / (args.split + '.meetings.txt')).read_text().split()
assert len(rows) == len(roster) and {r['session'] for r in rows} == set(roster)
config = SOURCE / 'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml'
assert hashlib.sha256(config.read_bytes()).hexdigest() == pilot['yaml_sha256']
with config.open() as stream:
    cfg = hyperpyyaml.load_hyperpyyaml(stream)
net = load_model(cfg)
previous = args.primary or ROOT / 'outputs' / ('ls-ami-dev' if args.split == 'dev' else 'ls-ami-main')
oracle = dest / 'oracle-sad'
oracle.mkdir(exist_ok=True)
items = []

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

for row in rows:
    uid = row['session']
    mark = dest / (uid + '.completed.json')
    h5 = dest / (uid + '.h5')
    oh5 = oracle / h5.name
    if mark.exists():
        item = json.loads(mark.read_text())
        assert sha(h5) == item['posterior_sha256'] and sha(oh5) == item['oracle_sha256']
        assert sha(source / row['file']) == item['raw_sha256'] == row['sha256']
        items.append(item)
        continue
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        prepare(work, [row], source, args.split)
        wave_hash = sha(work / (uid + '.wav'))
        primary_wave = previous / (uid + '.wav')
        expected = sha(primary_wave) if primary_wave.exists() else json.loads((previous / (uid + '.wav.sha256.json')).read_text())['original_sha256']
        assert wave_hash == expected
        features, _, session = validation_set(work, cfg['data'])[0, cfg['training']['seed']]
        assert session == uid
        feature_hash = hashlib.sha256(features.numpy().tobytes()).hexdigest()
        if args.split == 'dev' and uid == pilot['session'] and bound == pilot['paper_training_max']:
            assert uid == pilot['session'] and feature_hash == pilot['features_sha256'] and row['sha256'] == pilot['source_sha256']
            logits = np.load(args.pilot_output / (uid + '.npy'), allow_pickle=False)
            assert hashlib.sha256(logits.tobytes()).hexdigest() == pilot['five_speaker_logits_sha256']
        else:
            with torch.inference_mode():
                prediction, _, _ = net.test([features], [len(features)], bound + 2)
            logits = prediction[0][:, 1:-1].numpy()
        assert logits.shape == (len(features), bound) and np.isfinite(logits).all()
        with h5py.File(work / h5.name, 'w') as stream:
            stream['T_hat'] = 1 / (1 + np.exp(-logits))
        cfg['data']['val_data_dir'] = str(work)
        oracle_work = work / 'oracle'
        oracle_work.mkdir()
        sad_post_proposs(cfg, str(work), str(oracle_work), threshold=.5, median=1)
        components = {}
        for label, folder in [('standard', work), ('oracle', oracle_work)]:
            metric = DiarizationErrorRate(collar=0, skip_overlap=False)
            gen_ref(cfg, str(folder), metric, threshold=.5, median=1)
            components[label] = {k: float(v) for k, v in metric.accumulated_.items()}
        shutil.copyfile(work / h5.name, h5)
        shutil.copyfile(oracle_work / h5.name, oh5)
        item = dict(uid=uid, raw_sha256=row['sha256'], wave_8k_sha256=wave_hash, features_sha256=feature_hash,
                    posterior_sha256=sha(h5), oracle_sha256=sha(oh5), frames=len(features),
                    fifth_head_active_frames=int((logits[:, -1] > 0).sum()), components=components)
    mark.write_text(json.dumps(item, indent=2) + '\n')
    items.append(item)
    print(uid, len(items), len(rows), flush=True)
assert {r['uid'] for r in items} == set(roster)
scores = {}
for label in ('standard', 'oracle'):
    totals = {k: sum(r['components'][label][k] for r in items) for k in items[0]['components'][label]}
    scores[label] = dict(components=totals, DER_percent=100 * sum(totals[k] for k in (
        'confusion', 'false alarm', 'missed detection')) / totals['total'])
(dest / 'score.json').write_text(json.dumps(dict(split=args.split, upper_bound=bound, recordings=len(items),
    checkpoint_sha256=sha(ROOT / 'models/lseend/ami.ckpt'), yaml_sha256=pilot['yaml_sha256'],
    scores=scores, inputs=items), indent=2) + '\n')
