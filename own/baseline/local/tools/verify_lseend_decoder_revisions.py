"""Run the original and streaming-release LS-EEND decoders on the same AMI dev features."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
import yaml

from lseend_backend_probe import base, config_path, folder, published, root, read, sha


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def evaluate(revision, work, config, state, features):
    repo = root / 'src/lseend'
    tree = 'LS-EEND/nnet/'
    package = 'rev_' + revision
    files = subprocess.check_output(['git', '-C', repo, 'ls-tree', '-r', '--name-only', revision, tree],
                                    text=True).splitlines()
    hashes = {}
    for name in (n for n in files if n.endswith('.py')):
        contents = subprocess.check_output(['git', '-C', repo, 'show', revision + ':' + name])
        path = work / package / name.removeprefix('LS-EEND/')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        hashes[name] = hashlib.sha256(contents).hexdigest()
    model_file, = (work/package/'nnet/model').glob('onl_conformer*mask.py')
    module = importlib.import_module(package + '.nnet.model.' + model_file.stem)
    data = config['data']
    net = module.OnlineConformerRetentionDADiarization(n_speakers=data['num_speakers'],
        in_size=(2*data['context_recp']+1)*data['feat']['n_mels'], **config['model']['params']).eval()
    original = 'dec.attractor_decoder.layers.0.linear1.weight' in net.state_dict()
    weights = {(k if original else k.replace('dec.attractor_decoder.layers.', 'dec.layers.')):v
               for k,v in state.items()}
    net.load_state_dict(weights, strict=True)
    with torch.inference_mode():
        results = net.test([torch.from_numpy(features)], [len(features)], data['max_speakers']+2)
    arrays = {k:v[0].detach().numpy() for k,v in zip(('logits','embeddings','attractors'),results,strict=True)}
    assert all(np.isfinite(a).all() for a in arrays.values())
    return arrays, dict(commit=revision, source_sha256=hashes, original_decoder_parameter_names=original,
                        state_keys=len(weights), outputs={k:digest(v) for k,v in arrays.items()})


def main(whole):
    proof = read(published)
    features = np.load(folder/'features.npy', allow_pickle=False)
    assert digest(features) == proof['features_sha256']
    checkpoint = root/'models/lseend/ami.ckpt'
    assert sha(checkpoint) == proof['checkpoint_sha256']
    raw = torch.load(checkpoint, map_location='cpu')
    state = {k.removeprefix('model.'):v for k,v in raw.items()}
    assert len(raw)==len(state)
    sample = features if whole else features[:128]
    revisions = ['abb1e530f43ab34749455dfc98c0a4694f508095', proof['source_commit']]
    torch.set_num_threads(1)
    config = yaml.safe_load(config_path.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        sys.path.insert(0,tmp)
        runs = [evaluate(rev,Path(tmp),config,state,sample) for rev in revisions]
    before, after = (run[0] for run in runs)
    differences = {}
    for key, first in before.items():
        second = after[key]
        assert first.shape == second.shape
        differences[key] = dict(shape=list(first.shape), different_values=int(np.count_nonzero(first != second)),
                                max_abs=float(np.max(np.abs(first-second))))
    report = dict(scope='Decoder revision control on fixed features from one AMI development recording.',
                  recording=proof['uid'], raw_sha256=proof['raw_sha256'], max_frames=len(features),
                  tested_frames=len(sample), feature_sha256=digest(sample), config_sha256=sha(config_path),
                  checkpoint_sha256=sha(checkpoint), torch=torch.__version__, python=sys.executable,
                  revisions=[run[1] for run in runs], differences=differences,
                  changed_speaker_decisions=int(np.count_nonzero((before['logits'][:,1:-1]>0)!=(after['logits'][:,1:-1]>0))))
    destination = base/'evidence/inputs'/('lseend-decoder-revisions-'+('dev-meeting' if whole else 'pilot')+'.json')
    destination.write_text(json.dumps(report,indent=2)+'\n')
    print(report['tested_frames'],differences,report['changed_speaker_decisions'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--whole-meeting',action='store_true')
    main(parser.parse_args().whole_meeting)
