"""Hold the AMI features and released weights fixed while comparing CPU/CUDA inference backends."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
source = root / 'src/lseend/LS-EEND'
folder = root / 'outputs/lseend-ami-backend-probe'
config_path = root / 'outputs/lseend-native-dev/evaluation.yaml'
published = base / 'evidence/inputs/lseend-official-test-step.json'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_features():
    import yaml
    from lseend_ami import prepare, validation_set

    proof = read(published)
    corpus = root / 'data/ami-dev'
    rows = [r for r in read(corpus / 'manifest.json') if r['channel'] == 'ihm']
    row = min(rows, key=lambda r: r['frames'])
    assert row['session'] == proof['uid'] and row['sha256'] == proof['raw_sha256']
    cfg = yaml.safe_load(config_path.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        prepare(work, [row], corpus, 'dev')
        assert sha(work / (row['session'] + '.wav')) == proof['pcm_8k_wav_sha256']
        dataset = validation_set(work, cfg['data'])
        assert len(dataset) == 1
        x, _, uid = dataset[0, cfg['training']['seed']]
        features = x.numpy()
        assert uid == proof['uid'] and hashlib.sha256(features.tobytes()).hexdigest() == proof['features_sha256']
    np.save(folder / 'features.npy', features)
    print(uid, features.shape, proof['features_sha256'], flush=True)


def compare_backend(device, cuda_fraction):
    import torch
    import yaml
    sys.path.insert(0, str(source))
    from nnet.model.onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask import OnlineConformerRetentionDADiarization

    proof = read(published)
    assert subprocess.check_output(['git', '-C', source, 'rev-parse', 'HEAD'], text=True).strip() == proof['source_commit']
    checkpoint = root / 'models/lseend/ami.ckpt'
    assert sha(checkpoint) == proof['checkpoint_sha256']
    x = np.load(folder / 'features.npy', allow_pickle=False)
    assert hashlib.sha256(x.tobytes()).hexdigest() == proof['features_sha256']
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(cuda_fraction)
    cfg = yaml.safe_load(config_path.read_bytes())
    d = cfg['data']
    net = OnlineConformerRetentionDADiarization(n_speakers=d['num_speakers'],
        in_size=(2*d['context_recp']+1)*d['feat']['n_mels'], **cfg['model']['params']).eval()
    with torch.serialization.safe_globals([defaultdict, float]):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net.load_state_dict({k.removeprefix('model.').replace('dec.attractor_decoder.layers.', 'dec.layers.'): v
                         for k, v in state.items()}, strict=True)
    net = net.to(device)
    with torch.inference_mode():
        y, _, _ = net.test([torch.from_numpy(x).to(device)], [len(x)], d['max_speakers'] + 2)
    logits = y[0][:, 1:-1].cpu().numpy()
    original = root / 'outputs/ls-ami-dev' / (proof['uid'] + '.npy')
    assert sha(original) == proof['wrapper_npy_sha256']
    before = np.load(original, allow_pickle=False)
    assert logits.shape == before.shape and np.isfinite(logits).all()
    path = folder / (device + '.npy')
    np.save(path, logits)
    result = dict(recording=proof['uid'], raw_sha256=proof['raw_sha256'], features_sha256=proof['features_sha256'],
                  checkpoint_sha256=proof['checkpoint_sha256'], source_commit=proof['source_commit'],
                  device=device, torch=torch.__version__, python=sys.executable, cuda=torch.version.cuda,
                  matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                  original_logits_sha256=sha(original), logits_sha256=sha(path), shape=list(logits.shape),
                  changed_decisions=int(np.count_nonzero((logits > 0) != (before > 0))),
                  max_absolute_logit_difference=float(np.max(np.abs(before - logits))))
    if device == 'cuda':
        result.update(device_name=torch.cuda.get_device_name(), peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                      cuda_fraction=cuda_fraction)
    (folder / (device + '.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(result, flush=True)


def summarize():
    proof = read(published)
    legacy = root / 'outputs/ls-ami-dev' / (proof['uid'] + '.npy')
    assert sha(legacy) == proof['wrapper_npy_sha256']
    baseline = np.load(legacy, allow_pickle=False)
    results = {}
    for backend in ('cpu', 'cuda'):
        entry = read(folder / (backend + '.json'))
        path = folder / (backend + '.npy')
        assert entry['logits_sha256'] == sha(path) and entry['features_sha256'] == proof['features_sha256']
        assert entry['original_logits_sha256'] == sha(legacy) and entry['checkpoint_sha256'] == proof['checkpoint_sha256']
        logits = np.load(path, allow_pickle=False)
        assert np.count_nonzero((baseline > 0) != (logits > 0)) == entry['changed_decisions']
        entry['false_to_true'] = int(np.count_nonzero((baseline <= 0) & (logits > 0)))
        entry['true_to_false'] = int(np.count_nonzero((baseline > 0) & (logits <= 0)))
        results[backend] = entry
    result = dict(recording=proof['uid'], source_sha256=proof['raw_sha256'], reference_torch=proof['torch_version'],
                  decisions=int(baseline.size), native_legacy_vs_wrapper_changed=proof['differing_binary_predictions'],
                  features_sha256=proof['features_sha256'], prepare_script_sha256=sha(Path(__file__)),
                  runtimes=results, scope='Backend control on the shortest complete development recording. '
                  'Original publication hardware and 8 kHz input are unconfirmed.')
    (base / 'evidence/inputs/lseend-ami-backend-control.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result['recording'], result['decisions'], {k:v['changed_decisions'] for k,v in results.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'cpu', 'cuda', 'summarize'))
    parser.add_argument('--cuda-fraction', type=float, default=.10)
    args = parser.parse_args()
    assert 0 < args.cuda_fraction <= 1
    folder.mkdir(exist_ok=True)
    if args.action == 'prepare':
        prepare_features()
    elif args.action == 'summarize':
        summarize()
    else:
        compare_backend(args.action, args.cuda_fraction)
