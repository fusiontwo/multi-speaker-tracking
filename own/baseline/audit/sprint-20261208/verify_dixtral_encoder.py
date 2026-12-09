"""Recompute the acoustic representation contrasts and decoder exchange from original captures without torch."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def load_tensor(metadata, index):
    loc = metadata['archives'][index]
    path = ROOT/loc['path']
    assert sha(path) == loc['file_sha256']
    value = np.load(path,allow_pickle=False)
    assert value.dtype == np.uint8 and hashlib.sha256(value.tobytes()).hexdigest() == metadata['hashes'][index]
    if metadata['dtype'] == 'torch.bfloat16':
        x = (value.view('<u2').astype('<u4')<<16).view('<f4')
    else:
        kind = {'torch.float16':'<f2', 'torch.float32':'<f4'}[metadata['dtype']]
        x = value.view(kind)
    return x.reshape(metadata['shape']).astype('f8')


def main():
    receipt = read(HERE/'dixtral-encoder-exchange.json')
    previous = HERE.parent/'resolution-20261207/dixtral-chunks.json'
    assert sha(previous) == receipt['previous_control']
    feat_runs = read(previous)['controls']
    original = Path(read(HERE.parent/'completion-20261203/dixtral/result.json')['path'])
    assert sha(original/'observed-inputs.json') == receipt['capture']
    native = [json.loads(line)['continuation'][:100] for line in (original/'generated.jsonl').read_bytes().splitlines()]
    loop = native[3][47:58]
    assert len(loop)==11 and native[3][47:80] == loop*3
    summary = {}
    for name, meta in receipt['comparison'].items():
        x,y = [load_tensor(meta,i) for i in (0,1)]
        square = lambda a: np.einsum('ij,ij->i',a,a)
        denom = np.maximum(np.sqrt(square(x)),1e-8)*np.maximum(np.sqrt(square(y)),1e-8)
        cosine = np.mean(np.einsum('ij,ij->i',x,y)/denom)
        measured = [np.sqrt(square(x).mean()/x.shape[1]),np.sqrt(square(y).mean()/y.shape[1]),
                    np.sqrt(square(x-y).mean()/x.shape[1]),cosine]
        np.testing.assert_allclose(measured,[*meta['rms'],meta['rms_difference'],meta['mean_frame_cosine']],
                                   rtol=1e-11,atol=1e-12)
        summary[name] = dict(shape=meta['shape'],mean_frame_cosine=float(cosine),rms_difference=float(measured[2]))
    for idx, ref in enumerate((native[0],native[3])):
        for mode, key in [('native','native'),('projected_exchange','only_04')]:
            run = receipt['cases'][f'{idx}_{mode}']
            tokens = run['tokens']
            assert len(tokens)==100 and run['companion_matches'] and run['actual_decoder_input_matches']
            digest = hashlib.sha256(np.asarray(tokens,dtype='<i8').tobytes()).hexdigest()
            feat = feat_runs[f'{idx}_{key}']
            assert digest==run['hash'] and run['previous_feature_run_sha256']==feat['sha256']
            same = digest == feat['sha256']
            assert same==run['equal']
            first = next((i for i,(a,b) in enumerate(zip(tokens,ref,strict=True)) if a!=b),None)
            cycle = next((i for i in range(68) if tokens[i:i+33]==loop*3),None)
            if mode=='native':
                assert tokens==ref
            if same:
                assert first==feat['first_change'] and ([cycle] if cycle is not None else [])==feat['three_plaza_cycles_at']
            summary[f'{idx}_{mode}'] = dict(first_difference=first,three_cycles_start=cycle,equal_to_input_exchange=same)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
