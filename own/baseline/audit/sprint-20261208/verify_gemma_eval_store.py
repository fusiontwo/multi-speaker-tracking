"""Validate every cached real PCM/RIR slice and the mono used in completed GPU predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'recipes/phasecoder_llm_20261202'))
sys.path.insert(0,str(HERE))
from gemma_eval_store import load_store
import pllm_model as model


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def archive_arrays(path):
    with zipfile.ZipFile(path) as archive:
        result = {}
        for member in archive.namelist():
            with archive.open(member) as stream:
                result[Path(member).stem] = np.lib.format.read_array(stream,allow_pickle=False)
    return result


def check(split,stage):
    synthetic = split=='test'
    path = model.C.OUT/'data'/('mrir-test.npz' if synthetic else 'rsl-mono.npz')
    src = archive_arrays(path)
    store = load_store(model,split,record=False)
    held = store.mrir if synthetic else store.rsl_mono
    keys = src['keys'].tolist()
    assert set(held) == set(keys) and len(held)==len(keys)
    offset = 0
    for i,key in enumerate(keys):
        end = offset+int(src['lens'][i])
        expected = src['data'][offset:end]
        if synthetic:
            expected = expected.astype('f8')*float(src['scale'][i])
        assert expected.dtype==held[key].dtype and expected.shape==held[key].shape
        np.testing.assert_array_equal(expected.view('u1'),held[key].view('u1'))
        offset = end
    assert offset==len(src['data'])
    # Check the original per-access NumPy code on spaced indices without
    # retaining hundreds of complete independent copies for the RSL control.
    indices = np.linspace(0,len(keys)-1,5,dtype=int)
    with np.load(path,allow_pickle=False) as z:
        offsets = np.cumsum(np.concatenate([[0], z['lens']]))
        for i in indices:
            original = z['data'][offsets[i]:offsets[i+1]]
            if synthetic:
                original = original.astype(np.float64)*float(z['scale'][i])
            np.testing.assert_array_equal(original.view('u1'),held[keys[i]].view('u1'))
    available = sorted((stage/'chunks').glob(f'{split}-sft-*.json'),key=lambda p:int(p.stem.rsplit('-',1)[1]))
    # Input verification is independent of the predictions. Keep the sampled
    # original CPU read small while hashing early, late and intermediate inputs.
    checks = {}
    for i in sorted(set(np.linspace(0,len(available)-1,min(25,len(available)),dtype=int))):
        p=available[i]
        row=json.loads(p.read_bytes())['payload']['rows'][0]
        mono=store.eval_mono(row['id'])
        observed=hashlib.sha256(mono.tobytes()).hexdigest()
        assert observed==row['mono_sha']
        checks[p.name]=observed
    raw = src['data'].nbytes
    allocation = sum(a.nbytes for a in held.values()) if synthetic else len({id(a.base) for a in held.values()})*raw
    assert synthetic or allocation==raw
    return dict(archive_sha256=sha(path),keys=len(keys),scenes=len(store.scenes),
                raw_bytes=raw,implicit_old_data_reads=len(keys),implicit_new_data_reads=1,
                old_bytes_read_for_data=raw*len(keys),new_bytes_read_for_data=raw,
                old_retained_pcm_bytes=None if synthetic else raw*len(keys),
                retained_bytes=allocation,native_numpy_slice_indices=indices.tolist(),native_gpu_mono_sha256=checks)


def first_replies(stage):
    events = (HERE.parent/'completion-20261203/resources/bounded-events.jsonl').read_bytes().splitlines()
    admissions = [json.loads(line) for line in events if b'gemma6' in line]
    loader = HERE/'gemma-evaluation-loader.jsonl'
    accelerated = {entry['pid'] for entry in map(json.loads,loader.read_bytes().splitlines())} if loader.exists() else set()
    chunks = sorted((path.stat().st_mtime, path) for path in (stage/'chunks').glob('*.json'))
    result = []
    for index, event in enumerate(admissions):
        if event.get('event')!='start' or 'GEMMA_SCORE_LOCAL_11000=1' not in event.get('cmd',[]):
            continue
        end = admissions[index+1]['at'] if index+1<len(admissions) else float('inf')
        first = next(((when,path) for when,path in chunks if event['at']<=when<=end),None)
        if first is None:
            continue
        when,path = first
        row = json.loads(path.read_bytes())['payload']['rows'][0]
        result.append(dict(pid=event['pid'],launch=event['at'],chunk=path.name,sha256=sha(path),
            first_task=row['task'],chunk_mtime=when,first_reply_seconds=when-event['at'],
            cached_reader=event['pid'] in accelerated))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'gemma-evaluation-loader-check.json')
    args=parser.parse_args()
    stage=model.C.OUT/'gemma-runs/t1-first-11000-local-eval'
    run=json.loads((stage/'run.json').read_bytes())
    assert sha(Path(model.__file__))==run['scripts']['pllm_model.py']
    report = {split:check(split,stage) for split in ('test','rsl')}
    for split,filename in [('test','mrir-test.npz'),('rsl','rsl-mono.npz')]:
        assert report[split]['archive_sha256']==run['assets'][f'data/{filename}']
    report['first_saved_replies']=first_replies(stage)
    report['run_sha256']=sha(stage/'run.json')
    report['loader_sha256']=sha(HERE/'gemma_eval_store.py')
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    for split in ('test','rsl'):
        result=report[split]
        print(split,result['keys'],result['old_bytes_read_for_data'],result['new_bytes_read_for_data'],
              result['retained_bytes'],len(result['native_gpu_mono_sha256']))
