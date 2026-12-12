"""Score retained FP32 CLI outputs once before starting resumable inference workers."""
import csv
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import (ART, CKPT_SHA, CONFIG, DATA, EXTRA, FS, MICS, OLD, SETS, TREE,
                   digest, file_hash, get_subset_path, pair_lags)


def committed(path):
    rows = {}
    if path.is_file():
        with path.open('rb+') as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b'\n'):
                    f.truncate(pos)
                    break
                row = json.loads(line)
                assert row['id'] not in rows
                rows[row['id']] = row
    return rows


def main():
    import numpy as np
    import soundfile as sf
    import torch
    sys.path.insert(0, str(TREE))
    from src.helpers.utils import compute_itd_gccphat
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and torch.__version__ == '2.4.1+cpu'
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    expected = {str(Path(p)):h for h,p in (line.split(maxsplit=1) for line in (DATA/'files.sha256').read_text().splitlines())}
    records = []
    (HERE/'rows').mkdir(exist_ok=True)
    for subset in SETS:
        n = MICS[subset]
        data = get_subset_path(subset)
        assert (OLD/'Testset/seg_2s'/subset).resolve() == data.resolve()
        waves = OLD/'independent-cpu'/subset
        uids = ['%06d' % i for i in range(0,500,20)]
        assert sorted(w.stem for w in waves.glob('*.wav')) == uids
        old = ART/'outputs/spatex-ditd-20261202'/('cpu-fp32-pactinfer-%s.jsonl' % subset)
        prior = {r['sample_id']:r for r in map(json.loads,old.read_text().splitlines())}
        assert set(prior)==set(uids)
        path = HERE/'rows'/(subset+'-0.jsonl')
        done = committed(path)
        spec = dict(script=file_hash(HERE/'score.py'), checkpoint=CKPT_SHA, cfg=file_hash(CONFIG if n==4 else EXTRA),
                    torch=str(torch.__version__), threads=2, subset=subset, parity=0)
        identity = digest(json.dumps(spec,sort_keys=True).encode())
        pair = np.triu_indices(n,1)
        with path.open('ab',buffering=0) as f:
            for uid in uids:
                start = time.monotonic()
                wav = waves/(uid+'.wav')
                inputs = [data/'mixture'/(uid+'.wav'),data/'target'/(uid+'.wav'),data/'meta'/(uid+'.json')]
                hashes = [file_hash(p) for p in inputs]
                assert hashes == [expected[str(p.relative_to(DATA/'extracted'))] for p in inputs]
                meta = json.loads(inputs[2].read_bytes())
                assert meta['n_valid_mics']==n and json.loads((waves/(uid+'.geometry.json')).read_bytes()) == {'mic_xyz':meta['mic_xyz']}
                assert sf.info(str(wav)).subtype == 'FLOAT'
                assert prior[uid]['n_valid_mics']==n and Path(prior[uid]['source']).resolve()==waves.resolve()
                output,sr = sf.read(str(wav),dtype='float32',always_2d=True)
                assert sr==FS and output.shape==(16000,n) and np.isfinite(output).all()
                target,sr = sf.read(str(inputs[1]),dtype='float32',always_2d=True)
                assert sr==FS and target.shape==output.shape
                pred = pair_lags(output.T,pair,compute_itd_gccphat,torch)
                ref = pair_lags(target.T,pair,compute_itd_gccphat,torch)
                for got, prev in [(pred,prior[uid]['pred']), (ref,prior[uid]['tgt'])]:
                    assert got['lag']==prev['np64'] and got['native_lag']==prev['cpu32']
                payload_hash = digest(output.tobytes())
                if uid in done:
                    row = done[uid]
                    assert row['identity']==identity and row['inputs']==hashes and row['output_sha256']==payload_hash
                    assert row['pred']==pred and row['ref']==ref
                else:
                    row = dict(id=uid,identity=identity,subset=subset,mics=n,inputs=hashes,output_sha256=payload_hash,
                               pred=pred,ref=ref,seconds=round(time.monotonic()-start,3),
                               prediction_origin='retained_cli_wav',reuse_sha256=file_hash(Path(__file__)))
                    f.write((json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode())
                records.append(dict(subset=subset, scene=uid, artifact_path=str(wav.relative_to(ART)),
                                    wav_sha256=file_hash(wav), float32_interleaved_sha256=payload_hash,
                                    origin=row.get('prediction_origin','fresh_cpu_verified_against_retained_cli_wav')))
    tmp=HERE/'retained.csv.tmp'
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(HERE/'retained.csv')
    print('Verified 75 retained CLI waveforms; %d forward passes reused.' %
          sum(r['origin']=='retained_cli_wav' for r in records),flush=True)


if __name__=='__main__':
    main()
