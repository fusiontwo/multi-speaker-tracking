"""Frozen official encoder, paired passes on each preregistered synthetic waveform."""
import io
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import C, DATA, HERE, OUT, ROOT, rosters, rot, run, write
import pllm_render as R
from pllm_rotate_embed import rot_xy


def main():
    started=time.monotonic()
    group=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
    assert os.sched_getaffinity(0)=={8,9} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert int((group/'memory.max').read_text())==6*2**30
    selected=json.loads((HERE/'selection.json').read_text())
    assert selected['protocol_sha256']==run.sha(HERE.parent/'ROTATION_PROTOCOL.md')
    scenes=rosters('test')
    historical=json.loads((DATA/'index-test.json').read_text())
    E=np.load(DATA/'emb-test.npy',mmap_mode='r')
    evidence=HERE/'encoder.json'
    if evidence.exists():
        saved=json.loads(evidence.read_text())
        assert saved['selection_sha256']==run.sha(HERE/'selection.json')
        for arm in ('reference','plus90'):
            array=np.load(OUT/f'test-{arm}.npy',mmap_mode='r')
            for row in saved['rows']:
                off=saved['test_index'][row['id']]['offset']
                assert rot.digest(array[off:off+row['K']+1].tobytes())==row[arm+'_sha256']
        print('Existing paired CPU tensors verified.',flush=True)
        return
    enc=R.Encoder()
    original_report=json.loads((DATA/'render-test.json').read_text())
    assert enc.backend=='cpu' and enc.digest==enc.digest_ref==original_report['state_digest']
    blocks={'reference':[],'plus90':[]}
    rows,index,offset=[],{},0
    for entry in selected['selected']['test']:
        sid=entry['id']
        sc=scenes[sid]
        metadata, x=R.render(json.dumps(sc))
        W=np.concatenate([R.windows(x), np.zeros((1,C.WIN,8),np.float32)])
        k=len(W)-1
        assert historical[sid]['K']==k
        window_hash=rot.digest(W.tobytes())
        rel=np.array(sc['mics_rel'])
        turned=rot_xy(rel,90)
        np.testing.assert_allclose(turned,np.column_stack((-rel[:,1],rel[:,0],rel[:,2])),atol=1e-14)
        row=dict(entry,K=k,channels_sha256=rot.digest(x.tobytes()),windows_sha256=window_hash,
                 mics_sha256=rot.digest(rel.tobytes()),rotated_mics_sha256=rot.digest(turned.tobytes()),
                 original_gain_max_diff=max([abs(a-b) for a,b in zip(metadata['gains'],historical[sid]['gains'])] or [0]),
                 original_peak_abs_diff=abs(metadata['peak']-historical[sid]['peak']))
        for arm, geom in [('reference',rel),('plus90',turned)]:
            mic=enc.mic_emb(geom)
            e=np.concatenate([enc.run(W[i:i+R.BATCH],mic)[0] for i in range(0,len(W),R.BATCH)]).astype(np.float16)
            assert e.shape==(k+1,256) and np.isfinite(e).all() and rot.digest(W.tobytes())==window_hash
            row[arm+'_sha256']=rot.digest(e.tobytes())
            blocks[arm].append(e)
        off=historical[sid]['offset']
        row['mean_abs_cpu_reference_vs_historical_gpu']=float(np.abs(blocks['reference'][-1].astype('f4')-E[off:off+k+1]).mean())
        index[sid]=dict(offset=offset,K=k)
        offset+=k+1
        rows.append(row)
        print(sid,k,flush=True)
    for arm,parts in blocks.items():
        buf=io.BytesIO()
        np.save(buf,np.concatenate(parts))
        run.install(OUT/f'test-{arm}.npy',buf.getvalue())
    write(HERE/'encoder.json',dict(backend=enc.backend,state_digest=enc.digest,seconds=time.monotonic()-started,
                                 cpus=sorted(os.sched_getaffinity(0)),cgroup_peak=int((group/'memory.peak').read_text()),
                                 selection_sha256=run.sha(HERE/'selection.json'),test_index=index,rows=rows))


if __name__=='__main__':
    main()
