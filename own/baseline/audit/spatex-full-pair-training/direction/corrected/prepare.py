from local import *
import tempfile
import shutil
import subprocess

def main():
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))<=2
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        root=Path(tmp)
        dest=root/'src/training'
        dest.mkdir(parents=True)
        for f in [MODEL,DATA]:
            shutil.copyfile(TREE/'src/training'/f,dest/f)
        for name in ['preserve-rendered-azimuth.patch','enrolled-activity.patch']:
            subprocess.run(['patch','--quiet','--batch','--no-backup-if-mismatch','-p1','-i',str(BASE.parent/name)],cwd=root,check=True)
        if not LOCAL.exists():
            dest.rename(LOCAL)
        else:
            assert all(sha(dest/f)==sha(LOCAL/f) for f in [MODEL,DATA])
    ds,net=modules()
    val=dataset(ds,'validation')
    gate=dataset(ds,'gate')
    assert not set(val.speaker_ids)&set(gate.speaker_ids)
    old=read(PARENT/'preflight.json')
    manifest={}
    old_mixes={r['mix'] for g in old['sets'].values() for r in g['rows']}
    for split,ids,sampler in [('gate',range(16),gate),('heldout',range(16,32),val)]:
        rows=[]
        for i in ids:
            s=render(sampler,i)
            row=record(s)
            assert len(set(row['cue_hashes']))==3
            assert row['power'][0]!=row['power'][1] and min(row['power'])>1e-10
            if split=='gate':
                ref=old['sets']['gate']['rows'][i]
                original=get_pt(PARENT/'inputs'/f'gate-{i:02}.pt',ref['sha256'])
                assert row==record(original)
            else:
                assert row['mix'] not in old_mixes
            rows.append(dict(i=i,**row))
        offset=next(k for k in range(1,16) if all(set(row['cue_hashes']).isdisjoint(rows[(j+k)%16]['cue_hashes'][:2]) for j,row in enumerate(rows)))
        assert len({r['mix'] for r in rows})==16
        manifest[split]=dict(rows=rows,offset=offset)
    assert not torch.cuda.is_initialized()
    src={key:sha(LOCAL/key) for key in (MODEL,DATA)}
    meta=dict(groups=manifest,patched_sha=src,original_paired_receipt=sha(ORIG/'train-paired/done.json'),
              prereg=sha(BASE/'PREREG.md'),gate_byte_matches=16,train_val_speaker_overlap=0)
    dump(BASE/'preflight.json',meta)
    print('16 unchanged gate scenes, 16 new dev scenes, private renderer and private model verified.')
if __name__=='__main__':
    main()
