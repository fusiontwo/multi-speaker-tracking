"""Match A1 windows to a second physical capture of the identical playback stream."""
import subprocess
import multiprocessing as mp
import numpy as np
import experiment as e

ROOT = e.OUT/'repeat'
ROOT.mkdir(exist_ok=True)
EP = e.EP.parent/'B1'


def prepare():
    qa=e.QC
    qb=e.m.read_json(EP/'qc.json')
    assert qb['verdict']=='pass'
    metas=[e.m.read_json(p/'episode.json') for p in (e.EP,EP)]
    for key in ('program_sha256','gains','ring'):
        assert metas[0][key]==metas[1][key]
    assert metas[0]['play']['stream_sha256']==metas[1]['play']['stream_sha256']
    raw=ROOT/'pcm.s32le'
    if not raw.exists():
        tmp=raw.with_suffix('.tmp')
        with tmp.open('wb') as f:
            for path in sorted(EP.glob('uma16-*.wv')):
                subprocess.run(['ffmpeg','-v','error','-i',str(path),'-c:a','pcm_s32le','-f','s32le','-'],stdout=f,check=True)
        assert tmp.stat().st_size==qb['capture_frames']*64
        tmp.replace(raw)
    w=np.memmap(raw,dtype='<i4',mode='r').reshape(-1,16).T
    ends=e.D.end_frame.to_numpy()
    target=e.P[e.TRUTH]
    aligned=[]
    slots=sorted(qb['slots'],key=lambda s:s['slot'])
    for a,b in zip(e.SLOTS,slots):
        aligned.append(b['start']['frame']+(ends-a['start']['frame'])*(b['end']['frame']-b['start']['frame'])/(a['end']['frame']-a['start']['frame']))
    two=np.array(aligned).T[np.arange(len(ends))[:,None],target]
    ticks=np.rint(two.mean(axis=1)).astype(int)
    prog=e.m.read_json(e.m.DEFAULT_NIGHT.parent/'programs/Bmr031/program.json')
    ref,ok=e.m.reference(ticks,prog,qb)
    keep=ok&(ref.sum(axis=1)==2)&ref[np.arange(len(ends))[:,None],target].all(axis=1)
    e.pd.DataFrame(dict(a1_frame=ends,b1_frame=ticks,aligned_pair_ok=keep,
                        clock_disagreement_ms=np.ptp(two,axis=1)*1000/e.m.FS)).to_csv(ROOT/'alignment.csv',index=False)
    if (ROOT/'features.npy').exists():return
    cal=np.stack([e.covariance(e.m.spectrum(w,s['start']['frame']-160,60)) for s in slots])
    f=np.empty((256,cal.shape[1],len(ticks)))
    for idx,t in enumerate(ticks):
        f[:,:,idx]=e.pack(e.covariance(e.m.spectrum(w,t-e.m.BACK,e.m.CONTEXT))).T
    np.save(ROOT/'cal.npy',cal)
    np.save(ROOT/'temp.npy',f)
    (ROOT/'temp.npy').replace(ROOT/'features.npy')


def block(task):
    idx,cs=task
    path=ROOT/f'joint-{idx:04}.npz'
    if path.exists():return
    preds=[e.compute(tuple(c))[1] for c in cs]
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,joint=preds,channels=cs)
    tmp.replace(path)


if __name__=='__main__':
    prepare()
    e.F=np.load(ROOT/'features.npy',mmap_mode='r')
    e.CAL=np.load(ROOT/'cal.npy')
    cs=np.load(e.OUT/'catalog-4.npz')['channels']
    with mp.get_context('fork').Pool(2) as pool:
        pool.map(block,[(i,cs[i:i+16]) for i in range(0,len(cs),16)])
    print('B1 complete',len(cs))
