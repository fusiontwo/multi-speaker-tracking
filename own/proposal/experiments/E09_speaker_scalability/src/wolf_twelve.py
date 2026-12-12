"""Explore the documented 12-player WOLF group with independent headset proxy labels."""
import time
from scipy.signal import butter, sosfilt
from scipy.ndimage import binary_closing, binary_opening
import soundfile as sf
from study import *

dst=out(9)/'wolf_twelve';dst.mkdir(exist_ok=True)
corpus=ROOT.parents[1]/'wolf-dataset'
hp=butter(2,80,'highpass',fs=48000,output='sos')
hz=48000;frames=60000 # first ten minutes at 10 ms/frame
def energy(path):
    parts=[];state=np.zeros((len(hp),2))
    with sf.SoundFile(path) as f:
        assert f.samplerate==hz and f.channels==1 and len(f)>=frames*480
        for _ in range(frames//1000):
            start=time.monotonic()
            y,state=sosfilt(hp,f.read(480000,dtype='float32'),zi=state)
            parts.append(10*np.log10((y.reshape(-1,480)**2).mean(axis=1)+1e-12))
            # Read-only and throttled to <=16 MiB/s on the shared host (16-bit source).
            time.sleep(max(0,960000/2**20/16-(time.monotonic()-start)))
    return np.concatenate(parts)
games=['wolf_10','wolf_12','wolf_13','wolf_14']
all_flow=[]
for game in games:
    folder=dst/game;folder.mkdir(exist_ok=True)
    flow_file=folder/'flow.json'
    if flow_file.exists():
        all_flow.append(json.loads(flow_file.read_text()));continue
    paths=sorted((corpus/game/'audio').glob(f'{game}_[A-L].wav'))
    assert len(paths)==12
    mod=corpus/game/'audio'/(game+'_radiomic.wav')
    paths.append(mod)
    e=np.stack([energy(p) for p in paths])
    # Audio calibration uses only the first two minutes. Recruitment begins after
    # that interval so it never consumes an evaluation target or a later frame.
    level=np.percentile(e[:,:12000],97,axis=1,keepdims=True)
    floor=np.percentile(e[:,:12000],10,axis=1,keepdims=True)
    rel=e-level;segs=[]
    for j,path in enumerate(paths[:-1]):
        other=np.max(np.delete(rel,j,axis=0),axis=0)
        selected=(e[j]>floor[j,0]+20)&(rel[j]-other>3)
        active=binary_opening(binary_closing(selected,np.ones(31)),np.ones(21))
        edges=np.diff(np.r_[0,active.astype(int),0])
        for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
            if a>=12000:segs.append(dict(alias=path.stem.split('_')[-1],start=a/100,end=b/100,id=keyhash(SEED,game,int(a),int(b))[:18]))
    segs.sort(key=lambda r:(r['start'],r['end']))
    prior=-1;clean=[]
    for i,r in enumerate(segs):
        if prior<=r['start'] and (i==len(segs)-1 or segs[i+1]['start']>=r['end']):clean.append(r)
        prior=max(prior,r['end'])
    names=[p.stem.split('_')[-1] for p in paths[:-1]];aliases={p:chr(65+j) for j,p in enumerate(sorted(names,key=lambda k:keyhash(SEED,game,k)))}
    refs=[r for s in names for r in [r for r in clean if r['alias']==s][:3]]
    by={s:sum(r['alias']==s for r in refs) for s in names}
    cutoff=max((r['end'] for r in refs),default=600) if min(by.values())==3 else 600
    pool=[r for r in clean if r['start']>=cutoff]
    targets=sorted(pool,key=lambda r:keyhash('wolf12 label-blind sample',game,r['id']))[:32]
    refrows=[dict(id=r['id'],start=r['start'],end=r['end'],speaker=aliases[r['alias']]) for r in refs]
    gold=[dict(id=r['id'],start=r['start'],end=r['end'],speaker=aliases[r['alias']]) for r in targets]
    for name,data,fields in [('enrollment',refrows,['id','start','end','speaker']),('evaluation_private',gold,['id','start','end','speaker']),('evaluation_blind',gold,['id','start','end'])]:
        csv(pd.DataFrame(data,columns=fields),folder/(name+'.csv'))
    flow=dict(game=game,documented_group=4,published_players=12,headset_vad_segments=len(segs),nonoverlap=len(clean),all_members_enrolled=min(by.values())==3,
              enrolled_members=sum(v==3 for v in by.values()),last_registration_s=cutoff,eligible=len(pool),selected=len(targets),registration_counts=by,
              label='independent headset energy proxy; human lexical or utterance identity labels unavailable for these games')
    dump(flow,flow_file);all_flow.append(flow);print(game,len(targets),flush=True)
csv(pd.DataFrame(all_flow),dst/'coverage.csv')
