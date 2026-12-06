"""Factorial same-speaker experiment with actual ECAPA and SRP on measured room responses."""
from shared import *
import csv,importlib.util,tempfile
import numpy as np,soundfile as sf,torch
from scipy.signal import fftconvolve,resample_poly
from speechbrain.inference.speaker import EncoderClassifier
from common.data_adapters.audio_features import Array,circular,distance,unit
torch.set_num_threads(1);torch.manual_seed(SEED)
base=ROOT.parent/'baseline';dst=RES/'rir_joint';dst.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('mird',base/'recipes/spatex_mird_20261201.py');arch=importlib.util.module_from_spec(spec);spec.loader.exec_module(arch)
mapping=readj(base/'.artifacts/outputs/spatex-mird-20261201/convention.json')['mapping'];array=Array(np.column_stack([mapping['mic_x_m'],np.zeros(8)]),np.arange(181))
files=arch.mat_files();sources={}
with (src(5)/'mird/dry_sources.csv').open() as f:
    for r in csv.DictReader(f):
        with sf.SoundFile(r['path']) as wav:
            wav.seek(int(r['start_sample']));wave=wav.read(int(r['samples']),dtype='float32')
        sources.setdefault(r['source_speaker'],[]).append((r['recording'],r['phase'],wave))
def embedding(x):
    with torch.inference_mode():e=net.encode_batch(torch.from_numpy(np.ascontiguousarray(x)),normalize=False).squeeze(1).numpy()
    return e/np.linalg.norm(e,axis=1,keepdims=True)
with tempfile.TemporaryDirectory() as c:
    ckpt=ROOT/'acoustic-only/checkpoint';net=EncoderClassifier.from_hparams(source=str(ckpt),savedir=c,overrides={'pretrained_path':str(ckpt)},run_opts={'device':'cpu'})
    for rt in arch.RTS:
        for metres in [1,2]:
            output=dst/f'{rt}_{metres}m.csv'
            if output.exists():continue
            scenes={};en={};people=list(sources)
            for a in [0,15,30,60]:
                h,_=arch.load_rir(files[rt,metres,a]);first=max(0,int(np.min(np.argmax(abs(h),axis=1)))-96);ir=resample_poly(h[:,first:first+48000].T,1,3,axis=0).astype('float32')
                for p,clips in sources.items():
                    assert [phase for _,phase,_ in clips]==['enroll']*3+['test']
                    waves=[fftconvolve(w[:,None],ir,axes=0)[:len(w)].astype(np.float32) for _,_,w in clips]
                    en[p,a]=(unit(embedding(np.stack([w[:,0] for w in waves[:3]])).mean(0)),circular([array(w) for w in waves[:3]]))
                    w=waves[-1];tests=[]
                    for duration in [.25,.5,.75,1.,2.]:
                        ns=int(16000*duration);starts=sorted({0,(len(w)-ns)//2,len(w)-ns});batch=embedding(np.stack([w[i:i+ns,0] for i in starts]))
                        for start,e in zip(starts,batch):tests.append((duration,start,e,array(w[start:start+ns])))
                    scenes[p,a]=tests
            rows=[]
            for i in range(0,len(people),2):
                pair=people[i:i+2]
                for gap in [0,15,30,60]:
                    pos=[0,gap];profiles=[en[p,a] for p,a in zip(pair,pos)]
                    for j,p in enumerate(pair):
                        for swap in ([False,True] if gap else [False]):
                            true=pos[1-j if swap else j]
                            for duration,start,e,doa in scenes[p,true]:
                                cos=np.array([e@v for v,_ in profiles]);deg=distance(doa,np.array([v for _,v in profiles]));v=pair[np.argmax(cos)];s=pair[np.argmin(deg)]
                                rows.append(dict(pair=i//2,person=p,recording=sources[p][-1][0],distance_m=metres,rt60=rt,gap=gap,swapped=swap,actual_seat_deg=90+true,duration=duration,crop_start=start,doa=doa,voice=v,spatial=s,voice_margin=abs(np.diff(cos)[0]),spatial_margin=abs(np.diff(deg)[0]),angular_error=distance(doa,90+true)))
            tmp=output.with_suffix('.partial')
            with tmp.open('w') as f:
                wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
            tmp.replace(output);print(output.name,len(rows),flush=True)
