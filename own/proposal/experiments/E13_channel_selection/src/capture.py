import csv,json,os,subprocess,sys,time
from itertools import combinations
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from common.data_adapters.audio_features import *
from scipy.signal import stft,istft
DST=Path(__file__).resolve().parents[1]/'results'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
class Capture:
    def __init__(self,ep):
        self.info=ep;self.offset=np.cumsum([0]+[n for f,n in ep['chunks']])
    def read(self,a,b):
        a,b=np.rint(self.info['start_frame']+np.array([a,b])*self.info['rate']).astype(int)
        pieces=[]
        for i,(path,_) in enumerate(self.info['chunks']):
            x=max(a,self.offset[i]);y=min(b,self.offset[i+1])
            if x>=y:continue
            data=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-ss',f'{(x-self.offset[i])/16000:.8f}','-i',path,'-t',f'{(y-x)/16000:.8f}','-f','f32le','-acodec','pcm_f32le','-threads','1','pipe:1'])
            block=np.frombuffer(data,'<f4').reshape(-1,16);assert len(block)==y-x,(path,x,y,len(block))
            pieces.append(block)
        return np.concatenate(pieces)
class SeatSRP:
    def __init__(self,cfg):
        self.pos=np.array(cfg['coordinates_m']);self.pos-=self.pos.mean(0)
        self.people=sorted(cfg['azimuths']);angles=np.deg2rad([cfg['azimuths'][k] for k in self.people])
        self.rays=np.array([np.cos(angles),np.sin(angles)]).T
        self.dist=np.linalg.norm(.30*self.rays[:,None,:]-self.pos[None,:,:],axis=2)
        self.freq=np.fft.rfftfreq(512,1/16000);self.band=(self.freq>=300)&(self.freq<=3500)
        self.i,self.j=np.triu_indices(len(self.pos),1)
        self.phase=np.exp(2j*np.pi*(self.dist[:,self.i]-self.dist[:,self.j])[:,:,None]/343*self.freq[self.band]).astype('complex64')
        self.hann=np.hanning(512).astype('float32')
    def pair_scores(self,x):
        frames=np.lib.stride_tricks.sliding_window_view(x,512,axis=0)[::256]
        fft=rfft(frames*self.hann,axis=-1)[:,:,self.band]
        cross=fft[:,self.i,:]*fft[:,self.j,:].conj();norm=(cross/np.maximum(abs(cross),1e-12)).mean(0)
        return np.einsum('skf,kf->sk',self.phase,norm).real/len(self.freq[self.band])
    def choose(self,scores,mask):
        sel=np.isin(self.i,mask)&np.isin(self.j,mask)
        vals=scores[:,sel].mean(1);idx=vals.argmax()
        return self.people[idx],float(np.sort(vals)[-1]-np.sort(vals)[-2])
    def geometric(self,k,kind,angle=None):
        ds=np.linalg.norm(self.pos[:,None,:]-self.pos[None,:,:],axis=2)
        if kind=='central':return np.argsort(np.linalg.norm(self.pos,axis=1),kind='stable')[:k]
        if kind=='speaker':
            axis=np.array([-self.rays[angle,1],self.rays[angle,0]]);ds=abs(np.subtract.outer(self.pos@axis,self.pos@axis))
        i,j=np.unravel_index(np.argmax(ds),ds.shape);chosen=[i,j]
        while len(chosen)<k:
            v=ds[:,chosen];score=v.min(1) if kind=='distributed' else v.sum(1);score[chosen]=-np.inf
            chosen.append(score.argmax())
        return np.array(chosen[:k])
    def beam(self,x,person,kind):
        idx=self.people.index(person);tau=(self.dist[idx]-self.dist[idx].mean())/343
        _,_,z=stft(x.T,fs=16000,nperseg=512,noverlap=256,axis=-1)
        a=np.exp(-2j*np.pi*self.freq[:,None]*tau)
        if kind=='DAS':weights=a/len(tau)
        else:
            dist=np.linalg.norm(self.pos[:,None,:]-self.pos[None,:,:],axis=2)
            # Diffuse-field MVDR with a fixed diagonal loading, zero speech-label inputs.
            if not hasattr(self,'inv_noise'):
                self.inv_noise=np.linalg.inv(np.sinc(2*self.freq[:,None,None]*dist[None,:,:]/343)+.05*np.eye(16))
            v=np.einsum('fij,fj->fi',self.inv_noise,a);weights=v/np.sum(a.conj()*v,axis=1)[:,None]
        y=np.einsum('fc,cft->ft',weights.conj(),z)
        return istft(y,fs=16000,nperseg=512,noverlap=256)[1][:len(x)].astype('float32')
def main():
    cfg=json.loads((DST/'capture_config.json').read_text());engine=SeatSRP(cfg);voice=Voice()
    with (DST/'uma_enrollment.csv').open() as f:reference=list(csv.DictReader(f))
    with (DST/'uma_evaluation_audio.csv').open() as f:queries=list(csv.DictReader(f))
    ep=Capture(cfg['episodes']['A1']);centers={}
    for w in reference:centers.setdefault(w['speaker'],[]).append(voice(ep.read(float(w['start']),float(w['end']))[:,0]))
    centers={s:unit(np.mean(x,axis=0)) for s,x in centers.items()}
    def voice_dec(x):
        vec=voice(x);return max(centers,key=lambda s:centers[s]@vec)
    dst=DST/'capture_predictions';dst.mkdir(exist_ok=True)
    sizes=[2,4,6,8,12,16];static={}
    for k in sizes:
        static[k]={name:engine.geometric(k,name) for name in ['central','distributed','aperture']}
        for seed in [7,19,31]:static[k]['random'+str(seed)]=np.random.default_rng(seed).permutation(16)[:k]
    pilot=engine.geometric(4,'distributed')
    for name,info in cfg['episodes'].items():
        if name=='A1':continue
        ep=Capture(info);epdir=dst/name;epdir.mkdir(exist_ok=True)
        for w in queries:
            target=epdir/(w['id']+'.json')
            if target.exists():continue
            x=ep.read(float(w['start']),float(w['end']));pair=engine.pair_scores(x)
            initial,margin=engine.choose(pair,pilot);angle=engine.people.index(initial)
            energy=(x*x).mean(0);quality=np.argsort(-energy)
            masks=[];cache={}
            for k in sizes:
                choices=static[k]|{'quality':quality[:k],'speaker':engine.geometric(k,'speaker',angle)}
                for strat,mask in choices.items():
                    key=tuple(sorted(mask))
                    if key not in cache:cache[key]=engine.choose(pair,mask)
                    pred,gap=cache[key];masks.append(dict(k=k,strategy=strat,mask=[int(v+1) for v in mask],prediction=pred,margin=gap,accessed_channels=16 if strat=='quality' else len(set(mask)|set(pilot)) if strat=='speaker' else k))
            full=engine.choose(pair,np.arange(16))[0]
            preds={method:voice_dec(engine.beam(x,full,method)) for method in ('DAS','MVDR')}
            preds['central_ch1']=voice_dec(x[:,0])
            tmp=target.with_suffix('.partial');tmp.write_text(json.dumps(dict(id=w['id'],episode=name,pilot=initial,pilot_margin=margin,sv=masks,voice=preds)));tmp.replace(target)
        print(name,len(list(epdir.glob('*.json'))),flush=True)
if __name__=='__main__':main()
