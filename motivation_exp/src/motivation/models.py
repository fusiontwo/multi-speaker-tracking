import time
import numpy as np
import torch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from .common import ROOT

class Models:
    def __init__(self,diarize=True):
        torch.set_num_threads(4)
        from faster_whisper import WhisperModel
        from silero_vad import load_silero_vad
        self.asr=WhisperModel(str(ROOT/'data/models/whisper-large-v3-turbo'),device='cuda',compute_type='float16',cpu_threads=4)
        self.vad_model=load_silero_vad()
        self.encoder=None
        if diarize:
            from speechbrain.inference.speaker import EncoderClassifier
            self.encoder=EncoderClassifier.from_hparams(source='speechbrain/spkrec-ecapa-voxceleb',savedir=str(ROOT/'data/models/ecapa'),run_opts={'device':'cuda:0'})

    def transcribe(self,x,vad=False,beam=5,**decode_kwargs):
        t=time.perf_counter()
        segments,info=self.asr.transcribe(np.ascontiguousarray(x,dtype=np.float32),language='en',beam_size=beam,
            temperature=0.,vad_filter=vad,word_timestamps=True,condition_on_previous_text=False,**decode_kwargs)
        segments=list(segments) # Inference is lazy: timing must include consumption.
        words=[dict(start=w.start,end=w.end,word=w.word.strip(),probability=w.probability) for s in segments for w in (s.words or [])]
        text=' '.join(s.text.strip() for s in segments)
        return dict(text=text,words=words,seconds=time.perf_counter()-t,
            avg_logprob=float(np.mean([s.avg_logprob for s in segments])) if segments else -10.,
            no_speech_prob=float(np.mean([s.no_speech_prob for s in segments])) if segments else 1.)

    def vad(self,x):
        from silero_vad import get_speech_timestamps
        t=time.perf_counter()
        p=get_speech_timestamps(torch.tensor(x,dtype=torch.float32),self.vad_model,sampling_rate=16000,return_seconds=True)
        return p,time.perf_counter()-t

    def diarize(self,x,vad_override=None):
        t=time.perf_counter();vad=vad_override if vad_override is not None else self.vad(x)[0]; windows=[];emb=[]
        for s in vad:
            for start in np.arange(s['start'],s['end'],1.5):
                end=min(start+3.,s['end']);a=x[int(start*16000):int(end*16000)]
                if len(a)<3200: a=np.pad(a,(0,3200-len(a)))
                with torch.inference_mode(): e=self.encoder.encode_batch(torch.tensor(a[None],device='cuda')).cpu().numpy().ravel()
                emb.append(e/(np.linalg.norm(e)+1e-12));windows.append(dict(start=float(start),end=float(min(start+1.5,s['end']))))
        if len(emb)>1:
            from speechbrain.integrations.alignment.diarization import Spec_Clust_unorm
            np.random.seed(1234)
            clustering=Spec_Clust_unorm(min_num_spkrs=1,max_num_spkrs=10)
            clustering.do_spec_clust(np.asarray(emb),k_oracle=None,p_val=.3)
            labels=clustering.labels_
        else: labels=np.ones(len(emb),int)
        out=[]
        for w,lab in zip(windows,labels):
            w['speaker']=f'cluster_{lab}'
            if out and out[-1]['speaker']==w['speaker'] and w['start']-out[-1]['end']<.31 and w['end']-out[-1]['start']<=12:
                out[-1]['end']=w['end']
            else: out.append(w)
        torch.cuda.synchronize()
        return out,vad,time.perf_counter()-t

def gss_extract(x,segments,target,start,end,context=10.,iterations=20,wpe=False):
    """Official desh2608/gss CACGMM + MVDR, no WPE in this screening variant.

    All costs include context, transfer, mask estimation, beamforming and synthesis.
    Source annotations supplied by caller determine oracle status.
    """
    import cupy as cp
    from gss.core import GSS, Beamformer
    from gss.core.stft_module import stft, istft
    from gss.utils.data_utils import activity_time_to_frequency
    cp.cuda.Stream.null.synchronize();t=time.perf_counter()
    lo=max(0,int((start-context)*16000));hi=min(len(x),int((end+context)*16000))
    relevant=[s for s in segments if s['end']*16000>lo and s['start']*16000<hi]
    speakers=sorted(set(s['speaker'] for s in relevant)|{target})
    acts=np.zeros((len(speakers)+1,hi-lo),bool);acts[-1]=True
    for s in relevant:
        a=max(0,int(s['start']*16000)-lo);b=min(hi-lo,int(s['end']*16000)-lo)
        acts[speakers.index(s['speaker']),a:b]=1
    af=activity_time_to_frequency(acts,stft_window_length=1024,stft_shift=256,stft_fading=True,stft_pad=True)
    obs=stft(cp.asarray(x[lo:hi].T),size=1024,shift=256,fading=True)
    if wpe:
        from gss.core import WPE
        obs=WPE(taps=10,delay=2,iterations=3,psd_context=0)(obs)
    masks=GSS(iterations=iterations,iterations_post=1)(obs,af)
    k=speakers.index(target)
    est=Beamformer(postfilter=None)(obs,target_mask=masks[k],distortion_mask=cp.sum(masks,axis=0)-masks[k])
    y=istft(est,size=1024,shift=256,fading=True)
    if hasattr(y,'get'): y=y.get()
    y=np.asarray(y).ravel()[int(start*16000)-lo:int(end*16000)-lo]
    cp.cuda.Stream.null.synchronize();elapsed=time.perf_counter()-t
    if not np.all(np.isfinite(y)): raise RuntimeError('Non-finite GSS output')
    return y.astype(np.float32),elapsed
