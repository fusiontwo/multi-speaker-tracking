import time
import numpy as np
import torch
from .common import LEGACY,ROOT,SR

class AcousticModels:
    def __init__(self,asr=True,embedding=True):
        torch.set_num_threads(2)
        self.asr=None; self.encoder=None
        if asr:
            from faster_whisper import WhisperModel
            self.asr=WhisperModel(str(LEGACY/'data/models/whisper-large-v3-turbo'),device='cuda',
                                  compute_type='float16',cpu_threads=2,num_workers=1)
        if embedding:
            from speechbrain.inference.speaker import EncoderClassifier
            self.encoder=EncoderClassifier.from_hparams(source=str(LEGACY/'data/models/ecapa'),
                savedir=str(ROOT/'models/ecapa_runtime'),run_opts={'device':'cuda:0'})
        from silero_vad import load_silero_vad
        self.vad_model=load_silero_vad()

    def transcribe(self,x):
        t=time.perf_counter()
        segments,_=self.asr.transcribe(np.ascontiguousarray(x,dtype=np.float32),language='en',
            beam_size=5,temperature=0.,vad_filter=True,word_timestamps=True,condition_on_previous_text=False)
        segments=list(segments)
        utterances=[dict(start=float(s.start),end=float(s.end),text=s.text.strip(),
                         avg_logprob=float(s.avg_logprob),no_speech_prob=float(s.no_speech_prob)) for s in segments]
        words=[dict(start=float(w.start),end=float(w.end),word=w.word.strip(),probability=float(w.probability))
               for s in segments for w in (s.words or [])]
        return dict(text=' '.join(s['text'] for s in utterances),segments=utterances,words=words,
                    seconds=time.perf_counter()-t)

    def vad(self,x):
        from silero_vad import get_speech_timestamps
        return get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)),
                                    self.vad_model,sampling_rate=SR,return_seconds=True)

    def embed(self,x):
        x=np.asarray(x,dtype=np.float32)
        if len(x)<3200:x=np.pad(x,(0,3200-len(x)))
        with torch.inference_mode():
            v=self.encoder.encode_batch(torch.from_numpy(x[None]).to('cuda')).cpu().numpy().ravel()
        return v/max(np.linalg.norm(v),1e-12)

def cluster_windows(models,x,n_speakers=None,threshold=.65):
    from scipy.cluster.hierarchy import linkage,fcluster,cut_tree
    from scipy.spatial.distance import pdist
    t=time.perf_counter(); windows=[]; embeddings=[]
    for span in models.vad(x):
        for start in np.arange(span['start'],span['end'],1.5):
            end=min(start+3,span['end'])
            if end-start<.2:continue
            embeddings.append(models.embed(x[round(start*SR):round(end*SR)]))
            windows.append(dict(start=float(start),end=float(min(start+1.5,span['end']))))
    if len(embeddings)>1:
        z=linkage(pdist(np.asarray(embeddings),metric='cosine'),method='average')
        labels=cut_tree(z,n_clusters=min(n_speakers,len(embeddings))).ravel() if n_speakers else fcluster(z,threshold,criterion='distance')
    else:labels=np.zeros(len(embeddings),int)
    centers=[]
    for label in sorted(set(labels)):
        center=np.mean(np.asarray(embeddings)[np.asarray(labels)==label],axis=0)
        centers.append(center/max(np.linalg.norm(center),1e-12))
    for s,l,e in zip(windows,labels,embeddings):
        similarities=sorted(float(center@e) for center in centers)
        s.update(speaker=f'spk_{l}',embedding_top1_cosine=similarities[-1],
                 embedding_margin=similarities[-1]-similarities[-2] if len(similarities)>1 else None)
    return windows,dict(seconds=time.perf_counter()-t,n_windows=len(windows),
                        n_speakers_constraint=n_speakers,ahc_cosine_distance_threshold=threshold)
