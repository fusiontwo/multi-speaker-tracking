"""Cross singleton/batch frame selection on independent AMI development speech."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
from transformers import WhisperFeatureExtractor
from transformers.models.whisper.generation_whisper import WhisperGenerationMixin

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
from research_baseline.inference.dicow_recording import respect_longform_frame_mask

def signature(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()

def segment(model,features,mask,offset,short=False):
    lengths,seek=model._retrieve_max_frames_and_seek(len(features),mask,features.shape[-1],short)
    seek+=offset
    sizes=(lengths-seek).clamp(min=0,max=3000)
    return WhisperGenerationMixin._get_input_segment(features,seek,sizes,3000,len(features),list(range(len(features))))

def main():
    art=root/".artifacts"
    native=SimpleNamespace(_retrieve_max_frames_and_seek=WhisperGenerationMixin._retrieve_max_frames_and_seek)
    fixed=SimpleNamespace(_retrieve_max_frames_and_seek=native._retrieve_max_frames_and_seek)
    respect_longform_frame_mask(fixed)
    extractor=WhisperFeatureExtractor.from_pretrained(art/"models/dicow",local_files_only=True)
    audio=[]
    features=[]
    masks=[]
    for uid,duration in (("IB4001",41.37),("IS1008a",65.94)):
        source=art/"outputs/lseend-paperfaithful-20261202/A/data-dev"/(uid+".wav")
        raw=subprocess.check_output(["ffmpeg","-nostdin","-loglevel","error","-ss","120","-i",str(source),
                                     "-t",str(duration),"-ar","16000","-ac","1","-f","f32le","-"])
        pcm=np.frombuffer(raw,dtype="<f4")
        assert len(pcm)==round(16000*duration)
        batch=extractor(pcm,sampling_rate=16000,return_tensors="pt",return_attention_mask=True,
                        truncation=False,padding="longest",pad_to_multiple_of=extractor.n_samples)
        features.append(batch.input_features)
        masks.append(batch.attention_mask)
        audio.append(dict(uid=uid,start=120,duration=duration,pcm_sha256=hashlib.sha256(raw).hexdigest()))
    width=max(x.shape[-1] for x in features)
    packed,attention=[torch.cat([torch.nn.functional.pad(x,(0,width-x.shape[-1])) for x in values]) for values in (features,masks)]
    for i,(f,m) in enumerate(zip(features,masks,strict=True)):
        offset=(int(m.sum())//3000)*3000
        observed=segment(native,packed,attention,offset)[i]
        assert torch.equal(segment(fixed,packed,attention,offset)[i],observed)
        old,new=[segment(model,f,m,offset)[0] for model in (native,fixed)]
        valid=int(m.sum())-offset
        assert torch.equal(old[:,:valid],observed[:,:valid]) and torch.equal(new,observed)
        assert torch.count_nonzero(old[:,valid:]) and not torch.count_nonzero(new[:,valid:])
        audio[i].update(valid_frames=int(m.sum()),padded_frames=f.shape[-1],offset=offset,
                        erroneous_features=int(torch.count_nonzero(old!=observed)),
                        corrected_differences=int(torch.count_nonzero(new!=observed)),paired_sha256=signature(observed))
    # Shortform and absent-mask singleton inputs retain the release rule.
    for short,mask in [(True,masks[0]),(False,None)]:
        assert torch.equal(segment(native,features[0],mask,0,short),segment(fixed,features[0],mask,0,short))
    path=here/"dicow-mask-dev.json"
    p=path.with_suffix(".pending")
    p.write_text(json.dumps(dict(release=WhisperGenerationMixin.__module__,rows=audio),indent=1)+"\n")
    p.replace(path)

if __name__=="__main__":
    main()
