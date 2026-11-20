"""Frozen strong diarizer, one continuous invocation; no GT count, boundaries or identity."""
import argparse
import collections
import json
from pathlib import Path
import resource
import time
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

# Only legacy audio I/O compatibility; model inference code/weights are unchanged.
if not hasattr(torchaudio,"AudioMetaData"):
    torchaudio.AudioMetaData=collections.namedtuple("AudioMetaData","sample_rate num_frames num_channels bits_per_sample encoding")
def info(path,**kwargs):
    s=sf.info(path);return torchaudio.AudioMetaData(s.samplerate,s.frames,s.channels,32,"PCM_F")
def load(path,frame_offset=0,num_frames=-1,normalize=True,channels_first=True,**kwargs):
    x,sr=sf.read(path,start=frame_offset,frames=num_frames,dtype="float32",always_2d=True)
    return torch.from_numpy(x.T.copy() if channels_first else x.copy()),sr
torchaudio.info=info;torchaudio.load=load
if not hasattr(torchaudio,"list_audio_backends"):torchaudio.list_audio_backends=lambda:["soundfile"]
from diarizen.pipelines.inference import DiariZenPipeline
from common import OUT,PRIOR,SR,audio,asr_input,dump,read,sha


def main():
    p=argparse.ArgumentParser();p.add_argument("--synthetic",action="store_true");p.add_argument("--source",action="store_true");a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(20261111)
    weights=PRIOR/"runs/20261105_adversarial/data/models"
    t=time.perf_counter();pipe=DiariZenPipeline(weights/"diarizen-wavlm-large-s80-md-v2",str(weights/"speaker_embedding.bin"))
    pipe._segmentation.batch_size=4;pipe.embedding_batch_size=4
    output=OUT/("e3_diarization" if a.synthetic else "source_diarization" if a.source else "diarization");output.mkdir(exist_ok=True)
    dump(output/"model.json",dict(model="BUT-FIT/diarizen-wavlm-large-s80-md-v2",load_seconds=time.perf_counter()-t,
                                  model_sha256=sha(weights/"diarizen-wavlm-large-s80-md-v2/pytorch_model.bin"),
                                  embedding_sha256=sha(weights/"speaker_embedding.bin"),no_gt_count=True))
    scenes=read(OUT/"synthetic/scenes.json") if a.synthetic else [dict(id="full",audio=str(OUT/"inputs"/("source_mix.wav" if a.source else "mic01_full.wav")))]
    for scene in scenes:
        target=output/f"{scene['id']}.json"
        if target.exists():continue
        x=audio(scene["audio"])[:,0];y,level=asr_input(x)
        prepared=output/"current_input.wav";sf.write(prepared,y,SR,subtype="FLOAT")
        t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        ann=pipe(str(prepared),sess_name=scene["id"]);torch.cuda.synchronize()
        seg=[dict(start=float(s.start),end=float(s.end),speaker=str(sp)) for s,_,sp in ann.itertracks(yield_label=True)]
        dump(target,dict(id=scene["id"],segments=seg,seconds=time.perf_counter()-t,level=level,
                         peak_vram_bytes=torch.cuda.max_memory_allocated(),oracle=False,
                         predicted_speakers=len({s['speaker'] for s in seg})))
        print("DIAR",scene["id"],len(seg),len({s['speaker'] for s in seg}),flush=True)
    (output/"current_input.wav").unlink(missing_ok=True)


if __name__=="__main__":main()
