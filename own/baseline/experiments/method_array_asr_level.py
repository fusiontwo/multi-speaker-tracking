"""Isolate recognition-level gain from the level presented to posterior sampling."""
import argparse
from dataclasses import asdict
import json
import numpy as np
from faster_whisper import WhisperModel
from meeteval.wer.wer.cp import cp_word_error_rate
from scipy.signal import resample_poly
import soundfile as sf
from evaluation.io import read_jsonl,load_audio,digest
from experiments.method_array_level import ROOT,OUT,IDS,MANIFEST,ASR,words
from scripts.serial_experiments import save

def main(phase):
    OUT.mkdir(exist_ok=True,parents=True)
    sessions={(s['dataset'],s['session']):s for s in read_jsonl(MANIFEST)}
    model=WhisperModel(str(ASR),device='cpu',cpu_threads=3,compute_type='int8',local_files_only=True)
    for i in IDS:
        case=ROOT/f'case_{i:02d}';dst=OUT/case.name;dst.mkdir(exist_ok=True)
        file=dst/('asr_level_'+phase+'.json')
        if file.exists():continue
        r=json.loads((case/'score.json').read_text());s=sessions[r['dataset'],r['session']]
        rec=next(a for a in s['recordings'] if a['recording']==r['recording'])
        x,sr=load_audio(rec,r['start'],r['start']+r['duration'],[0,1,2]);assert sr==16000
        x=resample_poly(x,1,2,axis=0);amp=.057/np.sqrt(np.mean(x.astype(float)**2))
        folder=(case if phase=='original' else dst)/'separator'
        images=[]
        for j in range(2):
            w,hz=sf.read(folder/f'trial0_reference_s{j}.wav',dtype='float32');assert hz==8000 and len(w)==len(x)
            images.append(w*amp if phase=='original' else w)
        variants={'separated':images}
        if phase=='original':variants['raw']=[x[:,0]*amp]
        result={}
        for name,streams in variants.items():
            hyp={}
            for j,w in enumerate(streams):
                segs,_=model.transcribe(resample_poly(w.astype('float32'),2,1),language='en',task='transcribe',beam_size=5,
                    temperature=0.,condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
                hyp[str(j)]=' '.join(w for seg in segs for w in words(seg.text))
            result[name]=dict(hyp=hyp,score=asdict(cp_word_error_rate(r['ref'],hyp)))
        save(file,dict(case=i,dataset=r['dataset'],scale=amp,results=result,code=digest(__file__),receipt=digest(folder/'run.json')))
        print(i,phase,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['original','common']);main(p.parse_args().phase)
