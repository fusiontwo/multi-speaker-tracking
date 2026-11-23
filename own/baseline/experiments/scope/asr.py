"""Identical local ASR at a fixed block boundary for every observed waveform."""
from time import perf_counter
from faster_whisper import WhisperModel
from .common import *

def main():
    ck=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').iterdir())
    model=WhisperModel(str(ck),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    for s in read(ROOT/'protocol.json')['roster']:
        dest=ROOT/'asr'/f"{s['session']}.json"
        if dest.exists():continue
        x=waves(s);rows=[]
        for i in range(COUNT):
            block={}
            for arm in ARMS if i>=WARM else ('raw',):
                y=x[i*SR*BLOCK:(i+1)*SR*BLOCK,0].copy() if arm=='raw' else sf.read(SCRATCH/key(s,i)/(arm+'.wav'),dtype='float32')[0]
                t=perf_counter()
                segments,_=model.transcribe(y,language='en',beam_size=5,temperature=0,condition_on_previous_text=False,word_timestamps=True,vad_filter=True)
                words=[dict(w=w.word.strip(),a=i*BLOCK+min(BLOCK,w.start),b=i*BLOCK+min(BLOCK,w.end),p=w.probability) for seg in segments for w in seg.words]
                block[arm]=dict(words=words,seconds=perf_counter()-t)
            rows.append(block)
        save(dest,rows);print('asr',s['session'],flush=True)
if __name__=='__main__':main()
