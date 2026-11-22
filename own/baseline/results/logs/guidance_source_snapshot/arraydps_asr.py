"""Controlled downstream ASR on original channel 0 and ArrayDPS reference images.
All cases selected BEFORE ASR by GT overlap/length, with oracle source count.
No word timings exist in LibriCSS; report cpWER only, never invented tcpWER.
"""
from pathlib import Path
import json,time,re,dataclasses,argparse
import numpy as np
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
import meeteval
from evaluation.io import read_jsonl,load_audio,digest,write_jsonl

def normalize(text):
    return re.sub(r'[^a-z0-9\s\']',' ',text.lower()).split()

def main():
    p=argparse.ArgumentParser();p.add_argument('--wait-for-batch',action='store_true');p.add_argument('--root',default='results/metrics/arraydps_overlap_v2');a=p.parse_args()
    caches=sorted(Path('/home/yereum/.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*'))
    if not caches:raise FileNotFoundError('ASR checkpoint not locally cached')
    model_path=caches[-1];t0=time.perf_counter();model=WhisperModel(str(model_path),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True);loadtime=time.perf_counter()-t0
    checkpoint=digest(model_path/'model.bin');sessions=read_jsonl('results/manifests/sessions.jsonl');cases=json.loads(Path('configs/arraydps_overlap_candidates.json').read_text());rows=[]
    def transcribe(x):
        t=time.perf_counter();segs,_=model.transcribe(x,language='en',task='transcribe',beam_size=5,temperature=0.,condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
        segs=[dataclasses.asdict(z) for z in segs];return ' '.join(' '.join(normalize(z['text'])) for z in segs),segs,time.perf_counter()-t
    for i,c in enumerate(cases):
        root=Path(a.root)/f'case_{i:02d}'
        waitstart=time.monotonic()
        while not (root/'run.json').exists():
            if not a.wait_for_batch:raise FileNotFoundError(root/'run.json')
            if time.monotonic()-waitstart>900:raise TimeoutError('Separation did not finish in 15 minutes')
            time.sleep(5)
        s=next(s for s in sessions if s['dataset']=='libricss' and s['session']==c['session']);r=s['recordings'][0]
        raw,sr=load_audio(r,c['start'],c['end'],[0]);assert sr==16000
        import soundfile as sf
        separated=[]
        for k in range(2):
            x,sr=sf.read(root/f'trial0_reference_s{k}.wav',dtype='float32');assert sr==8000;separated.append(resample_poly(x,2,1))
        ref={u['speaker']:' '.join(normalize(u['text'])) for u in c['utterances']}
        outputs={}
        for action,audios in [('raw_channel_0',[raw[:,0]]),('arraydps_3ch',separated)]:
            hyp={};segments={};seconds=0.
            for k,x in enumerate(audios):
                text,seg,elapsed=transcribe(x);hyp[str(k)]=text;segments[str(k)]=seg;seconds+=elapsed
            # Official MeetEval single-recording cpWER, no pseudo timestamps.
            from meeteval.wer.wer.cp import cp_word_error_rate
            score=cp_word_error_rate(ref,hyp)
            outputs[action]=dict(hypotheses=hyp,segments=segments,cpwer=dataclasses.asdict(score),asr_seconds=seconds)
            rows.append(dict(case=i,dataset='libricss',session=c['session'],duration=c['duration'],action=action,
                cpwer=dataclasses.asdict(score),asr_seconds=seconds,oracle_segmentation=True,oracle_source_count=True))
        (root/'asr.json').write_text(json.dumps(dict(references=ref,outputs=outputs,asr_model='mobiuslabsgmbh/faster-whisper-large-v3-turbo',
            checkpoint_sha256=checkpoint,local_revision=model_path.name,device='cpu',compute_type='int8',beam_size=5,
            normalization='lowercase ASCII alphanumerics plus apostrophe; punctuation removed; no number/contraction expansion',
            model_load_seconds=loadtime,task='cross-dataset oracle-segment cpWER pilot, not original paper ASR backend'),indent=2))
        write_jsonl(Path(a.root)/'asr_summary.jsonl',rows);print('ASR case',i,'completed',flush=True)
if __name__=='__main__':main()
