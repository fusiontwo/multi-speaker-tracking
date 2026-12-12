"""Independent common VAD or ASR on raw ch0; one atomic file per meeting."""
import argparse,datetime,json,os,subprocess,wave
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('method',choices=['webrtc','asr']);args=p.parse_args()
dst=Path(__file__).resolve().parents[1]/'results'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')
out=dst/args.method;out.mkdir(exist_ok=True)
if args.method=='webrtc':
    import webrtcvad
else:
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    model=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*/model.bin')).parent
    decoder=WhisperModel(str(model),device='cpu',compute_type='int8',cpu_threads=2,num_workers=1,local_files_only=True)
for r in json.loads((dst/'recordings.json').read_text()):
    target=out/(r['meeting_id']+'.json')
    if target.exists():continue
    seg=[];start=r['start'];duration=r['end']-start
    if args.method=='webrtc':
        vad=webrtcvad.Vad(2)
        pcm=subprocess.check_output(['ffmpeg','-v','error','-ss',str(start),'-i',r['channels'][0],'-f','s16le','-ac','1','-ar','16000','pipe:1'])
        onset=None;last=None
        for j in range(len(pcm)//640):
            if vad.is_speech(pcm[j*640:(j+1)*640],16000):
                if onset is None:onset=j
                last=j
            if onset is not None and (j-last>=10 or j==len(pcm)//640-1):
                if (last-onset+1)*.02>=.10:seg.append(dict(a=start+.02*onset,b=min(r['end'],start+.02*(last+1)),text=''))
                onset=None
    else:
        wav=decode_audio(r['channels'][0],sampling_rate=16000)[round(start*16000):]
        it,_=decoder.transcribe(wav,language='en',beam_size=1,word_timestamps=True,vad_filter=False,condition_on_previous_text=True)
        for x in it:
            a=start+x.start;b=min(r['end'],start+x.end)
            if b>a:seg.append(dict(a=a,b=b,text=x.text.strip(),words=[[start+w.start,min(r['end'],start+w.end),w.word] for w in (x.words or []) if w.end>w.start]))
    tmp=target.with_suffix('.partial');tmp.write_text(json.dumps(seg));tmp.replace(target);print(r['meeting_id'],len(seg),flush=True)
