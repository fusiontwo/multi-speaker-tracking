"""Single-case process-to-transcript latency; one fresh process per complete action."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT=Path('results/baseline_reanalysis')
OUT=ROOT/'latency'
ARCH=Path('results/metrics/independent_audit/arraydps/meetings/case_18')


def one(action,target):
    from faster_whisper import WhisperModel
    import torch
    import soundfile as sf
    from scipy.signal import resample_poly
    from evaluation.io import load_audio,read_jsonl
    from baselines.spatialnet.infer_milestone import extract
    from baselines.spatialnet.system import load_trained
    from experiments.reanalysis.matched import ASR,WEIGHTS,mca_crop,recognize,words,MANIFEST
    case=json.loads((ARCH/'score.json').read_text())
    s=next(v for v in read_jsonl(MANIFEST) if v['session']==case['session'] and v['dataset']==case['dataset'])
    r=next(v for v in s['recordings'] if v['recording']==case['recording'])
    asr=WhisperModel(str(ASR),device='cpu',cpu_threads=3,compute_type='int8',local_files_only=True)
    torch.set_num_threads(2)
    with TemporaryDirectory(dir='/dev/shm',prefix='latency-') as tmp:
        if action=='arraydps':
            argv=json.loads((ARCH/'command.json').read_text());argv[-1]=tmp
            subprocess.run(argv,check=True)
            hyp={}
            for j in range(2):
                y,sr=sf.read(Path(tmp)/f'trial0_reference_s{j}.wav',dtype='float32');assert sr==8000
                segs,_=asr.transcribe(resample_poly(y,2,1),language='en',task='transcribe',beam_size=5,temperature=0.,
                                       condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
                hyp[str(j)]=' '.join(w for seg in segs for w in words(seg.text))
        else:
            if action=='mca':
                streams,_=mca_crop(case,OUT/'native_mca',Path(tmp))
            else:
                x,sr=load_audio(r,case['start'],case['start']+case['duration'])
                if action=='spatialnet':
                    model=load_trained(WEIGHTS[10000],'cuda')[0].eval()
                    y,_=extract(model,x,sr,'cuda');streams=dict(zip(('0','1'),y))
                else:
                    idx=int(action=='channel1');streams={str(idx):x[:,idx]}
            hyp=recognize(asr,streams,case['ref'])['hyp']
        target.write_text(json.dumps(hyp)+'\n')


def main():
    OUT.mkdir(exist_ok=True)
    for action in ['raw','channel1','spatialnet','mca','arraydps']:
        receipt=OUT/(action+'.json')
        if receipt.exists():continue
        # The new transcript is the endpoint; wait for clean interpreter teardown as well.
        target=OUT/(action+'_transcript.json')
        boot='import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("experiments.reanalysis.latency",run_name="__main__")'
        with (OUT/(action+'.log')).open('w') as log:
            tick=perf_counter()
            subprocess.run(['.venv-gpu/bin/python','-u','-c',boot,action,str(target)],stdout=log,stderr=subprocess.STDOUT,check=True)
            elapsed=perf_counter()-tick
        source=ARCH/'score.json' if action=='arraydps' else ROOT/'matched'/('18_mca.json' if action=='mca' else '18_spatial.json')
        v=json.loads(source.read_text())
        expected=v['scores']['oracle']['hyp'] if action=='arraydps' else v['actions'][action]['hyp']
        assert json.loads(target.read_text())==expected
        receipt.write_text(json.dumps(dict(case=18,session=v['session'],action=action,audio_s=4.,elapsed_s=elapsed,
                   RTF=elapsed/4.,source=str(source),transcript_equal=True,scope='Fresh process launch through transcript serialization, scratch removal and successful exit. Model load and ASR included; warm host filesystem caches. Single run.'),indent=2)+'\n')
        print(action,elapsed,flush=True)


if __name__=='__main__':
    if len(sys.argv)>1:one(sys.argv[1],Path(sys.argv[2]))
    else:main()
