"""Common-gain sensitivity of the immutable sampler, paired on six frozen excerpt indices."""
import json
from dataclasses import asdict
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from faster_whisper import WhisperModel
from meeteval.wer.wer.cp import cp_word_error_rate
from evaluation.io import digest, read_jsonl, write_jsonl, load_audio
from experiments.four_array_validation import ROOT, MANIFEST, ASR, words
from scripts.serial_experiments import save

OUT=Path('results/metrics/method_reliability/arraydps/level')
IDS=[0,8,17,18,26,35]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(cases=IDS,case_rule='first, middle and last of each frozen 18-excerpt roster',
        input='one positive scalar for all three channels, RMS at 8 kHz = 0.057; inverse before identical ASR',
        purpose='sensitivity only; no best-level selection',original=digest(ROOT/'protocol.json'),
        code=digest(__file__),asr=digest(ASR/'model.bin'))
    proto=OUT/'protocol.json'
    if proto.exists() and json.loads(proto.read_text())!=protocol:
        raise ValueError('Level protocol changed')
    save(proto,protocol)
    sessions={(s['dataset'],s['session']):s for s in read_jsonl(MANIFEST)}
    asr=WhisperModel(str(ASR),device='cpu',cpu_threads=3,compute_type='int8',local_files_only=True)
    for i in IDS:
        dst=OUT/f'case_{i:02d}';dst.mkdir(exist_ok=True)
        if (dst/'paired.json').exists():continue
        r=json.loads((ROOT/f'case_{i:02d}'/'score.json').read_text())
        s=sessions[r['dataset'],r['session']]
        rec=next(a for a in s['recordings'] if a['recording']==r['recording'])
        x,sr=load_audio(rec,r['start'],r['start']+r['duration'],[0,1,2])
        assert sr==16000
        amp=.057/np.sqrt(np.mean(resample_poly(x,1,2,axis=0).astype(float)**2))
        sampler=dst/'separator'
        with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
            wav=Path(tmp)/'input.wav';sf.write(wav,x*amp,sr,subtype='FLOAT')
            manifest=Path(tmp)/'manifest.jsonl'
            write_jsonl(manifest,[dict(dataset=r['dataset'],session=r['session'],split=s['split'],
                recordings=[dict(recording=rec['recording'],audio_paths=[str(wav)],sample_rate=sr,channels=3)])])
            if not (sampler/'run.json').exists():
                cmd=['.venv-gpu/bin/python','-m','baselines.arraydps.run','--dataset',r['dataset'],'--session',r['session'],
                    '--recording',r['recording'],'--manifest',str(manifest),'--start','0','--duration',str(len(x)/sr),
                    '--channels','0','1','2','--speakers','2','--speaker-count-source','oracle','--deterministic-backend','--output',str(sampler)]
                with (dst/'sampling.log').open('a') as stream:
                    subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
            input_digest=digest(wav)
        hyp={}
        for j in range(2):
            y,hz=sf.read(sampler/f'trial0_reference_s{j}.wav',dtype='float32')
            assert hz==8000 and len(y)==(len(x)+1)//2
            segments,_=asr.transcribe(resample_poly((y/amp).astype('float32'),2,1),language='en',task='transcribe',beam_size=5,temperature=0.,
                condition_on_previous_text=False,vad_filter=False,word_timestamps=True)
            hyp[str(j)]=' '.join(w for seg in segments for w in words(seg.text))
        run=json.loads((sampler/'run.json').read_text())
        old=json.loads((ROOT/f'case_{i:02d}'/'separator'/'run.json').read_text())
        for k in ('checkpoint_sha256','steps','channels','recipe','hop_length','sigma_min','Schurn','deterministic_backend'):
            assert run[k]==old[k]
        save(dst/'paired.json',dict(case=i,dataset=r['dataset'],protocol=digest(proto),scale=amp,input_float_wav=input_digest,
            raw=r['scores']['raw']['score'],official=r['scores']['oracle']['score'],common_gain=asdict(cp_word_error_rate(r['ref'],hyp)),
            hypothesis=hyp,measurement=run['measurements'][0]))
        print(i,flush=True)
    rows=[json.loads((OUT/f'case_{i:02d}'/'paired.json').read_text()) for i in IDS]
    save(OUT/'summary.json',{ds:{m:{f:sum(r[m][f] for r in rows if r['dataset']==ds) for f in
        ('errors','length','deletions','insertions','substitutions')} for m in ('raw','official','common_gain')}
        for ds in sorted({r['dataset'] for r in rows})})
if __name__=='__main__':main()
