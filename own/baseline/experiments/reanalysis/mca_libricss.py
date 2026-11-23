"""Score the same frozen MC branch on the registered LibriCSS raw arrays."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from faster_whisper import WhisperModel
import soundfile as sf

from experiments.reanalysis.matched import ARRAY,ASR,OUT,MCA,GATE,recognize
from evaluation.io import digest
from scripts.serial_experiments import save


def main():
    plan=json.loads((ARRAY/'protocol.json').read_text())
    model=WhisperModel(str(ASR),device='cpu',cpu_threads=3,compute_type='int8',local_files_only=True)
    for i,case in enumerate(plan['cases']):
        if case['dataset']!='libricss':
            continue
        target=OUT/f'{i:02}_mca.json'
        paired=json.loads((OUT/f'{i:02}_spatial.json').read_text())
        key=dict(model=digest(MCA/'selected.pt'),asr=plan['asr'],driver=digest(__file__),native=digest('baselines/mca_dcf_ds/infer_four_stream.py'))
        if target.exists():
            assert json.loads(target.read_text())['key']==key
            continue
        with TemporaryDirectory(dir='/dev/shm',prefix='mca-libricss-') as directory:
            tmp=Path(directory)
            args=[sys.executable,'-m','baselines.mca_dcf_ds.infer_four_stream','--dataset','libricss','--model-dir',str(MCA),
                 '--acceptance',str(GATE),'--session',case['session'],'--recording',case['recording'],'--output',directory]
            with target.with_suffix('.log').open('w') as log:
                subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
            seal=json.loads((tmp/'complete.json').read_text())
            protocol=json.loads((tmp/'protocol.json').read_text())
            segments=json.loads((tmp/'activity.json').read_text())
            assert seal['segments_sha256']==digest(tmp/'activity.json') and protocol['model']==key['model']
            a,b=case['start'],case['start']+case['duration']
            subset=[s for s in segments if s['start']<b and s['end']>a]
            ids={s['speaker'] for s in subset}
            streams={}
            for r in seal['streams']:
                if r['speaker'] in ids:
                    assert digest(r['file'])==r['sha256']
                    streams[r['speaker']],sr=sf.read(r['file'],dtype='float32',start=round(16000*a),stop=round(16000*b))
                    assert sr==16000
            tick=perf_counter()
            action=recognize(model,streams,case['ref'])
            action.update(recognition_seconds=perf_counter()-tick,additional_separator_seconds=None)
            save(target,dict(key=key,case=i,**case,actions={'mca':action},input_pcm_sha256=paired['input_pcm_sha256'],
                             model=key['model'],source_hashes=protocol['inputs'],peak_separator_bytes=seal['peak_separator_bytes'],
                             full_meeting_seconds=seal['elapsed_s_including_frontend'],sc_seconds=seal['SC_cost_s'],
                             estimated_activities=subset,session_activity=segments,activity_sha256=seal['segments_sha256'],
                             streams=[(r['speaker'],r['sha256']) for r in seal['streams']]))
        print(i,case['session'],flush=True)


if __name__=='__main__':
    main()
