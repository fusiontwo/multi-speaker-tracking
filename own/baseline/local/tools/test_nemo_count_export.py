"""Exercise the pre-fix and current score-export entry points on full and clipped manifest regions."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

base=Path(__file__).resolve().parents[2]
root=(base/'.artifacts').resolve()
before='b36bf3639'
current=base/'recipes/nemo_score.py'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def rttm(uid, intervals):
    return ''.join(f'SPEAKER {uid} 1 {start} {length} <NA> <NA> {speaker} <NA> <NA>\n'
                   for start,length,speaker in intervals)


def main():
    prefix=subprocess.check_output(['git','-C',base,'rev-parse','--show-prefix'],text=True).strip()
    old=subprocess.check_output(['git','-C',base,'show',f'{before}:{prefix}recipes/nemo_score.py'])
    assert Path(sys.executable)==root/'env/nemotron/bin/python'
    report=dict(before_commit=before,before_script_sha256=sha(old),after_script_sha256=sha(current.read_bytes()),cases={})
    with tempfile.TemporaryDirectory(prefix='nemo-count-') as tmp:
        work=Path(tmp)
        old_script=work/'before.py'
        old_script.write_bytes(old)
        uid='control'
        regions={'full':(0,3),'subclip':(1,1)}
        for case,(offset,duration) in regions.items():
            folder=work/case
            (folder/'rttm').mkdir(parents=True)
            ref=folder/'ref.rttm'
            ref.write_text(rttm(uid,[(0,1,'before'),(1,.25,'x'),(1.1,.1,'y'),(2,.1,'after')]))
            hyp=folder/'rttm'/(uid+'.rttm')
            hyp.write_text(rttm(uid,[(1,.25,'x'),(1.1,.1,'y')]))
            manifest=dict(audio_filepath=str(folder/(uid+'.wav')),rttm_filepath=str(ref),offset=offset,duration=duration)
            (folder/'audio.jsonl').write_text(json.dumps(manifest)+'\n')
            results={}
            for tag,script in [('before',old_script),('after',current)]:
                done=subprocess.run([sys.executable,script,folder],capture_output=True,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
                results[tag]=dict(score=json.loads((folder/'score.json').read_bytes()),stdout=done.stdout.decode().replace(str(work),'$WORK'))
            a,b=[v['score'] for v in results.values()]
            assert all(a[k]==b[k] for k in ('DER_percent','miss_percent','confusion_percent','false_alarm_percent'))
            assert (a['SCA_percent'],a['speaker_count_MAE'])==(0,2)
            assert (b['SCA_percent'],b['speaker_count_MAE'])==((0,2) if case=='full' else (100,0))
            report['cases'][case]=dict(offset=offset,duration=duration,reference=ref.read_text(),hypothesis=hyp.read_text(),**results)
    target=base/'evidence/inputs/nemo-count-export-regression.json'
    target.write_text(json.dumps(report,indent=2)+'\n')
    print([(k,v['before']['score']['SCA_percent'],v['after']['score']['SCA_percent']) for k,v in report['cases'].items()])


if __name__=='__main__':
    main()
