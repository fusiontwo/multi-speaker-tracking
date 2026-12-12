import hashlib,json,os,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parents[3]
sys.path.insert(0,str(base))
from research_baseline.inference.dixtral_recording import run
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
old=read(base/'audit/uma16-dixtral-followup/result.json')
producer=read(base/'audit/uma16-inference-20261203/metrics.json')
ep=Path(producer['episode'])
program=read(ep.parents[2]/'programs/Bmr031/program.json')
qc=read(ep/'qc.json')
assert qc['verdict']=='pass' and qc['content_start_frame']==old['source_content_start_frame']==229830
assert read(ep/'episode.json')['program_sha256']==program['sha256']
assert old['hardware_channel_zero_based']==7 and sha(base/old['crop'])==old['crop_sha256']
mono=here/'uma16-16s.wav'
subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-threads','1','-i',base/old['crop'],
                '-filter_threads','1','-af','pan=1c|c0=c7','-c:a','pcm_s32le',mono],check=True)
assert sha(mono)==old['mono_sha256']
rttm=here/'oracle.rttm'
with rttm.open('x') as f:
    for s in program['participants']:
        for a,b,_ in s['segments_s']:
            x,y=max(0,a),min(16,b)
            if x<y:f.write(f'SPEAKER {mono.stem} 1 {x:.6f} {y-x:.6f} <NA> <NA> {s["id"]} <NA> <NA>\n')
import torch
assert not torch.cuda.is_available() and len(os.sched_getaffinity(0))==torch.get_num_threads()==2
result=run(mono,rttm,conditioning='oracle')
assert result['activity_sha256']==sha(rttm) and result['revision']==old['revision']
(here/'oracle.json').write_text(json.dumps(result,indent=2)+'\n')
print('Completed oracle targets',result['speakers'])
