"""Run the released QA demo on fresh DiariZen turns for the bundled 30-second meeting."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
import soundfile as sf

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
args=parser.parse_args()
out=args.output.resolve()
out.mkdir(parents=True,exist_ok=False)
base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
os.environ['DIXTRAL_MODEL']=str(root/'models/dixtral')
sys.path.insert(0,str(root/'src/dixtral'))
sys.path.insert(0,str(root/'src/dixtral/demo'))
from pipeline import DixtralDemoProcessor


class QADemo(DixtralDemoProcessor):
    def __init__(self):
        self.device=torch.device('cpu')
        self._load_model()
        self.model.to(self.device)


subprocess.run([str(root/'env/diarizen/bin/python'),str(base/'recipes/ami.py'),
                'diarizen','smoke',str(out/'diarization')],check=True)
segments=[]
for line in (out/'diarization/EN2002a_30s.rttm').read_text().splitlines():
    r=line.split()
    segments.append(dict(start=float(r[3]),end=round(float(r[3])+float(r[4]),3),speaker=r[7]))
segments.sort(key=lambda seg:seg['start'])
audio,sr=sf.read(root/'src/diarizen/example/EN2002a_30s.wav',dtype='float32')
assert sr==16000 and audio.ndim==1
question='What is this speaker discussing?'
answer=QADemo().query_speaker(audio,segments,segments[0]['speaker'],question)
(out/'answer.json').write_text(json.dumps(dict(question=question,speaker=segments[0]['speaker'],answer=answer),indent=2)+'\n')
print(answer)
