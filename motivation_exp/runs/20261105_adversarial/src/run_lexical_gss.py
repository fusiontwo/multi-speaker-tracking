import sys,json
from pathlib import Path
import soundfile as sf
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parents[1]/'src'))
from motivation.models import Models,gss_extract
m=Models(diarize=False);out=R/'results/lexical_gss';out.mkdir(exist_ok=True)
for s in json.loads((R/'data/lexical_scenes.json').read_text()):
 p=out/f'{s["id"]}.json'
 if p.exists():continue
 x,sr=sf.read(s['audio'],dtype='float32',always_2d=True);streams={};cost=s['predicted_diar_seconds']
 for q in s['predicted_diar']:
  if q['end']-q['start']<.2:continue
  y,t=gss_extract(x,s['predicted_diar'],q['speaker'],q['start'],q['end']);rec=m.transcribe(y);cost+=t+rec['seconds'];streams.setdefault(q['speaker'],[]).append(dict(start=q['start'],text=rec['text']))
 p.write_text(json.dumps(dict(scene=s['id'],streams=streams,seconds=cost,model='DiariZen + GSS4 + Whisper turbo beam5'),indent=2));print('LEXICAL GSS',s['id'],flush=True)
