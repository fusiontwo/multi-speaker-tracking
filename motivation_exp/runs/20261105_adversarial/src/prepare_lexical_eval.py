"""Boundary-clean common waveform windows for alignment-free cpWER comparison."""
import json
from pathlib import Path
import soundfile as sf
R=Path(__file__).resolve().parents[1];out=R/'data/lexical';out.mkdir(exist_ok=True);scenes=[]
for s in json.loads((R/'data/scenes.json').read_text()):
 b=json.loads((R/f'results/baselines/{s["id"]}_strong.json').read_text());ex=b['lexical_excluded_intervals'];lo=max([z for a,z in ex if a==0]+[0]);hi=min([a for a,z in ex if z==s['duration']]+[s['duration']]);assert all(a==0 or z==s['duration'] for a,z in ex)
 x,sr=sf.read(s['audio']);x=x[round(lo*sr):round(hi*sr)];p=out/f'{s["id"]}.wav';sf.write(p,x,sr,subtype='PCM_32')
 refs=[dict(u,start=u['start']-lo,end=u['end']-lo) for u in s['segments'] if u['start']>=lo and u['end']<=hi];diar=[dict(q,start=max(lo,q['start'])-lo,end=min(hi,q['end'])-lo) for q in b['diar'] if q['end']>lo and q['start']<hi]
 scenes.append(dict(id=s['id'],audio=str(p),duration=len(x)/sr,original_crop=[lo,hi],references=refs,predicted_diar=diar,predicted_diar_seconds=b['diar_seconds']))
(R/'data/lexical_scenes.json').write_text(json.dumps(scenes,indent=2));(R/'experiments/lexical_eval_protocol.json').write_text(json.dumps(dict(reason='DiCoW native attention word alignments failed range/order/segment containment checks. Avoid inventing word timing: use common boundary-clean waveforms and alignment-free cpWER.',selection='Same already-defined lexical UEM connected interior for all systems; no method performance used to choose boundaries.',reference_count=sum(len(s['references']) for s in scenes),activity='Original frozen DiariZen prediction clipped to new dataset window for all methods. No per-reference timing/speaker supplied to decoder.',metrics='cpWER only; no DiCoW utterance-miss claims from invalid word alignment.',status='protocol amendment before new decoding'),indent=2))
print('lexical references',sum(len(s['references']) for s in scenes))
