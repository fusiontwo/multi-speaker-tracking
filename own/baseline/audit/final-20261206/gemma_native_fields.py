"""Compare the archived native encoder decisions with the trained answer for the same source intervals."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d))
from gemma_fields import parse
sys.path.insert(0,str(d.parents[1]/'recipes/phasecoder_llm_20261202'))
import pllm_common as C

def run():
    dest=d/'gemma-native-fields.json'
    if dest.exists():return
    start=time.monotonic()
    path=max((d/'gemma/matched-dev').glob('dev-*.json'))
    packet=json.loads(path.read_bytes())
    rows=[];groups={}
    for split in ('train','val'):
        scenes={s['id']:s for s in map(json.loads,(C.OUT/f'data/specs-{split}.jsonl').read_bytes().splitlines())}
        native=np.load(C.OUT/f'data/enc-{split}.npy',mmap_mode='r')
        index=json.loads((C.OUT/f'data/index-{split}.json').read_bytes())
        for r in packet['rows']:
            if r['split']!=split:continue
            sid=r['id']
            sc=scenes[sid]
            get=index[sid];k,o=get['K'],get['offset'];t=np.arange(k)*C.HOP
            ref=parse(r['answer'][0]);guess=parse(r['generation'][0]['text'])
            sources=[src for src in sc['sources'] if not src['dropped']]
            assert [s['start'] for s in sources]==sorted(s['start'] for s in sources)
            for slot,src in enumerate(sources,1):
                mask=(t>=src['start']) & (t+C.WIN<=min(src['start']+src['n'],sc['n_samples']))
                for other in sources:
                    if other is not src:
                        mask &= (t+C.WIN<=other['start'])|(t>=other['start']+other['n'])
                assert mask.any()
                preds=native[o:o+k][mask]
                for j,(field,absence) in enumerate([('azimuth_degrees',37),('distance_meters',12),('elevation_degrees',17)]):
                    def answer_label(v):
                        if v==absence:return None
                        if j==0:return C.snap_az(10*v-180)
                        if j==1:return int(C.DIST_DM[v])
                        return C.snap_el(90-(-90+v*(180./16)))
                    vals=[answer_label(int(v)) for v in preds[:,j]]
                    hist=Counter(vals)
                    modes=[v for v,n in hist.items() if n==max(hist.values())]
                    # Preserve ambiguity when several values tie for the most windows.
                    modal=modes[0] if len(modes)==1 else None
                    target=ref[(field,slot)];llm=guess.get((field,slot))
                    match=(len(modes)==1 and modal==target,llm==target)
                    cell=groups.setdefault(split+'/'+field,Counter())
                    cell['sources']+=1;cell['windows']+=len(vals);cell['native_target_windows']+=hist[target]
                    cell['ties']+=len(modes)>1;cell['native_%d_gemma_%d'%match]+=1
                    rows.append(dict(split=split,id=sid,slot=slot,field=field,target=target,gemma=llm,native_modes=modes,
                        windows=len(vals),native_target_windows=hist[target],absence=hist[None]))
    result=dict(step=packet['step'],native_original_direction_only=True,groups=groups,rows=rows,seconds=time.monotonic()-start,
        aggregation='most frequent released encoder decision over wholly contained nonoverlapping source windows, including absence; tie recorded explicitly; reference used only in scoring')
    dest.write_text(json.dumps(result,indent=1))
if __name__=='__main__':run()
