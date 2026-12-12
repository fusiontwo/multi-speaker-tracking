"""Measure waveform response and physical source ranking on retained, identical mixtures."""
import hashlib
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    checks=json.loads((HERE/'independent.json').read_bytes())['checks']
    rows={}; groups={}
    for model,levels in [('85.pt',[0]),('hold3',[0]),('corrected',[-9,0,9])]:
        for level in levels:
            group=[]
            for i in range(16):
                name=f'{model}-{i:02d}-{level}'
                record=json.loads((HERE/(name+'.json')).read_bytes())
                pair=[]
                for j,v in enumerate(record['cues']):
                    pred=np.load(HERE/(name+f'-{j}.npy'),allow_pickle=False)
                    assert hashlib.sha256(pred.tobytes()).hexdigest()==v['sha']
                    pair.append(pred.astype('float64').reshape(-1))
                a,b=pair
                s=record['cues']
                margins=[p['si_snr'][1]-p['si_snr'][0] for p in s]
                assert np.linalg.norm(a-a)==0 and margins[0]-margins[0]==0
                scale=(np.linalg.norm(a)+np.linalg.norm(b))/2
                assert scale>0
                row=dict(realized_level_db=level,id=i,source1_minus_source0_db=margins,
                   requested_margin_shift_db=margins[1]-margins[0],relative_wave_l2=float(np.linalg.norm(a-b)/scale),
                   joint=bool(margins[0]<0<margins[1]),identical=bool(np.array_equal(a,b)))
                rows[name]=row;group.append(row)
            key=f'{model}/all/{level}'
            assert sum(r['joint'] for r in group)==checks[key]['joint']
            groups[key]=dict(n=16,joint=checks[key]['joint'],unchanged_outputs=sum(r['identical'] for r in group),
                physical_positive_shift=sum(r['requested_margin_shift_db']>0 for r in group),
                median_shift_db=float(np.median([r['requested_margin_shift_db'] for r in group])),
                median_relative_wave_l2=float(np.median([r['relative_wave_l2'] for r in group])))
    p=HERE/'margins.pending';p.write_text(json.dumps(dict(groups=groups,scenes=rows),indent=1)+'\n');p.replace(HERE/'margins.json')
    print(groups)
if __name__=='__main__':main()
