"""Recover the lost sampler cursor, checking both streams against the retained end cursor."""
from pathlib import Path
import json
import sys
import numpy as np
import soundfile as sf

d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parents[1]/'recipes'))
import phasecoder_1p5m_retrain_20261202 as R
old=d.parent/'followup-20261205'
read=lambda p:json.loads(p.read_bytes())
out=d/'phase'
out.mkdir(exist_ok=True)
start=read(old/'phase-curriculum/cursor.json')['inputs']
end=read(old/'phase-transfer/cursor.json')['streams']
src,geo=np.random.default_rng(),np.random.default_rng()
src.bit_generator.state=start['source']
geo.bit_generator.state=start['geometry']
sizes=[sf.info(str(p)).frames for p in R.train_pool_files(9,900)]
sizes=[n for n in sizes if n>=R.FRAME][:600]
recovered=None
for step in range(36000):
    if step<12000:
        geo.uniform(0,2*np.pi,128)
    else:
        geo.uniform(.07,.18,128)
        geo.normal(size=(128,4,3))
        geo.uniform(0,1,(128,4,1))
    src.uniform(-180,180,128)
    src.uniform(1,3,128)
    for i in range(128):
        n=sizes[src.integers(len(sizes))]
        src.integers(0,n-R.FRAME+1)
    if step==11999:
        recovered=dict(source=src.bit_generator.state,geometry=geo.bit_generator.state)
assert src.bit_generator.state==end['source'] and geo.bit_generator.state==end['geometry']
R.write_json(out/'transition-streams.json',recovered)
R.write_json(out/'stream-cursor-proof.json',dict(previous_step=86656,recovered_step=98656,reference_step=122656,
    independently_reconstructed_both_terminal_cursors=True,optimizer_updates_performed=0,pool_size=len(sizes)))
