"""Re-examine old USBFS captures with no measured spatial response or timing gate."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal
from independent_sequence_analysis import detect

R=Path(__file__).resolve().parents[1]
out=Path(__file__).resolve().parent
bank=np.load(R/'data/usbfs_pair/probes.npz')
rng=np.random.default_rng(5101107)
sos=signal.butter(4,[700,4500],fs=16000,btype='bandpass',output='sos')
decoys=[[signal.sosfilt(sos,rng.normal(size=1920))*signal.windows.tukey(1920,.2)
         for _ in range(4)] for _ in range(8)]
rows=[]
for label in ['usbfs_pair','usbfs_pair_reverse','usbfs_pair_reverse_submit','usbfs_native_after_lower_rates']:
    run=json.loads((R/'results'/label/'run.json').read_text())
    x,sr=sf.read(run['raw'],dtype='float32')
    ds={str(d):detect(x,[bank[f'd{d}_{k}'] for k in range(4)],sr) for d in [0,1]}
    negatives=[detect(x,d,sr) for d in decoys]
    row=dict(label=label,devices=ds,maximum_decoy_score=max(d['score'] for d in negatives),decoys=negatives)
    print(label,{d:round(v['score'],3) for d,v in ds.items()},row['maximum_decoy_score'],flush=True)
    rows.append(row)
(out/'usbfs_acoustics_without_ir.json').write_text(json.dumps(dict(rows=rows,
    limitation='Same UMA recordings; detector implementation and assumptions differ, physical sensor remains shared.'),indent=2))
