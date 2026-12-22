"""Confirm token-order behavior on the first 128 synthetic dev scenes, all block 3."""
import json
from pathlib import Path

import numpy as np

from models.phase import PhaseCoder
from models.phase_order import stats

root=Path("results/raw")
model=PhaseCoder()
data=[]
end=3*3840
for i in range(8):
    with np.load(root/f"audio_dev_{i:04}.npz") as d:
        xyz=d["xyz"][:,::2]
        x=d["x"][:,end-4000:end,::2]
        outputs=[model(x,xyz,k)["az"].numpy() for k in (False, True)]
        # Evaluate only after both outputs are fixed.
        active=d["y"][:,48:72].sum(1)>=6
        az=d["az"][:,0]
        data.append((*outputs,active,az))
repeat,tile,active,az=[np.concatenate(d) for d in zip(*data)]
solo=active[:,0]&~active[:,1]
report={}
for name,p in (("repeat",repeat),("tile",tile)):
    report[name]=dict(signed=stats(p[solo],az[solo],10,-180),colab=stats(p[solo],az[solo]))
print(report)
np.savez(root/"phase_dev_order.npz",repeat=repeat,tile=tile,active=active,az=az)
(root/"phase_dev_order.json").write_text(json.dumps(report,indent=2)+"\n")
