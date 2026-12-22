"""Snapshot committed outputs, tables, checkpoints and exact experiment inputs."""
from pathlib import Path
from hashlib import sha256
import json
out=Path('results/figure_data/obs4_risk')
def digest(f):
    with f.open('rb') as h:
        return sha256(h.read()).hexdigest()
paths=[Path('scripts/risk.sh'),Path('reports/risk_extension.md'),Path('v12/README.md')]
for v in ('v12','v13','v14'):
    root=Path(v)
    for pattern in ('**/*.py','**/*.sh','configs/*','results/**/*.csv','results/*.npz','results/*.json','ckpt/*.pt','logs/*.json','dsp/*.h','dsp/*.c','dsp/vectors.npz','dsp/result.json','**/parity.json','recheck/SHA256SUMS'):
        paths.extend(root.glob(pattern))
for key in ['v12/uma/ref_valid.npz','v12/uma/lexical_valid.npz','v12/css/SHA256SUMS','v12/forced/inputs.sha256','v12/holdout/inputs.sha256','v14/ov30/SHA256SUMS','v11/configs/fresh.json','v9/features.py','v9/live.py','v11/live.py','hardware/paced.py','models/nemo.py','models/phase.py','evaluation/score.py','models/spatial.py']:
    paths.append(Path(key))
paths.extend(out.glob('*.csv'))
with (out/'SHA256SUMS').open('w') as f:
    for p in sorted(set(paths)):
        if p.is_file():print(digest(p),p,sep='  ',file=f)
