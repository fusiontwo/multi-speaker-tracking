"""Test the published microphone broadcast on the same raw benchmark pilot as the layout correction."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
repo=root/'src/phasecoder'
fixed=repo/'phasecoder_jax/phasecoder_model.py'
out=root/'outputs/phase-release-layout-pilot'
subprocess.run([sys.executable,str(base/'recipes/phasecoder_release_layout.py'),'locata',str(out),'--pilot'],check=True)
layout=json.loads((out/'layout.json').read_text())
before=json.loads((out/'recordings.json').read_text())[0]
after=next(r for r in json.loads((root/'outputs/phase-locata/recordings.json').read_text()) if r['source']==before['source'])
assert before['input_sha256']==after['input_sha256']
b=np.load(out/before['output'])['azimuth']
a=np.load(root/'outputs/phase-locata'/after['output'])['azimuth']
report=dict(input_sha256=before['input_sha256'],frames=len(a),source=before['source'],
            upstream_broadcast_sha256=layout['model_sha256'],fixed_source_sha256=hashlib.sha256(fixed.read_bytes()).hexdigest(),
            same_top_class=int((a.argmax(1)==b.argmax(1)).sum()),original_no_source=int((b.argmax(1)==37).sum()),
            corrected_no_source=int((a.argmax(1)==37).sum()),max_abs_probability_difference=float(abs(a-b).max()))
(base/'evidence/inputs/phase-real-geometry.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
