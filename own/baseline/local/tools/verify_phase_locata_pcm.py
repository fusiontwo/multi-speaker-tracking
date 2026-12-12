"""Check every LOCATA waveform before carrying fresh first-run posteriors into the corrected angle scorer."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import wavfile

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
out=root/'outputs'
first=out/'phase-locata-release-layout'
pilot=out/'phase-locata-fractional-pilot'
target=out/'phase-locata-fractional'
rows=json.loads((first/'recordings.json').read_text())
sample=json.loads((pilot/'recordings.json').read_text())[0]
assert len(rows)==len({v['source'] for v in rows})==31
assert rows[0]['sha256']==sample['sha256'] and sample['fractional_pcm']
assert json.loads((first/'layout.json').read_text())==json.loads((pilot/'layout.json').read_text())
target.mkdir(exist_ok=True)
confirmed=[]
for row in rows:
    src=root/'data/locata'/row['source']
    assert hashlib.sha256(src.read_bytes()).hexdigest()==row['input_sha256']
    sr,pcm=wavfile.read(src,mmap=True)
    assert pcm.dtype.kind=='f' and pcm.shape[1]==12 and sr==48000
    # Both frontend branches cast IEEE floating-point samples to float32, with no scaling.
    audio=np.asarray(pcm[:,:8],dtype='<f4')
    assert np.isfinite(audio).all() and np.max(np.abs(audio))<=1.
    pred=first/row['output']
    assert hashlib.sha256(pred.read_bytes()).hexdigest()==row['sha256']
    dest=target/row['output']
    if not dest.exists():
        os.link(pred,dest)
    assert os.path.samefile(pred,dest)
    confirmed.append(dict(row,source_dtype=str(pcm.dtype),analysis_input_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
                          source_raw_inference=str(first),fractional_pcm=True))
(target/'recordings.json').write_text(json.dumps(confirmed,indent=2)+'\n')
(target/'layout.json').write_bytes((first/'layout.json').read_bytes())
(target/'runtime.json').write_text(json.dumps(dict(decodes=31,original=str(first),new_raw_pilot=str(pilot),
        original_records_sha256=hashlib.sha256((first/'recordings.json').read_bytes()).hexdigest(),
        statement='All 31 official waveforms are IEEE floating point. The source, model and analysis input are unchanged by the PCM conversion fix.'),indent=2)+'\n')
print(len(confirmed),'original raw inferences verified',flush=True)
