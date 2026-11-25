"""Trace PhaseCoder on labeled speech, known microphones and sample-level VAD from GI-DOAEnet."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from phasecoder_jax import checkpoint_utils, phasecoder_model
from phasecoder_frames import azimuth_probabilities

parser = argparse.ArgumentParser()
parser.add_argument('output',type=Path)
args = parser.parse_args()
base = Path(__file__).resolve().parents[1]
source = (base/'.artifacts/data/phase-gi-controls').resolve()
spec = json.loads((source/'manifest.json').read_text())
args.output.mkdir(parents=True,exist_ok=False)
model = checkpoint_utils.load_model()
records = []
bins = np.linspace(0,360,37,endpoint=False)
for item in spec['items']:
    path = source/item['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    with np.load(path) as arrays:
        audio = arrays['input_audio'].T
        geometry = phasecoder_model.arbitrary_mic_geometry_embeddings(arrays['mic_coordinate'])
        # Retain only windows with unambiguous author labels in the scalar error summary.
        # The archive also contains probabilities and VAD fractions for every 250 ms window.
        fractions = arrays['vad'].reshape(2,-1,4000).mean(axis=-1).T
        labels = arrays['spherical_position'][:,0]
    probs = azimuth_probabilities(model,geometry,audio,16000)
    assert probs.shape==(16,38)
    out = args.output/path.name
    np.savez_compressed(out,azimuth=probs,source_vad_fraction=fractions,source_azimuth=labels)
    windows = []
    for j,(vad,prob) in enumerate(zip(fractions,probs)):
        active = np.flatnonzero(vad>0)
        if len(active)!=1 or vad[active[0]]!=1:
            continue
        target = float(labels[active[0]])
        direction = int(prob[:-1].argmax())
        windows.append(dict(window=j,target_deg=target,no_source=bool(prob.argmax()==37),
                            conditional_predicted_deg=float(bins[direction]),
                            conditional_error_deg=float(abs((bins[direction]-target+180)%360-180))))
    records.append(dict(source=item,every_window_output_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                        windows=16,exclusively_one_speaker_for_entire_window=windows))
result = dict(input_commit=spec['commit'],sample_rate=16000,model_source_sha256=hashlib.sha256(Path(phasecoder_model.__file__).read_bytes()).hexdigest(),
              records=records)
(args.output/'recordings.json').write_text(json.dumps(result,indent=2)+'\n')
print([(len(r['exclusively_one_speaker_for_entire_window']),r['windows']) for r in records],flush=True)
