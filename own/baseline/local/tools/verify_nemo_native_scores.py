"""Compare native in-memory NeMo scoring with the full-precision export from the same raw run."""
import argparse
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import torch
from nemo.collections.asr.metrics.der import score_labels
from nemo.collections.asr.parts.utils.diarization_utils import convert_pred_mat_to_segments
from nemo.collections.asr.parts.utils.speaker_utils import audio_rttm_map
from nemo.collections.asr.parts.utils.vad_utils import PostProcessingParams
from nemo_postprocessing_mode import logged_bypass

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('run')
parser.add_argument('output', type=Path)
args = parser.parse_args()
folder = root/'outputs'/args.run
manifest = folder/'audio.jsonl'
compressed = folder/'predictions.pt.zst'
if compressed.is_file():
    checksum = json.loads((folder/'predictions.pt.sha256.json').read_text())
    assert hashlib.sha256(compressed.read_bytes()).hexdigest()==checksum['compressed_sha256']
    data = subprocess.check_output(['zstd','-dqc','--',compressed])
    assert hashlib.sha256(data).hexdigest()==checksum['original_sha256']
else:
    data = (folder/'predictions.pt').read_bytes()
source_hash = hashlib.sha256(data).hexdigest()
predictions = torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
del data
metadata = predictions['metadata']
assert Path(metadata['manifest_path'])==manifest
mapping = audio_rttm_map(str(manifest))
ordered = {key:mapping[key] for key in metadata['recording_ids']}
assert ordered.keys()==mapping.keys() and len(ordered)==len(predictions['predictions'])
raw_log = (root/'logs'/(args.run+'.log')).read_bytes()
logs = raw_log.decode()
assert 'No saved prediction tensors found' in logs
assert "'onset': 0.5, 'offset': 0.5, 'pad_onset': 0.0, 'pad_offset': 0.0, 'min_duration_on': 0.0, 'min_duration_off': 0.0" in logs
hyps,refs,uems = convert_pred_mat_to_segments(ordered,PostProcessingParams(),predictions['predictions'],
    unit_10ms_frame_count=metadata['output_subsampling_factor'],bypass_postprocessing=logged_bypass(logs))
metric,_,(der,confusion,fa,miss) = score_labels(ordered,refs,hyps,uems,collar=0,ignore_overlap=False)
native = dict(DER_percent=100*der,confusion_percent=100*confusion,false_alarm_percent=100*fa,miss_percent=100*miss)
export = json.loads((folder/'score.json').read_text())
evaluation = f'Evaluating the model on the {len(ordered)} audio segments...'
assert evaluation in logs
printed = float(re.search(r'\| DER: ([0-9.]+) \| Spk\. Count Acc\.',logs.split(evaluation,1)[1])[1])
assert abs(100*printed-native['DER_percent']) <= .00500001
result = dict(run=args.run,predictions_sha256=source_hash,recordings=len(ordered),
    raw_inference_log_sha256=hashlib.sha256(raw_log).hexdigest(),official_logged_DER_percent=100*printed,
    native=native,rttm_export={key:export[key] for key in native},differences_pp={key:native[key]-export[key] for key in native})
args.output.write_text(json.dumps(result,indent=2)+'\n')
print(result,flush=True)
