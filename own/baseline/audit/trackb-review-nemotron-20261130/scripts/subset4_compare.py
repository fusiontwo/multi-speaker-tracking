"""Bitwise comparison of the subset-4 card-value (36000) and 3000 prediction tensors (read-only, CPU)."""
import json, sys, torch
from pathlib import Path
O = Path('/home/yereum/speech-official-XyMSS1/outputs')
a = torch.load(O/'nemo-official-cu13-sdm-30.4-literal-subset4/predictions.pt', map_location='cpu', weights_only=False)
b = torch.load(O/'nemo-official-cu13-sdm-30.4-repeat-subset4/predictions.pt', map_location='cpu', weights_only=False)
ma, mb = a['metadata'], b['metadata']
res = dict(order_a=ma['recording_ids'], order_b=mb['recording_ids'],
           metadata_diff={k: [ma.get(k), mb.get(k)] for k in set(ma) | set(mb) if ma.get(k) != mb.get(k)})
res['per_session'] = {}
for uid, pa, pb in zip(ma['recording_ids'], a['predictions'], b['predictions']):
    res['per_session'][uid] = dict(shape_a=list(pa.shape), shape_b=list(pb.shape), bitwise=bool(torch.equal(pa, pb)))
durs = {json.loads(l)['audio_filepath'].split('/')[-1]: json.loads(l)['duration'] for l in (O/'nemo-official-cu13-sdm-30.4-repeat-subset4/audio.jsonl').read_text().splitlines()}
total = len(durs) * max(durs.values())
res['batch_total_dur_s'] = total
res['split_at_3000'] = 3000 < total
res['split_at_36000'] = 36000 < total
print(json.dumps(res, indent=1))
