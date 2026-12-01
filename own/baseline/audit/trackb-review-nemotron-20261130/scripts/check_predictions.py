"""predictions.pt of each run: settings metadata, RTTM regeneration with the official converter, A/B comparison (read-only, CPU).

Usage: python -I check_predictions.py OUT.json RUN_DIR [RUN_DIR ...]
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import torch

from nemo.collections.asr.metrics.der import write_supervisions_to_rttm
from nemo.collections.asr.parts.utils.diarization_utils import convert_pred_mat_to_segments
from nemo.collections.asr.parts.utils.speaker_utils import audio_rttm_map

torch.set_num_threads(4)
out = {}
for run in map(Path, sys.argv[2:]):
    blob = torch.load(run / 'predictions.pt', map_location='cpu', weights_only=False)
    meta, preds = blob['metadata'], blob['predictions']
    cmd = json.loads((run / 'command.json').read_text())
    args = dict(a.split('=', 1) for a in cmd[2:])
    checks = {}
    for k in ('chunk_len', 'chunk_left_context', 'chunk_right_context', 'spkcache_len', 'spkcache_update_period', 'fifo_len'):
        checks[k] = [meta[k], args.get(k), int(meta[k]) == int(float(args[k]))]
    checks['precision'] = [meta['precision'], args['precision'], meta['precision'] == args['precision']]
    checks['model_path'] = [meta['model_path'], args['model_path'], Path(meta['model_path']).resolve() == Path(args['model_path']).resolve()]
    checks['manifest_path'] = [meta['manifest_path'], meta['manifest_path'] != args['dataset_manifest']]
    rmap = audio_rttm_map(str(run / 'audio.jsonl'))
    order = meta['recording_ids']
    assert sorted(order) == sorted(rmap), (order, list(rmap))
    ordered = {k: rmap[k] for k in order}
    hyps, _, _ = convert_pred_mat_to_segments(ordered, postprocessing_cfg=None, batch_preds_list=preds,
                                              unit_10ms_frame_count=int(meta['output_subsampling_factor']),
                                              bypass_postprocessing=True, out_rttm_dir=None)
    regen = {}
    for uid, sup in hyps:
        buf = io.StringIO()
        write_supervisions_to_rttm(sup, buf, recording_id=uid)
        stored = (run / 'rttm' / (uid + '.rttm')).read_text()
        regen[uid] = buf.getvalue() == stored
    pred_hash = {uid: hashlib.sha256(p.contiguous().float().numpy().tobytes()).hexdigest() for uid, p in zip(order, preds)}
    out[run.name] = dict(metadata={k: v for k, v in meta.items() if k not in ('recording_ids',)}, recording_order=order,
                         settings_check=checks, all_settings_match=all(v[-1] for k, v in checks.items() if k != 'manifest_path'),
                         rttm_regenerated_identical=sum(regen.values()), rttm_total=len(regen),
                         rttm_mismatch=[k for k, v in regen.items() if not v],
                         shapes={uid: list(p.shape) for uid, p in zip(order, preds)}, dtype=str(preds[0].dtype),
                         prediction_sha256=pred_hash)
    print(run.name, out[run.name]['all_settings_match'], out[run.name]['rttm_regenerated_identical'], len(regen), flush=True)
    del blob, preds
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=str) + '\n')
