"""Trace AMI speaker-count errors from retained raw-run probabilities to RTTM tracks."""
import hashlib
import io
import json
from pathlib import Path
import subprocess

import torch
from pyannote.core import Segment, Timeline
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
counts = json.loads((base / 'evidence/inputs/nemo-speaker-counting.json').read_text())
output = {}
for latency in ('30.4', '1.04', '0.64', '0.32'):
    for mode in ('sdm', 'ihm'):
        name = 'nemo-sdm-tiled' if (mode, latency) == ('sdm', '30.4') else f'nemo-{mode}-{latency}'
        folder = root / 'outputs' / name
        manifest = {Path(row['audio_filepath']).stem:row for row in
                    map(json.loads, (folder/'audio.jsonl').read_text().splitlines())}
        assert len(manifest) == 16
        packed = folder/'predictions.pt.zst'
        receipt = json.loads((folder/'predictions.pt.sha256.json').read_text())
        assert hashlib.sha256(packed.read_bytes()).hexdigest() == receipt['compressed_sha256']
        raw = subprocess.check_output(['zstd', '-dqc', '--', packed])
        assert hashlib.sha256(raw).hexdigest() == receipt['original_sha256']
        predictions = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
        del raw
        ids = predictions['metadata']['recording_ids']
        assert set(ids) == manifest.keys() and len(ids) == len(predictions['predictions'])
        by_id = dict(zip(ids, predictions['predictions'], strict=True))
        rows = []
        for verified in counts[name]['recordings']:
            uid = verified['uid']
            h = folder/'rttm'/(uid+'.rttm')
            assert hashlib.sha256(h.read_bytes()).hexdigest() == verified['raw_hyp_sha256']
            meta = manifest[uid]
            ref_file = Path(meta['rttm_filepath'])
            hyp, ref = load_rttm(h)[uid], load_rttm(ref_file)[uid]
            assert len(ref.labels()) == verified['reference'] and len(hyp.labels()) == verified['prediction']
            if len(hyp.labels()) == len(ref.labels()):
                continue
            uem = Timeline([Segment(meta['offset'], meta['offset'] + meta['duration'])])
            mapping = DiarizationErrorRate().optimal_mapping(ref, hyp, uem=uem)
            unmatched = []
            for label in sorted(set(hyp.labels()) - mapping.keys()):
                trace = by_id[uid].squeeze(0)[:, int(label.removeprefix('speaker_'))].float()
                assert trace.ndim == 1 and torch.all((trace >= 0) & (trace <= 1))
                timeline = hyp.label_timeline(label).support()
                unmatched.append(dict(label=label, duration_s=timeline.duration(), segment_count=len(timeline),
                                      first_start_s=timeline[0].start, last_end_s=timeline[-1].end,
                                      peak_probability=float(trace.max()), frames_above_0_5=int((trace > .5).sum())))
            rows.append(dict(uid=uid, reference_count=len(ref.labels()), predicted_count=len(hyp.labels()),
                             hypothesis_sha256=verified['raw_hyp_sha256'],
                             reference_sha256=hashlib.sha256(ref_file.read_bytes()).hexdigest(),
                             optimal_hyp_to_ref=mapping, unmatched=unmatched))
        output[name] = dict(all_meetings=len(ids), frame_s=predictions['metadata']['output_subsampling_factor']/100,
                            posteriors_sha256=receipt['original_sha256'], count_errors=rows)
        print(name, [(r['uid'], len(r['unmatched'])) for r in rows], flush=True)
(base/'evidence/inputs/nemo-ami-unmatched-tracks.json').write_text(json.dumps(output, indent=2)+'\n')
