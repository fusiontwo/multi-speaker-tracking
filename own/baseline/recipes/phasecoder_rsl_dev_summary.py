"""Summarize all retained PhaseCoder development posteriors and report source coverage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument('run', type=Path)
parser.add_argument('--pilot', action='store_true')
parser.add_argument('--appendix-grid', action='store_true')
args = parser.parse_args()
coverage = json.loads((args.run / 'recordings.json').read_text())
assert coverage['pilot'] == args.pilot and coverage['archive_verified'] == (not args.pilot)
assert coverage['source_speech_members'] == coverage['recordings'] + len(coverage['missing_four_channel_inputs'])
angles = np.linspace(-180,180,37) if args.appendix_grid else np.linspace(0,360,37,endpoint=False)
counts = np.zeros((4, 4), dtype=np.int64)
errors = np.zeros((4, 2), dtype=np.float64)
angle_counts = Counter()
total_frames = 0
database = (args.run / 'probabilities.sqlite3').resolve()
with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as db:
    for member, n, angle, sha, packed, vad in db.execute(
            'SELECT member, frames, azimuth, probability_sha, probabilities, webrtc_center_masks '
            'FROM recordings ORDER BY member'):
        assert angle == int(Path(member).stem.split('_')[2])
        raw = zlib.decompress(packed)
        assert hashlib.sha256(raw).hexdigest() == sha
        probs = np.frombuffer(raw, dtype='<f4').reshape(n, 38)
        assert np.isfinite(probs).all()
        masks = np.unpackbits(np.frombuffer(vad, dtype='uint8').reshape(4, -1), axis=1, count=n).astype(bool)
        detected = probs.argmax(axis=1) != 37
        nominal = angles[probs[:, :37].argmax(axis=1)]
        error = abs((nominal - angle + 180) % 360 - 180)
        for mode, active in enumerate(masks):
            found = active & detected
            counts[mode] += [active.sum(), found.sum(), (found & (error <= 10)).sum(),
                             (active & (error <= 10)).sum()]
            errors[mode] += [error[found].sum(), error[active].sum()]
        total_frames += n
        angle_counts[angle] += 1
assert total_frames == coverage['frames'] and sum(angle_counts.values()) == coverage['recordings']
summary = []
for mode, ((active, found, correct, conditional_correct), (found_error, active_error)) in enumerate(zip(counts, errors)):
    summary.append(dict(mode=mode, speech_frames=int(active), detected_speech_frames=int(found),
                        accuracy_including_no_source_percent=100*correct/active if active else None,
                        MAE_on_detected_frames_deg=found_error/found if found else None,
                        direction_given_speech_accuracy_percent=100*conditional_correct/active if active else None,
                        direction_given_speech_MAE_deg=active_error/active if active else None))
report = dict(pilot=args.pilot, recordings=coverage['recordings'], frames=total_frames,angle_bins_degrees=angles.tolist(),
              source_speech_members=coverage['source_speech_members'], unavailable=len(coverage['missing_four_channel_inputs']),
              orientation=json.loads((args.run / 'array-geometry.json').read_text())['frame'],
              recorded_azimuth_histogram=dict(sorted(angle_counts.items())), modes=summary,
              protocol='Non-overlapping 250 ms windows. Exact paper roster and speech masks unverified.')
with database.open('rb') as stream:
    report['database_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
(args.run / 'webrtc-diagnostic.json').write_text(json.dumps(report, indent=2) + '\n')
print(report['recordings'], total_frames, summary)
