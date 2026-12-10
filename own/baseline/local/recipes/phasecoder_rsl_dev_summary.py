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
counts = np.zeros((2, 4, 4), dtype=np.int64)
errors = np.zeros((2, 4, 2), dtype=np.float64)
group_frames = [0, 0]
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
        assert 0 <= angle < 360 and angle % 5 == 0
        group = (angle % 10) // 5
        group_frames[group] += n
        for mode, active in enumerate(masks):
            found = active & detected
            counts[group, mode] += [active.sum(), found.sum(), (found & (error <= 10)).sum(),
                             (active & (error <= 10)).sum()]
            errors[group, mode] += [error[found].sum(), error[active].sum()]
        total_frames += n
        angle_counts[angle] += 1
assert total_frames == coverage['frames'] and sum(angle_counts.values()) == coverage['recordings']
def mode_summary(counts, errors):
    summary = []
    for mode, ((active, found, correct, conditional_correct), (found_error, active_error)) in enumerate(zip(counts, errors)):
        summary.append(dict(mode=mode, speech_frames=int(active), detected_speech_frames=int(found),
                            accuracy_including_no_source_percent=100*correct/active if active else None,
                            MAE_on_detected_frames_deg=found_error/found if found else None,
                            direction_given_speech_accuracy_percent=100*conditional_correct/active if active else None,
                            direction_given_speech_MAE_deg=active_error/active if active else None))
    return summary


summary = mode_summary(counts.sum(axis=0), errors.sum(axis=0))
report = dict(pilot=args.pilot, recordings=coverage['recordings'], frames=total_frames,angle_bins_degrees=angles.tolist(),
              source_speech_members=coverage['source_speech_members'], unavailable=len(coverage['missing_four_channel_inputs']),
              orientation=json.loads((args.run / 'array-geometry.json').read_text())['frame'],
              recorded_azimuth_histogram=dict(sorted(angle_counts.items())), modes=summary,
              protocol='Non-overlapping 250 ms windows. Exact paper roster and speech masks unverified.')
report['source_angle_groups'] = {}
for group, name in enumerate(('paper_10_degree_positions', 'intermediate_5_degree_positions')):
    recordings = sum(n for angle, n in angle_counts.items() if (angle % 10) // 5 == group)
    report['source_angle_groups'][name] = dict(recordings=recordings, frames=group_frames[group],
                                              modes=mode_summary(counts[group], errors[group]))
assert sum(group_frames) == total_frames
with database.open('rb') as stream:
    report['database_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
(args.run / 'webrtc-diagnostic.json').write_text(json.dumps(report, indent=2) + '\n')
base = Path(__file__).resolve().parents[1]
if args.appendix_grid and not args.pilot and args.run.resolve()==(base/'.artifacts/outputs/phase-rsl-dev-fractional').resolve():
    assert coverage['archive_verified'] and json.loads((args.run/'configuration.json').read_text())['fractional_pcm']
    target = base/'evidence/inputs/phase-rsl-dev-appendix-directions.json'
    pending = target.with_suffix('.pending')
    pending.write_text(json.dumps(report,indent=2)+'\n')
    pending.replace(target)
print(report['recordings'], total_frames, summary)
