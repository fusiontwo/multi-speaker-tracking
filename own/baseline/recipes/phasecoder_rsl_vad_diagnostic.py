"""Report nominal-angle diagnostics at each WebRTC operating mode on the fresh 80-file run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from phasecoder_rsl_vad import masks, root

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--appendix-grid", action="store_true")
args = parser.parse_args()
rows = json.loads((args.run / "recordings.json").read_text())
assert len(rows) == len({r["file"] for r in rows}) == (1 if args.pilot else 80)
bins = np.linspace(-180,180,37) if args.appendix_grid else np.linspace(0,360,37,endpoint=False)
results = []
totals = np.zeros((4, 4), dtype=float)
for row in rows:
    audio = root / "data/rsl2019-origin" / row["file"]
    output = args.run / row["output"]
    assert hashlib.sha256(audio.read_bytes()).hexdigest() == row["raw_sha256"]
    assert hashlib.sha256(output.read_bytes()).hexdigest() == row["sha256"]
    rate, pcm = wavfile.read(audio)
    pred = np.load(output)["azimuth"].argmax(axis=1)
    active = masks(pcm[:, 1:5], rate, len(pred))
    angle = int(audio.stem.split("_")[2])
    for mode, label in enumerate(active):
        det = label & (pred < 37)
        errors = np.abs((bins[pred[det]] - angle + 180) % 360 - 180)
        counts = [int(label.sum()), int(det.sum()), int((errors <= 10).sum()), float(errors.sum())]
        totals[mode] += counts
        results.append(dict(file=audio.name, mode=mode, active=counts[0], detected=counts[1],
                            within10=counts[2], abs_error_sum=counts[3],
                            mask_sha256=hashlib.sha256(np.packbits(label).tobytes()).hexdigest()))
summary = []
for mode, (n, d, correct, err) in enumerate(totals):
    summary.append(dict(mode=mode, active=int(n), detected=int(d), within10=int(correct),
                        detected_nominal_MAE=err/d if d else None,
                        all_active_nominal_Acc10_percent=100*correct/n if n else None))
geometry_path=args.run/"array-geometry.json"
frame=json.loads(geometry_path.read_text())["frame"] if geometry_path.exists() else "ODAS board axes"
report = dict(recordings=len(rows), angle_bins_degrees=bins.tolist(), source_channel=1, webrtc_ms=10, sample="center of each 250 ms window",
              input_geometry=frame, ground_truth="RSL filename angle. Exact paper VAD settings unverified.",
              wheel_sha256=json.loads((Path(__file__).resolve().parents[1]/"locks/rsl-vad-wheel.json").read_text())["sha256"],
              summary=summary, records=results)
(args.run / "webrtc-diagnostic.json").write_text(json.dumps(report, indent=2) + "\n")
print(summary)
