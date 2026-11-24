"""Apply the pre-existing LOCATA PhaseCoder transfer decoder to moving talkers."""

import argparse
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from baselines.phasecoder.extractor import PhaseCoderExtractor
from evaluation.locata import load_recording
from evaluation.phasecoder_transfer import common_gain, score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = PhaseCoderExtractor()
    with zipfile.ZipFile(args.zip) as z:
        members = [
            m
            for m in z.namelist()
            if m.endswith("/benchmark2/audio_array_benchmark2.wav")
            and m.split("/")[1]
            in ("task1", "task2", "task3", "task4", "task5", "task6")
        ]
        for m in sorted(members):
            folder = Path(m).parent
            with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
                for name in z.namelist():
                    f = Path(name)
                    if f.parent != folder or not (
                        f.name.startswith(
                            ("position_", "VAD_benchmark2", "audio_array_")
                        )
                    ):
                        continue
                    with z.open(name) as src, (Path(tmp) / f.name).open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                windows, xyz, records, meta = load_recording(
                    Path(tmp), list(range(8)), track_array_pose=True
                )
                gain, peak = common_gain(windows, 0.9)
                # Both arrays use the same measured 8-mic centroid for scoring and the same gain.
                results = {}
                for n in (4, 8):
                    start = time.perf_counter()
                    audio = (gain * windows[:, :, :n]).reshape(-1, n)
                    pred = model.extract(audio, 16000, xyz[:n], batch_size=8)
                    bins = np.argmax(pred["azimuth"], axis=1)
                    rows = [
                        score(dict(r, azimuth_bin=int(k)))
                        for r, k in zip(records, bins, strict=True)
                    ]
                    results[n] = dict(
                        seconds=time.perf_counter() - start,
                        frames=[
                            dict(
                                frame=r["frame"],
                                active=r["active_source_count"],
                                correct=r["correct_at_10"],
                                bin=r["azimuth_bin"],
                                error=r["nearest_error_degrees"],
                            )
                            for r in rows
                        ],
                    )
                dest = args.out / (folder.parts[1] + "_" + folder.parts[2] + ".json")
                dest.write_text(
                    json.dumps(
                        dict(
                            source=m,
                            geometry=xyz.tolist(),
                            gain=gain,
                            meta=meta,
                            profiles=results,
                        )
                    )
                )
                print(dest.name, flush=True)


if __name__ == "__main__":
    main()
