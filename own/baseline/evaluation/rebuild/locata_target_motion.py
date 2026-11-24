"""Measure moving-target versus competing-speaker attenuation with the released SPATEX."""

import argparse
import json
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time
import zipfile

import numpy as np
from scipy.signal import resample_poly
import torch
from baselines.spatex.run import UPSTREAM
from evaluation.locata import angular_error, load_recording

sys.path.insert(0, str(UPSTREAM))
from pact.inference import extract, load_model


def measure(model, waves, xyz, records):
    # Resample the complete channel streams before slicing. Skip the last partial block.
    wave = resample_poly(waves.reshape(-1, 8), 1, 2, axis=0).astype("float32")
    geometry = torch.tensor(xyz - xyz.mean(0), dtype=torch.float32)[None]
    tracks = [s["speaker"] for s in records[0]["sources"]]
    rows = []
    for start in range(0, len(records) - 7, 8):
        block = records[start : start + 8]
        samples = wave[start * 2000 : (start + 8) * 2000]
        tensor = torch.from_numpy(samples.T.copy())[None]
        for i, speaker in enumerate(tracks):
            source = lambda f: records[f]["sources"][i]["azimuth_degrees"]
            # The fourth frame center is 0.875 seconds into a two-second excerpt.
            bearings = dict(
                current=source(start + 3),
                lag4=source(max(0, start + 3 - 16)),
                initial=source(0),
            )
            gain = {}
            for name, bearing in bearings.items():
                # LOCATA EE azimuth is +x towards +y; SPATEX's public interface is +y towards +x.
                est = (
                    extract(model, tensor, geometry, (90 - bearing) % 360)[0, 0]
                    .cpu()
                    .numpy()
                    .reshape(8, 2000)
                )
                gain[name] = np.mean(est.astype(float) ** 2, axis=1).tolist()
            base = np.mean(samples[:, 0].astype(float).reshape(8, 2000) ** 2, axis=1)
            for j, frame in enumerate(block):
                fractions = [s["activity_fraction"] for s in frame["sources"]]
                if (
                    fractions[i] >= 0.9
                    and max(v for k, v in enumerate(fractions) if k != i) <= 0.1
                ):
                    role = "target"
                elif (
                    fractions[i] <= 0.1
                    and max(v for k, v in enumerate(fractions) if k != i) >= 0.9
                ):
                    role = "competitor"
                else:
                    continue
                rows.append(
                    dict(
                        speaker=speaker,
                        start=frame["start"],
                        role=role,
                        mix=float(base[j]),
                        power={k: v[j] for k, v in gain.items()},
                        lag_error_deg=float(
                            angular_error(bearings["lag4"], bearings["current"])
                        ),
                        initial_error_deg=float(
                            angular_error(bearings["initial"], bearings["current"])
                        ),
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    model = load_model(
        UPSTREAM / "configs/spatex_variable.json",
        UPSTREAM / "checkpoints/spatex_variable.pt",
        a.device,
    )
    with zipfile.ZipFile(a.archive) as z:
        members = [
            n
            for n in z.namelist()
            if n.endswith("/benchmark2/audio_array_benchmark2.wav")
            and Path(n).parts[1] in ("task2", "task4", "task6")
        ]
        if len(members) != 8:
            raise ValueError(
                "Expected all 8 published multi-source benchmark2 recordings"
            )
        for n in sorted(members):
            folder = Path(n).parent
            dest = a.output / (folder.parts[1] + "_" + folder.parts[2] + ".json")
            if dest.exists():
                continue
            with tempfile.TemporaryDirectory() as tmp:
                for m in z.namelist():
                    f = Path(m)
                    if f.parent != folder or not f.name.startswith(
                        ("position_", "VAD_benchmark2", "audio_array_")
                    ):
                        continue
                    with z.open(m) as src, (Path(tmp) / f.name).open("wb") as out:
                        shutil.copyfileobj(src, out, 1 << 20)
                windows, xyz, records, meta = load_recording(
                    tmp, list(range(8)), track_array_pose=True
                )
                if a.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                rows = measure(model, windows, xyz, records)
                output = dict(
                    source=n,
                    meta=meta,
                    rows=rows,
                    device=a.device,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated()
                    if a.device == "cuda"
                    else None,
                    seconds=time.perf_counter() - t,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                temp = dest.with_suffix(".partial")
                temp.write_text(json.dumps(output))
                temp.replace(dest)
                print(dest.name, len(rows), round(output["seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
