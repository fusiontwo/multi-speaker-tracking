"""Run the existing spatial predecessor on two new four-microphone layouts in nine OV30 sessions."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from common import MET, read, js
from experiments import spatial_channel_ablation as impl

LAYOUTS = {"wide_a": [0, 1, 2, 4], "wide_b": [0, 2, 3, 5]}


def main():
    original = MET / "estimated_spatial_channels"
    plan = read(original / "plan.json")
    for i, e in enumerate(plan):
        if e["split"] != "test" or not e["input"]["session"].startswith("overlap_ratio_30."):
            continue
        for label, subset in LAYOUTS.items():
            dest = f"04_channel_ablation/{label}_{e['index']:03}.json"
            with TemporaryDirectory(dir="/dev/shm") as tmp:
                scratch = Path(tmp)
                for f in ["plan.json", "protocol.json"]:
                    (scratch / f).symlink_to(original / f)
                start = perf_counter()
                subprocess.run([sys.executable, __file__, "child", str(scratch), label, str(i)], check=True)
                seconds = perf_counter() - start
                folder = scratch / label / "test" / f"{e['index']:03}"
                run = read(folder / "run.json")
                p = read(folder / "prediction.json")
                js(
                    dict(
                        session=p["session"],
                        index=e["index"],
                        layout=subset,
                        subset=label,
                        segments=p["segments"],
                        seconds=seconds,
                        inference_seconds=run["additional_wall_seconds"],
                        prior_sha256=e["prior_sha256"],
                        input_sha256=e["source_audio_sha256"],
                        window_mask_sha256=[r["raw_mask_sha256"] for r in run["windows"]],
                    ),
                    dest,
                )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        impl.ROOT = Path(sys.argv[2])
        impl.SUBSETS = LAYOUTS
        impl.child(sys.argv[3], int(sys.argv[4]))
    else:
        main()
