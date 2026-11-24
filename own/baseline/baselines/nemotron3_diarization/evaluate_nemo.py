"""Execute NVIDIA's pinned native benchmark recipe with a released latency preset."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

PRESETS = {
    "30.4": (340, 40, 40, 300),
    "1.04": (9, 4, 264, 222),
    "0.64": (6, 2, 264, 222),
    "0.32": (3, 1, 264, 222),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "weight", "manifest", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--buffer", choices=PRESETS, default="30.4")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument(
        "--max-batch-duration",
        type=int,
        default=36000,
        help="Upper bound before upstream splits batches for feature extraction, in seconds",
    )
    p.add_argument("--preserve-order", action="store_true",
                   help="Disable native duration sorting for input-order experiments")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    chunk, right, fifo, update = PRESETS[a.buffer]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(a.source.resolve()) + os.pathsep + env.get("PYTHONPATH", "")
    script = (
        a.source
        / "examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py"
    )
    if a.preserve_order:
        # At this release presort=false reads an uninitialized cleanup variable.
        source = script.read_bytes()
        if hashlib.sha256(source).hexdigest() != "c19271521b70fc086b0cd49cc3f3522ec76d4203e5aa5c00d4acbb031626a7e6":
            raise ValueError("Order control requires the audited native script")
        corrected = source.replace(b"    if cfg.presort_manifest:\n",
                                   b"    sorted_manifest_path = None\n    if cfg.presort_manifest:\n", 1)
        script = a.output / "native_order_control.py"
        script.write_bytes(corrected)
    cmd = [
        "/usr/bin/time",
        "-v",
        sys.executable,
        *([str(Path(__file__).resolve().parents[2] / "scripts/capped_torch.py"), "--file"]
          if env.get("BASELINE_TORCH_LIMIT_MIB") else []),
        str(script.resolve()),
        f"model_path={a.weight.resolve()}",
        f"dataset_manifest={a.manifest.resolve()}",
        f"out_rttm_dir={a.output.resolve()}/rttm",
        f"batch_size={a.batch_size}",
        "collar=0",
        "ignore_overlap=false",
        "precision=bf16",
        "compile_encoder=false",
        "spkcache_len=264",
        f"chunk_len={chunk}",
        f"chunk_right_context={right}",
        f"fifo_len={fifo}",
        f"spkcache_update_period={update}",
        f"max_batch_dur={a.max_batch_duration}",
    ]
    if a.preserve_order:
        cmd.append("presort_manifest=false")
    with (a.output / "author.log").open("x") as f:
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
