"""Measure the native and memory-efficient CPU backends on one real audio interval."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from baselines.beyond_der.data import features, recording_seed
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import digest, load_audio, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", default="ami-sdm")
    parser.add_argument("--session", default="EN2002a")
    parser.add_argument("--duration", type=float, default=120.)
    args = parser.parse_args()
    session, = [s for s in read_jsonl(args.manifest) if (s["dataset"], s["session"]) == (args.dataset, args.session)]
    recording, = session["recordings"]
    wave, rate = load_audio(recording, end=args.duration)
    model, config, _ = load_checkpoint(args.checkpoint, "cpu")
    x = features(wave, rate, config)[None]
    seed = recording_seed(2026, args.dataset, args.session, recording["recording"])
    with torch.inference_mode():
        torch.backends.mha.set_fastpath_enabled(True)
        native = model(x, generator=torch.Generator().manual_seed(seed))
        torch.backends.mha.set_fastpath_enabled(False)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            fused = model(x, generator=torch.Generator().manual_seed(seed))
    native_count, native_segments = decode_segments(native, args.duration, frame_shift=config.frame_shift / 1000)
    fused_count, fused_segments = decode_segments(fused, args.duration, frame_shift=config.frame_shift / 1000)
    comparison = {}
    for name in ("activity_logits", "existence_logits"):
        a, b = native[name], fused[name]
        comparison[name] = dict(entries=a.numel(), max_abs=float((a-b).abs().max()),
                                threshold_crossings=int(((a.sigmoid()>.5) != (b.sigmoid()>.5)).sum()))
    comparison["active_slot_frame_changes"] = int(((native["activity_logits"][..., :native_count].sigmoid()>.5)
        != (fused["activity_logits"][..., :native_count].sigmoid()>.5)).sum()) if native_count == fused_count else None
    report = dict(session=args.session, dataset=args.dataset, duration_seconds=len(wave)/rate,
                  torch_version=str(torch.__version__), device="cpu", seed=seed,
                  manifest_sha256=digest(args.manifest), checkpoint_sha256=digest(args.checkpoint),
                  native_count=native_count, fused_count=fused_count, native_segments=native_segments,
                  fused_segments=fused_segments, same_decoded_intervals=native_segments==fused_segments,
                  **comparison)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("native_segments","fused_segments")}))


if __name__ == "__main__":
    main()
