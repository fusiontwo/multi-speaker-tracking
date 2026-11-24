"""Reconstruct both balanced 9/10-microphone conditions reported in SPATEX Table 2."""
import argparse
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import soundfile as sf

from common.file_hash import sha256_file

COHORTS = {"matched": "3_var_match", "unmatched": "4_var_unmatch"}
INPUT_TYPES = {"mixture": ".wav", "target": ".wav", "enrollment": ".wav", "meta": ".json"}


def scene_files(subset, index):
    return {kind: subset / kind / f"{index:06d}{extension}" for kind, extension in INPUT_TYPES.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["build", "score"])
    p.add_argument("source", type=Path)
    p.add_argument("speech", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--geometry", choices=COHORTS, required=True)
    p.add_argument("--channels", choices=[9, 10], type=int, required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--input-manifests", type=Path, help="Use the frozen inputs from an earlier build.")
    args = p.parse_args()
    source, audio, out = [f.resolve() for f in (args.source, args.audio, args.out)]
    sys.path.insert(0, str(source))
    from src.training import build_testsets as builder
    from src.training import run_testsets as scorer

    mics = args.channels
    name = f"{args.geometry}_{mics}mic"
    subset = audio / "seg_2s" / name
    seed = 42 + (mics - 9)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "build":
        # FFmpeg's writer has no default nine-channel layout. Preserve the recorded
        # channel order and the author's exact clipping, rounding and PCM16 encoding.
        def write_pcm(path, waveform, sr):
            pcm = builder._to_int16(waveform)
            sf.write(path, pcm.cpu().numpy().T, sr, subtype="PCM_16")
        builder._save_audio_int16 = write_pcm
        cfg = dict(builder._subset_configs()[COHORTS[args.geometry]], input_dir=str(args.speech.resolve()),
                   n_mics=mics, max_n_mics=mics, min_n_mics=mics, variable_n_mics=False, random_seed=seed)
        builder.build_one_subset(subset, 2, 500, cfg, n_workers=2)
        receipt = []
        for index in range(500):
            stem = f"{index:06}"
            files = scene_files(subset, index)
            meta = json.loads(files["meta"].read_text())
            if meta["n_valid_mics"] != mics or len(meta["mic_xyz"]) != mics:
                raise ValueError(f"Geometry changed for {name}/{stem}")
            if meta["geometry_type"] not in cfg["geometry_types"] or meta["seen_unseen_geometry"] != cfg["geometry_split"]:
                raise ValueError(f"Geometry cohort mismatch for {name}/{stem}")
            for k in ("mixture", "target"):
                info = sf.info(files[k])
                if (info.channels, info.frames, info.samplerate) != (mics, 16000, 8000):
                    raise ValueError(f"Invalid {files[k]}")
            receipt.append({k: sha256_file(f) for k, f in files.items()})
        (out/(name+"_inputs.json")).write_text(json.dumps(dict(seed=seed, count=500, inputs=receipt),indent=2)+"\n")
        return
    manifest = (args.input_manifests or out) / (name + "_inputs.json")
    frozen = json.loads(manifest.read_text())
    if frozen["count"] != 500 or len(frozen["inputs"]) != 500 or frozen["seed"] != seed:
        raise ValueError(f"Different generated test set for {name}")
    for index, expected in enumerate(frozen["inputs"]):
        if expected != {k: sha256_file(f) for k, f in scene_files(subset, index).items()}:
            raise ValueError(f"Changed {name} input {index}")
    ckpt = source/"checkpoints/spatex_variable.pt"
    options = scorer._build_arg_parser().parse_args([
        "spatex_variable", "--testset_root", str(audio), "--detailed", "--detailed_out_root", str(out/"details"),
        "--out_root", str(out/"metrics"), "--checkpoint", str(ckpt), "--eval_batch_size", str(args.batch),
        "--paper_metrics", "--n_workers", "1",
        *(["--use_cuda", "--gpu_ids", "0"] if args.device == "cuda" else [])])
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA inference is unavailable")
    # The distribution's saved-set reader silently slices at the training budget.
    # Only the waveform/mask loading width changes; model config and weights stay native.
    native_saved = scorer._saved_test_data
    def load_all_channels(original, saved_path, num_samples):
        return dict(native_saved(original, saved_path, num_samples), max_n_mics=mics)
    from src.training.dataset import SavedTSETestset
    import torchaudio

    def read_pcm(self, path):
        # FFmpeg has no default layout for these array sizes. SoundFile preserves
        # the recorded channel order and the normalized PCM16 values.
        waveform, rate = torchaudio.load(path, backend="soundfile")
        if rate != 8000:
            raise ValueError(f"Unexpected SPATEX sample rate in {path}")
        return waveform.float()

    with patch.object(scorer, "_saved_test_data", load_all_channels), patch.object(SavedTSETestset, "_load_audio", read_pcm):
        metrics, _, checkpoint, samples_path = scorer.run_one("spatex_variable", name, options)
    with open(samples_path) as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 500 or any(float(r["n_valid_mics"]) != mics for r in rows):
        raise ValueError(f"Native evaluator did not consume all channels for {name}")
    (out/(name+"_scores.json")).write_text(json.dumps(dict(
        samples=len(rows), channels=mics, metrics=metrics, seed=seed, device=args.device, batch=args.batch,
        source_checkpoint_sha256=sha256_file(Path(checkpoint)), per_sample_sha256=sha256_file(Path(samples_path)),
        input_manifest_sha256=sha256_file(manifest)),indent=2)+"\n")


if __name__ == "__main__":
    main()
