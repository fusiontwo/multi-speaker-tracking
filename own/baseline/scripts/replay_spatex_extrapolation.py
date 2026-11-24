"""Reconstruct both balanced 9/10-microphone conditions reported in SPATEX Table 2."""
import argparse
import csv
import json
from pathlib import Path
import sys

import soundfile as sf

from common.file_hash import sha256_file

COHORTS = {"matched": "3_var_match", "unmatched": "4_var_unmatch"}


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
            files = {k: subset/k/(stem+ext) for k, ext in
                     [("mixture", ".wav"), ("target", ".wav"), ("enrollment", ".wav"), ("meta", ".json")]}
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
    if not (out/(name+"_inputs.json")).is_file():
        raise ValueError("Validate the complete generated cohort before inference")
    ckpt = source/"checkpoints/spatex_variable.pt"
    options = scorer._build_arg_parser().parse_args([
        "spatex_variable", "--testset_root", str(audio), "--detailed", "--detailed_out_root", str(out/"details"),
        "--out_root", str(out/"metrics"), "--checkpoint", str(ckpt), "--eval_batch_size", str(args.batch),
        "--use_cuda", "--gpu_ids", "0", "--paper_metrics", "--n_workers", "1"])
    # The distribution's saved-set reader silently slices at the training budget.
    # Only the waveform/mask loading width changes; model config and weights stay native.
    native_saved = scorer._saved_test_data
    def load_all_channels(original, saved_path, num_samples):
        return dict(native_saved(original, saved_path, num_samples), max_n_mics=mics)
    scorer._saved_test_data = load_all_channels
    metrics, _, checkpoint, samples_path = scorer.run_one("spatex_variable", name, options)
    with open(samples_path) as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 500 or any(float(r["n_valid_mics"]) != mics for r in rows):
        raise ValueError(f"Native evaluator did not consume all channels for {name}")
    (out/(name+"_scores.json")).write_text(json.dumps(dict(
        samples=len(rows), channels=mics, metrics=metrics, seed=seed,
        source_checkpoint_sha256=sha256_file(Path(checkpoint)), per_sample_sha256=sha256_file(Path(samples_path)),
        input_manifest_sha256=sha256_file(out/(name+"_inputs.json"))),indent=2)+"\n")


if __name__ == "__main__":
    main()
