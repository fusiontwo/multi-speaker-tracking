"""Run the dev-selected PATSE reconstruction on every original LibriReplay placement."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess

from evaluation.io import digest

SELECTION = Path("results/metrics/four_model_validation/patse/selected.json")
BOARD = Path("results/metrics/respeaker_geometry/protocol.json")
ORDER = BOARD.with_name("summary.json")
ASR = Path("configs/patse_asr.json")
REV = "3dbff9bef0a6b5466c050e79d661334c1a112ca7"
DATA = Path("data_external/libri_replay_doa") / REV


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def corpus(snapshot):
    info = load(snapshot)
    if info["repo"] != "real-recordings/LibriReplay-DOA" or info["revision"] != REV:
        raise ValueError("Wrong dataset snapshot")
    files = info["files"]
    if digest(DATA / "test.csv") != files["test.csv"]["sha256"]:
        raise ValueError("LibriReplay index changed")
    groups = defaultdict(list)
    with (DATA / "test.csv").open() as f:
        for row in csv.DictReader(f):
            groups[row["recorded_path"]].append(row)
    if (len(groups), sum(map(len, groups.values()))) != (456, 1140):
        raise ValueError("Missing recordings or target streams")
    if set(groups) != {k for k in files if k.startswith("audio/recorded/")}:
        raise ValueError("Dataset index and audio tree disagree")
    return files, groups


def infer(args, files, groups):
    import numpy as np
    import soundfile as sf
    import torch
    from baselines.patse.model import phases_from_geometry
    from baselines.patse.session_inference import extract_session
    from baselines.patse.supervised_inference import load_supervised

    if args.model == "rooms77":
        source = SELECTION
        selection = load(source)
        weight = Path(selection["weight"])
        expected = selection["sha256"]
    elif args.model == "pilot28":
        source = Path("results/metrics/patse_replay_geometric/full_streamed/inference_protocol.json")
        weight = Path("results/metrics/patse_paired_room_supervision/best.pt")
        expected = load(source)["checkpoint_sha256"]
    else:
        source = args.training_directory / "completion.json"
        trained = load(source)
        if not trained["all_declared_passes_complete"] or (
            trained["training_rooms"], trained["dev_rooms"], trained["completed_room_passes"]
        ) != (3000, 360, 3360):
            raise ValueError("The registered full room pass has not completed")
        weight = source.with_name("best.pt")
        expected = trained["checkpoint_sha256"]
    if digest(weight) != expected:
        raise ValueError("Registered model differs from original checkpoint")
    order = load(ORDER)
    if not order["ordering_accepted"] or digest(BOARD) != order["protocol_sha256"]:
        raise ValueError("Physical ReSpeaker geometry mismatch")
    protocol = {"snapshot": digest(args.snapshot), "checkpoint_sha256": digest(weight), "selection": digest(source), "model": args.model,
                "board": digest(BOARD), "order": digest(ORDER), "asr": digest(ASR), "seed": 2026,
                "script": digest(__file__), "extraction": digest("baselines/patse/session_inference.py"),
                "transcriber": digest("baselines/patse/transcribe.py"),
                "geometry": "External RSL2019-registered factory XY and channel order. Nominal rotation 0 degrees. LibriReplay supplies target DOAs. Its mounting rotation is unknown.",
                "scope": "Local reconstruction on all recordings. No LibriReplay labels, clean audio, pose fitting or activity intervals used for estimation or transcription."}
    lock = args.output / "protocol.json"
    if lock.exists() and load(lock) != protocol:
        raise ValueError("Protocol conflict")
    if not lock.exists():
        write(lock, protocol)
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    model, _ = load_supervised(weight, "cuda")
    freq = torch.arange(model.win // 2 + 1, device="cuda") * 16000 / model.win
    xyz = torch.tensor(np.asarray(load(BOARD)["physical_xyz_m"])[order["selected"]["order"]],
                       dtype=torch.float32, device="cuda")[None]
    env = dict(os.environ, PATSE_WHISPER_DIR=str(args.asr))
    with subprocess.Popen([".venv/bin/python", "-u", "-m", "experiments.replay_asr_worker"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as child:
        identity = json.loads(child.stdout.readline())
        if identity["checkpoint"] != "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1":
            raise ValueError("Whisper weight mismatch")
        try:
            for key in sorted(groups)[args.part::args.parts]:
                targets = groups[key]
                out = args.output / (Path(key).stem + ".json")
                original = files[key]["sha256"]
                if out.exists():
                    old = load(out)
                    if (old["input_sha256"], old["protocol_sha256"]) != (original, digest(lock)):
                        raise ValueError(f"Stale inference in {out}")
                    continue
                if digest(DATA / key) != original:
                    raise ValueError(f"Audio failed SHA-256 verification: {key}")
                wav, sr = sf.read(DATA / key, always_2d=True, dtype="float32")
                if sr != 16000 or wav.shape[1] != 4:
                    raise ValueError("Unexpected replay audio")
                obs = torch.from_numpy(wav.T.copy()).cuda()
                loc = targets[0]["location"]
                angles = [int(v) for v in loc.removeprefix("doa_").split("-")]
                folder = args.work / Path(key).stem
                folder.mkdir(parents=True, exist_ok=True)
                outputs = {}
                hashes = {}
                for target in targets:
                    slot = target["speaker_id"]
                    angle = np.deg2rad(angles[int(slot.removeprefix("spk"))])
                    unit = torch.tensor([[np.cos(angle), np.sin(angle), 0.]], dtype=torch.float32, device="cuda")
                    phase = phases_from_geometry(xyz, unit, freq, 343.)
                    wave, _ = extract_session(model, obs, phase, seam_policy="midpoint_cut_with_zero_tail_padding")
                    dest = folder / (slot + ".wav")
                    sf.write(dest, wave[0].cpu().numpy(), sr, subtype="FLOAT")
                    hashes[slot] = digest(dest)
                    outputs[slot] = str(dest)
                child.stdin.write(json.dumps(outputs) + "\n")
                child.stdin.flush()
                transcriptions = json.loads(child.stdout.readline())
                if {k: v["input_sha256"] for k, v in transcriptions.items()} != hashes:
                    raise ValueError("ASR and extraction waveforms differ")
                write(out, {"recorded_path": key, "session": targets[0]["session_key"], "location": loc,
                            "input_sha256": original, "protocol_sha256": digest(lock), "target_waves": outputs,
                            "whisper_sha256": identity["checkpoint"], "transcriptions": transcriptions})
                print(out.name, flush=True)
        finally:
            child.stdin.close()
        if child.wait():
            raise RuntimeError("ASR worker failed")


def score(args, files, groups):
    from baselines.patse.transcribe import tokens
    from evaluation.metrics import word_errors
    from experiments.replay_patse_scoring import count, minimum_errors

    rows = []
    strata = defaultdict(lambda: {"errors": 0, "words": 0, "targets": 0})
    for key, targets in sorted(groups.items()):
        result = load(args.output / (Path(key).stem + ".json"))
        if result["input_sha256"] != files[key]["sha256"] or result["protocol_sha256"] != digest(args.output / "protocol.json"):
            raise ValueError("Wrong prediction provenance")
        refs, hyps = [], []
        placement = targets[0]["location"]
        overlap = targets[0]["session_key"].split("_ovlp_")[1].split("_")[0]
        subtotal = 0
        for row in targets:
            label = row["asr_label_path"]
            if digest(DATA / label) != files[label]["sha256"]:
                raise ValueError("Reference differs from release")
            ref = tokens((DATA / label).read_text())
            hyp = result["transcriptions"][row["speaker_id"]]["hypothesis"]
            err = count(ref, hyp)
            if word_errors(" ".join(ref), " ".join(hyp))["errors"] != err["errors"]:
                raise ValueError("Independent edit distances disagree")
            strata[(placement, overlap)]["errors"] += err["errors"]
            strata[(placement, overlap)]["words"] += len(ref)
            strata[(placement, overlap)]["targets"] += 1
            refs.append(ref)
            hyps.append(hyp)
            subtotal += err["errors"]
        rows.append({"recording": key, "words": sum(map(len, refs)), "errors": subtotal,
                     "cp_errors": minimum_errors(refs, hyps), "targets": len(targets)})
    words = sum(r["words"] for r in rows)
    table = []
    for (placement, overlap), summary in sorted(strata.items()):
        angles = [int(x) for x in placement.removeprefix("doa_").split("-")]
        angle = min(abs((a-b+180)%360-180) for i,a in enumerate(angles) for b in angles[i+1:])
        table.append(dict(placement=placement, nearest_angle=angle, overlap=overlap, **summary,
                          wer_pct=100*summary["errors"]/summary["words"]))
    if len({(v["nearest_angle"], v["overlap"]) for v in table}) != 16:
        raise ValueError("Missing original angle/overlap cell")
    write(args.output / "scores.json", {"recordings": len(rows), "targets": sum(r["targets"] for r in rows),
          "words": words, "wer_pct": 100 * sum(r["errors"] for r in rows) / words,
          "cpwer_pct": 100 * sum(r["cp_errors"] for r in rows) / words,
          "strata": table, "equal_cell_mean_wer_pct": sum(x["wer_pct"] for x in table)/len(table),
          "per_recording": rows, "normalization": "Lowercase English tokens and internal apostrophes",
          "published_wer_pct": 14.0, "checkpoint_role": load(args.output/"protocol.json")["model"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["infer", "score"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path(".runtime/audit16_patse_waves"))
    parser.add_argument("--asr", type=Path, default=Path(".runtime/audit16_whisper"))
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--model", choices=["rooms77","pilot28","full-pass"], default="rooms77")
    parser.add_argument("--training-directory", type=Path)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("Invalid part")
    if args.model == "full-pass" and args.action == "infer" and not args.training_directory:
        parser.error("Supply the completed training directory to select its development checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    files, groups = corpus(args.snapshot)
    (infer if args.action == "infer" else score)(args, files, groups)


if __name__ == "__main__":
    main()
