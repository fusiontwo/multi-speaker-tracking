"""Offline DiCoW v3.3 full-manifest evaluation for NSF Small-SDM and Libri3Mix both."""
import argparse
import ast
from contextlib import ExitStack
import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

BASE = Path(__file__).resolve().parents[2]
ROOT = (BASE / ".artifacts").resolve()
WORK = ROOT / "outputs/dicow-direct-20261203"
COMMIT = "4f100c039dd14e4a329afb9e5159eba70bd634aa"
DRIVER_MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md"
# Manifest SHA binds order, target text, gains, offsets, and the exact source paths.
# Audio SHA covers sorted unique paths relative to ROOT and their individual SHA-256s.
SPECS = {
    "nsf": ("notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset", 160,
            "402ff9728eb38260dbd4f17e0c0d38045ede50744a0d58b518eff9cc9a4e1226",
            "73a31536f5d45b0fc1a271071bc50418191f925e40d4d1f980fb868bec3897af"),
    "libri3-both": ("librimix/librimix_cutset_libri3mix_test-clean_noisy", 3000,
                    "887f7767e3ba0b80d6fda8fa4ac5bee91ee6ebdd508fc3e5e174a84661ca8ebd",
                    "81f25bbcf51a9ba9d85e7960843a664c2ad4054ee70fab11d39c35747d092938"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_cuts(path):
    with gzip.open(path, "rt") as stream:
        return list(map(json.loads, stream))


def tracks(c):
    return c["tracks"] if c["type"] == "MixedCut" else [{"cut": c, "offset": 0}]


def ids(cuts):
    return [(c["id"], c["id"] if c["type"] == "MixedCut" else c["recording"]["id"]) for c in cuts]


def roster(split):
    stem, count, cut_hash, audio_hash = SPECS[split]
    ref = ROOT / "data/manifests" / (stem + ".jsonl.gz")
    require(sha(ref) == cut_hash, f"changed reference {ref}")
    cuts = read_cuts(ref)
    pairs = ids(cuts)
    require(len(cuts) == count and all(len(set(col)) == count for col in zip(*pairs)), "cut/session roster")
    paths = set()
    nitems = audio = speaker_audio = 0
    for cut in cuts:
        parts = tracks(cut)
        speakers = {s["speaker"] for t in parts for s in t["cut"]["supervisions"]}
        duration = max(t["offset"] + t["cut"]["duration"] for t in parts)
        require(speakers and duration > 0, f"empty reference {cut['id']}")
        nitems += len(speakers)
        audio += duration
        speaker_audio += duration * len(speakers)
        for t in parts:
            for s in t["cut"]["recording"]["sources"]:
                require(s["type"] == "file", f"nonlocal source in {cut['id']}")
                paths.add(Path(s["source"]))
    digest = hashlib.sha256()
    for p in sorted(paths):
        digest.update(f"{p.relative_to(ROOT)}\t{sha(p)}\n".encode())
    require(digest.hexdigest() == audio_hash, "audio digest mismatch")
    return ref, pairs, dict(cuts=count, manifest=str(ref), manifest_sha256=cut_hash,
                            ordered_cut_session_sha256=hashlib.sha256(json.dumps(pairs).encode()).hexdigest(),
                            sources=len(paths), source_bytes=sum(p.stat().st_size for p in paths),
                            source_sha256=audio_hash, oracle_speaker_items=nitems,
                            audio_seconds=audio, oracle_speaker_seconds=speaker_audio)


def install(side):
    suffix = "" if side == "a" else "-b"
    tree = ROOT / "src" / ("ts-asr-pristine-4f100c039dd1" + suffix)
    listing = subprocess.check_output(["git", "-C", ROOT / "src/ts-asr", "ls-tree", "-r", COMMIT], text=True)
    expected = set()
    for line in listing.splitlines():
        _, _, blob, name = line.split(maxsplit=3)
        data = (tree / name).read_bytes()
        require(hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == blob, name)
        expected.add(name)
    files = {str(p.relative_to(tree)) for p in tree.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    require(files == expected, f"unexpected pristine tree entries: {files ^ expected}")
    decode_py = ROOT / "env" / ("dicow-official-torch270" + suffix) / "bin/python"
    driver_py = ROOT / "env" / ("diarizen-gpu" if side == "a" else "diarizen-independent") / "bin/python"
    return tree, decode_py, driver_py


def check_models(driver=False):
    locks = json.loads((BASE / "locks/hub.json").read_bytes())
    keys = ("diarizen", "embedding") if driver else ("dicow",)
    for key in keys:
        model = locks[key]
        folder = ROOT / "models" / key
        if driver:
            cache = ROOT / "hub" / ("models--" + model["id"].replace("/", "--"))
            require((cache / "refs/main").read_text().strip() == model["revision"], str(cache))
            folder = cache / "snapshots" / model["revision"]
        for name, expected in model["files"].items():
            path = folder / name
            require(path.stat().st_size == expected["bytes"], str(path))
            if "sha256" in expected:
                require(sha(path) == expected["sha256"], str(path))
            else:
                data = path.read_bytes()
                require(hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == expected["blob"], str(path))
    return {locks[k]["id"]: locks[k]["revision"] for k in keys}


def environment(tree, side, out, driver=False):
    env = os.environ.copy()
    for key in ("DICOW_CUDA_MEMORY_FRACTION", "REPRO_CUDA_MEMORY_FRACTION", "DICOW_BATCH_CHECKPOINTS",
                "DICOW_CACHE_CUT_FEATURES", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(key, None)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_CACHE=str(ROOT / "hub"),
               HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               EXPERIMENT_PATH=str(out), MANIFEST_DIR=str(ROOT / "data/manifests"),
               MANIFEST_DIR_DIAR=str(ROOT / "data/manifests-diar"), MUSAN_ROOT=str(ROOT / "data"),
               PYTHONPATH=f"{tree}/src:{tree}")
    if driver:
        overlay = ROOT / f"env/dicow-diarizen-driver-overlay-{side}"
        require(sha(overlay / "sitecustomize.py") == sha(BASE / "locks/dicow-diarizen-driver-overlay-sitecustomize.py"),
                "checkpoint allowlist overlay mismatch")
        env["PYTHONPATH"] = f"{overlay}:{ROOT}/src/dicow-diarizen-root-{side}"
    return env


def commands(installation, ref, segments):
    tree, decoder, driver = installation
    rttm = segments / "rttm"
    mask = segments / ref.name
    diarize = [driver, tree / "utils/diarizen_diar.py", f"--model={DRIVER_MODEL}",
               f"--input_cutset={ref}", f"--output_dir={rttm}"]
    prepare = [driver, tree / "utils/prepare_diar_cutset_from_rttm_dir.py", f"--rttm_dir={rttm}",
               f"--lhotse_manifest_path={ref}", f"--out_manifest_path={mask}"]
    result = dict(driver=diarize, convert=prepare)
    for mode in ("oracle", "diar"):
        command = [decoder, tree / "src/main.py", "+decode=dicow_v3_beam_joint" + ("_diar" if mode == "diar" else ""),
                   f"model.whisper_model={ROOT}/models/dicow", f"data.train_cutsets=[{ref}]",
                   f"data.dev_cutsets=[{ref}]", f"data.eval_cutsets=[{ref}]", "training.save_visualizations=false",
                   "training.do_train=false", "training.decode_only=true"]
        if mode == "diar":
            command += [f"data.dev_diar_cutsets=[{mask}]", f"data.eval_diar_cutsets=[{mask}]"]
        result[mode] = command
    return {k: list(map(str, v)) for k, v in result.items()}


def invoke(cmd, env, cwd, log, gpu):
    with ExitStack() as stack:
        if gpu:
            for name in ("large-gpu.lock", "dicow-second-gpu.lock"):
                guard = stack.enter_context((ROOT / name).open("a"))
                fcntl.flock(guard, fcntl.LOCK_EX)
        started = time.monotonic()
        with log.open("x") as stream:
            subprocess.run(cmd, env=env, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)
        return time.monotonic() - started


def check_segments(folder, ref, pairs):
    expected = {s for _, s in pairs}
    paths = sorted((folder / "rttm").glob("*.rttm"))
    require({p.stem for p in paths} == expected, "incomplete or extra driver RTTMs")
    require("Failed to process cut" not in (folder / "driver.log").read_text(errors="replace"), "driver skipped a cut")
    digest = hashlib.sha256()
    for p in paths:
        require(p.stat().st_size > 0, f"empty RTTM {p.name}")
        digest.update(f"{p.name}\t{sha(p)}\n".encode())
    mask = folder / ref.name
    cuts = read_cuts(mask)
    require(ids(cuts) == pairs, "segment converter changed cut/session roster or order")
    counts = [len({s["speaker"] for t in tracks(c) for s in t["cut"]["supervisions"]}) for c in cuts]
    require(min(counts) > 0, "a converted cut has no speaker to decode")
    return dict(rttms=len(paths), rttm_sha256=digest.hexdigest(), mask_sha256=sha(mask), mask_items=sum(counts))


def score(log, out, pairs):
    lines = [line[8:] for line in log.read_text(errors="replace").splitlines() if line.startswith("Metrics {")]
    require(len(lines) == 1, "expected one official Metrics line")
    metrics = ast.literal_eval(lines[0])

    def metric(suffix):
        value, = [v for k, v in metrics.items() if k.startswith("test_") and k.endswith(suffix)]
        return value

    table, = out.rglob("all_session_wer.csv")
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    require(sorted(r["session_id"] for r in rows) == sorted(s for _, s in pairs), "incomplete/duplicate sessions")
    totals = []
    for col in ("tcp_errors", "tcp_length"):
        values = [float(r[col]) for r in rows]
        require(all(v.is_integer() and v >= 0 for v in values), col)
        total = sum(map(int, values))
        require(total == metric("_" + col), f"CSV and Metrics disagree on {col}")
        totals.append(total)
    errors, length = totals
    wer = metric("_tcp_wer")
    require(length > 0 and math.isclose(errors / length, wer, rel_tol=0, abs_tol=1e-12), "tcpWER ratio")
    return dict(sessions=len(rows), tcp_errors=errors, tcp_length=length, tcpWER_percent=100 * wer,
                trainer_seconds=metric("_runtime"), table=str(table), table_sha256=sha(table), log_sha256=sha(log))


def footprint(folder):
    paths = [folder, *folder.rglob("*")]
    return dict(allocated_bytes=sum(p.stat().st_blocks * 512 for p in paths),
                file_bytes=sum(p.stat().st_size for p in paths if p.is_file()),
                files=sum(p.is_file() for p in paths))


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "segments", "oracle", "diar"])
    parser.add_argument("split", choices=SPECS)
    parser.add_argument("--installation", choices=["a", "b"], required=True)
    parser.add_argument("--attempt", type=int, default=1, help="decode attempt number")
    parser.add_argument("--segment-attempt", type=int, default=1, help="driver attempt to create or read")
    args = parser.parse_args()
    require(min(args.attempt, args.segment_attempt) >= 1, "attempts start at 1")
    split, side, stage = args.split, args.installation, args.stage
    ref, pairs, inputs = roster(split)
    installation = install(side)
    tree, decoder, driver = installation
    parent = WORK / side / split
    segments = parent / f"segments-{args.segment_attempt}"
    commands_ = commands(installation, ref, segments)
    identity = dict(split=split, installation=side, inputs=inputs, commit=COMMIT, tree=str(tree), tool_sha256=sha(__file__))
    if stage == "check":
        require(all(os.access(p, os.X_OK) for p in [decoder, driver]), "missing interpreter")
        environment(tree, side, segments, driver=True)
        print(json.dumps(dict(**identity, models=check_models() | check_models(True), commands=commands_,
                              driver_receipt_present=(segments / "result.json").is_file()), indent=2))
        return
    if stage == "segments":
        models = check_models(True)
        env = environment(tree, side, segments, driver=True)
        segments.mkdir(parents=True, exist_ok=False)
        write(segments / "commands.json", {k: commands_[k] for k in ("driver", "convert")})
        with tempfile.TemporaryDirectory(dir=segments) as scratch:
            env["TMPDIR"] = scratch
            seconds = invoke(commands_["driver"], env, segments, segments / "driver.log", gpu=True)
            require("Failed to process cut" not in (segments / "driver.log").read_text(errors="replace"), "driver failure")
            seconds += invoke(commands_["convert"], env, segments, segments / "convert.log", gpu=False)
        result = dict(**identity, models=models, seconds=seconds, segments=check_segments(segments, ref, pairs))
        out = segments
    else:
        models = check_models()
        bindings = {}
        if stage == "diar":
            receipt = segments / "result.json"
            require(receipt.is_file(), f"run segments {split} --installation {side} --segment-attempt {args.segment_attempt}")
            record = json.loads(receipt.read_bytes())
            require(all(record.get(k) == v for k, v in identity.items()), "segment receipt provenance mismatch")
            require(record["segments"] == check_segments(segments, ref, pairs), "changed driver artifacts")
            require(record["models"] == check_models(True), "driver model pins changed")
            bindings = dict(driver_receipt=str(receipt), driver_receipt_sha256=sha(receipt), **record["segments"])
        out = parent / f"{stage}-{args.attempt}"
        env = environment(tree, side, out)
        out.mkdir(parents=True, exist_ok=False)
        write(out / "command.json", commands_[stage])
        seconds = invoke(commands_[stage], env, out, out / "decode.log", gpu=True)
        result = dict(**identity, mode=stage, models=models, seconds=seconds, **bindings,
                      **score(out / "decode.log", out, pairs))
    result["retained_before_receipt"] = footprint(out)
    result["runtime_env"] = {k: env.get(k) for k in ("PYTHONPATH", "HF_HUB_OFFLINE", "HF_HUB_CACHE",
                             "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")}
    write(out / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
