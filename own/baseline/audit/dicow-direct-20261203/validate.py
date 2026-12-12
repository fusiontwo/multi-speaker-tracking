"""Run offline CPU checks. Temporary masks and sampled RTTMs are discarded."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import direct as d


def render_all(ref, tmp):
    from lhotse import load_manifest
    receipts = json.loads((d.BASE / "evidence/inputs/dicow-libri3-both-waveforms.json").read_bytes())
    d.require(receipts["cutset_sha256"] == d.sha(ref), "waveform proof references another manifest")
    wanted = receipts["rows"]
    lock = json.loads((d.BASE / "locks/librimix-test.json").read_bytes())
    entry, = [e for e in lock["files"] if e["path"].endswith("/libri3mix_test-clean.csv")]
    path = d.ROOT / "data/dicow-mixture-metadata/librimix" / entry["path"]
    blob = path.read_bytes()
    d.require(hashlib.sha1(b"blob %d\0" % len(blob) + blob).hexdigest() == entry["sha"], "publisher CSV identity")
    with path.open() as stream:
        publisher_ids = [r["mixture_ID"] for r in csv.DictReader(stream)]
    d.require(len(publisher_ids) == len(wanted) and set(publisher_ids) == set(wanted), "publisher roster")
    matched = set()
    peak = 0
    start = time.monotonic()
    for c in load_manifest(ref):
        p = tmp / "mixture.wav"
        c.save_audio(str(p))
        d.require(d.sha(p) == wanted[c.id]["mixture_sha256"], c.id)
        peak = max(peak, p.stat().st_size)
        matched.add(c.id)
    d.require(matched == set(wanted), "missing mixture waveform")
    print(json.dumps(dict(matched=len(matched), publisher_csv_blob=entry["sha"], extended=receipts["extended"], max_wav_bytes=peak,
                          seconds=time.monotonic()-start)))


def load_rosters():
    from types import SimpleNamespace
    from data.local_datasets import build_datasets
    from utils.general import get_cut_recording_id
    from utils.training_args import DataArguments
    result = {}
    for split, (stem, count, _, _) in d.SPECS.items():
        ref = d.ROOT / "data/manifests" / (stem + ".jsonl.gz")
        dataset, = build_datasets([str(ref)], DataArguments(), str, SimpleNamespace(feature_extractor=None)).values()
        pairs = [(c.id, get_cut_recording_id(c)) for c in dataset.cset]
        d.require(pairs == d.ids(d.read_cuts(ref)) and len(pairs) == count, "release dataset order")
        result[split] = dict(cuts=len(pairs), speaker_items=int(len(dataset)),
                             ordered_cut_session_sha256=hashlib.sha256(json.dumps(pairs).encode()).hexdigest())
    print(json.dumps(result))


def dataset_checks():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for side in ("a", "b"):
            tree, python, _ = d.install(side)
            env = d.environment(tree, side, Path(tmp))
            out = subprocess.check_output([python, "-B", __file__, "--load"], env=env, cwd=tmp, text=True)
            result[side] = json.loads(out.splitlines()[-1])
    print(json.dumps(result, indent=2))


def main():
    import yaml
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      PYTHONDONTWRITEBYTECODE="1")
    result = dict(device="CPU", direct_sha256=d.sha(d.__file__), models=d.check_models() | d.check_models(True),
                  inputs={}, installations={}, official_target_scores_computed=0)
    rosters = {split: d.roster(split) for split in d.SPECS}
    for split, (_, _, inputs) in rosters.items():
        result["inputs"][split] = inputs
    ref, pairs, _ = rosters["nsf"]
    audio_root = d.ROOT / "data/nsf-audio"
    lock = json.loads((d.BASE / "locks/nsf-audio.json").read_bytes())
    published = {r["rfilename"]: r["lfs"]["sha256"] for r in lock["files"] if r["rfilename"].endswith("/ch0.wav") and "/sc_" in r["rfilename"]}
    sources = {Path(c["recording"]["sources"][0]["source"]) for c in d.read_cuts(ref)}
    observed = {str(p.relative_to(audio_root)): d.sha(p) for p in sources}
    d.require(observed == published, "NSF publisher roster or audio mismatch")
    result["nsf_publisher_wavs_matched"] = len(observed)
    # Exercise the direct score reader on one archived official per-session table as a positive
    # control, then require that substituting the full 160-session roster fails.
    pilot = d.ROOT / "outputs/dicow-official-tree-torch270-nsf-oracle/attempt-001"
    result["archived_nsf_pilot_reader"] = d.score(pilot / "decode.log", pilot / "decode", pairs[:1])
    try:
        d.score(pilot / "decode.log", pilot / "decode", pairs)
    except ValueError as e:
        d.require(str(e) == "incomplete/duplicate sessions", str(e))
        result["archived_pilot_rejected_as_full"] = True
    else:
        raise ValueError("pilot accepted as full")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for side in ("a", "b"):
            installation = d.install(side)
            tree = installation[0]
            env = d.environment(tree, side, tmp)
            denv = d.environment(tree, side, tmp, driver=True)
            denv["TMPDIR"] = str(tmp)
            audit = dict(configs={}, driver_samples={})
            result["installations"][side] = audit
            for split, (ref, pairs, _) in rosters.items():
                segments = tmp / side / split
                cmd = d.commands(installation, ref, segments)
                for mode in ("oracle", "diar"):
                    output = subprocess.check_output(cmd[mode] + ["--cfg", "job", "--resolve"], env=env, cwd=tmp, text=True)
                    cfg = yaml.safe_load(output[output.index("experiment: "):])
                    data, train = cfg["data"], cfg["training"]
                    d.require(data["eval_cutsets"] == [str(ref)] and data["dev_cutsets"] == [str(ref)]
                              and data["train_cutsets"] == [str(ref)], "resolved reference")
                    d.require(bool(data.get("use_diar")) == (mode == "diar"), "resolved mask mode")
                    if mode == "diar":
                        d.require(data["eval_diar_cutsets"] == data["dev_diar_cutsets"] == [str(segments / ref.name)], "resolved mask")
                    d.require(train["generation_num_beams"] == 5 and train["per_device_eval_batch_size"] == 2
                              and train["decode_only"] and not train["do_train"] and not train["save_visualizations"]
                              and cfg["decoding"]["decoding_ctc_weight"] == 0.2
                              and cfg["model"]["whisper_model"] == str(d.ROOT / "models/dicow"), "decode profile")
                    audit["configs"][f"{split}/{mode}"] = cfg["experiment"]
                if split == "libri3-both" and side == "a":
                    out = subprocess.check_output([installation[2], "-B", __file__, "--render", ref, tmp],
                                                  cwd=tmp, env=denv, text=True)
                    result["mixed_driver_render"] = json.loads(out.splitlines()[-1])
                # Exercise each released process on real local audio. One full meeting on A;
                # both installations exercise the MixedCut temporary-WAV path.
                if split == "nsf" and side == "b":
                    continue
                cuts = d.read_cuts(ref)
                if split == "nsf":
                    sample = min(cuts, key=lambda c: c["duration"])
                else:
                    sample = next(c for c in cuts if "extended-3/" in c["tracks"][-1]["cut"]["recording"]["sources"][0]["source"])
                segments.mkdir(parents=True)
                sample_ref = segments.parent / ref.name
                with gzip.open(sample_ref, "wt") as stream:
                    stream.write(json.dumps(sample) + "\n")
                cmds = d.commands(installation, sample_ref, segments)
                started = time.monotonic()
                for name in ("driver", "convert"):
                    log = segments / (name + ".log")
                    with log.open("w") as stream:
                        code = subprocess.run(cmds[name], env=denv, cwd=tmp, stdout=stream,
                                              stderr=subprocess.STDOUT).returncode
                    if code:
                        raise RuntimeError(log.read_text(errors="replace")[-3000:])
                d.require(f"Loading model: {d.DRIVER_MODEL} on cpu" in (segments / "driver.log").read_text(), "driver device")
                summary = d.check_segments(segments, sample_ref, d.ids([sample]))
                audit["driver_samples"][split] = dict(cut=sample["id"], seconds=time.monotonic()-started, **summary)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--datasets"]:
        dataset_checks()
    elif sys.argv[1:2] == ["--load"]:
        load_rosters()
    elif sys.argv[1:2] == ["--render"]:
        render_all(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
