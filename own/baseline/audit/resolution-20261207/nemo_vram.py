"""Check which registered native Nemotron batches already fit the 16 GB host."""
from functools import cache
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

here = Path(__file__).resolve().parent
root = here.parents[1]
archive = root / ".artifacts"


def read(path):
    return json.loads(path.read_bytes())


@cache
def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_run(job, registration):
    run = archive / job["source"]
    manifest = run / "audio.jsonl"
    command = run / "command.json"
    assert digest(manifest) == job["manifest_sha256"]
    assert digest(command) == job["source_command_sha256"]
    python, script, *options = read(command)
    assert Path(python).parent.parent.name == "nemotron-official-" + job["stack"]
    assert digest(Path(script)) == registration["script_sha256"]
    settings = dict(option.split("=", 1) for option in options)
    expected = registration["latency_options"][job["latency"]]
    assert sorted(options) == sorted(expected + [f"{k}={settings[k]}" for k in
        ("model_path", "dataset_manifest", "out_rttm_dir", "out_preds_tensors")])
    assert Path(settings["dataset_manifest"]).samefile(manifest)
    assert digest(Path(settings["model_path"]).resolve()) == registration["checkpoint_sha256"]
    rows = registration["channels"][job["channel"]]["rows"]
    outputs = sorted(Path(settings["out_rttm_dir"]).glob("*.rttm"))
    assert {p.stem for p in outputs} == {r["id"] for r in rows}
    for line, row in zip(manifest.read_text().splitlines(), rows, strict=True):
        item = json.loads(line)
        audio, ref = (Path(item[key]) for key in ("audio_filepath", "rttm_filepath"))
        assert audio.stem == row["id"] and digest(audio.resolve()) == row["audio_sha256"]
        assert digest(ref.resolve()) == row["ref_sha256"]
        assert (item["duration"], item["offset"]) == (row["duration"], row["offset"])
    score = read(run / "score.json")
    assert score["recordings"] == len(outputs) == 160
    return dict(stack=job["stack"], channel=job["channel"], latency=job["latency"],
                source=job["source"], manifest_sha256=digest(manifest),
                command_sha256=digest(command), recordings=len(outputs),
                allocated_peak_gib=read(run / "memory.json")["allocated_peak"],
                der_percent=score["DER_percent"], score_sha256=digest(run / "score.json"),
                posterior_file_sha256=digest(Path(settings["out_preds_tensors"])),
                rttm_digest=hashlib.sha256("".join(p.name + " " + digest(p) + "\n"
                                          for p in outputs).encode()).hexdigest())


def ami_routes():
    runs = archive / "outputs"
    small = runs / "nemo-card-control-default-cu13-sdm-30.4"
    lean = runs / "nemotron-paperfaithful-20261202/card-lean-cu13-sdm-30.4"
    results = []
    for run in (small, lean):
        settings = dict(s.split("=", 1) for s in read(run / "command.json")[2:])
        assert settings["batch_size"] == "32" and settings["precision"] == "bf16"
        assert int(settings.get("max_batch_dur", "36000")) == (3000 if run == small else 36000)
        # The two torch archives use different filenames and metadata. Compare the
        # packed tensor storage itself, including padding, without loading torch.
        with ZipFile(run / "predictions.pt") as saved:
            storage, = [n for n in saved.namelist() if "/data/" in n]
            with saved.open(storage) as data:
                storage_hash = hashlib.file_digest(data, "sha256").hexdigest()
            size = saved.getinfo(storage).file_size
        reference = read(run / "compare-stored.json")
        assert reference["identical"] and reference["bitwise_recordings"] == 16
        results.append(dict(source=str(run.relative_to(archive)), command_sha256=digest(run / "command.json"),
                            recorded_comparison_sha256=digest(run / "compare-stored.json"),
                            allocated_peak_gib=read(run / "memory.json")["allocated_peak"],
                            storage_bytes=size, storage_sha256=storage_hash))
    assert results[0]["storage_bytes"] == results[1]["storage_bytes"] > 0
    assert results[0]["storage_sha256"] == results[1]["storage_sha256"]
    names = {p.name for p in (small / "rttm").glob("*.rttm")}
    assert len(names) == 16 and names == {p.name for p in (lean / "rttm").glob("*.rttm")}
    assert all(digest(small / "rttm" / n) == digest(lean / "rttm" / n) for n in names)
    assert read(small / "score.json") == read(lean / "score.json")
    return results


def main():
    reg = here.parent / "nemo-phase-followup/card-gpu/registration.json"
    registration = read(reg)
    jobs = [job for job in registration["jobs"] if job["channel"] in {"nsf-sc", "nsf-mhm"}]
    expected = {(s, c, l) for s in ("cu12", "cu13") for c in ("nsf-sc", "nsf-mhm")
                for l in ("30.4", "1.04", "0.64", "0.32")}
    assert len(jobs) == len(expected) and {(j["stack"], j["channel"], j["latency"]) for j in jobs} == expected
    native = [check_run(job, registration) for job in jobs]
    equivalence = archive / "outputs/nemotron-equivalence-20261202"
    pairs = []
    for stack in ("cu13", "cu12"):
        for latency in ("30.4", "1.04"):
            prefix = f"nsf-sc-{latency}-{stack}"
            default, lean = (equivalence / (prefix + suffix) for suffix in ("-default", "-patch"))
            compared = equivalence / f"compare-{prefix}-default-vs-patch.json"
            previous = read(compared)
            assert previous["identical"] and previous["bitwise_recordings"] == 160
            assert read(default / "score.json") == read(lean / "score.json")
            names = {p.name for p in (default / "rttm").glob("*.rttm")}
            assert len(names) == 160 and names == {p.name for p in (lean / "rttm").glob("*.rttm")}
            assert all(digest(default / "rttm" / name) == digest(lean / "rttm" / name) for name in names)
            pairs.append(dict(stack=stack, latency=latency, matched_rttms=len(names),
                              archived_posterior_comparison_sha256=digest(compared),
                              allocated_peak_gib=[read(d / "memory.json")["allocated_peak"] for d in (default, lean)]))
    receipt = dict(registration_sha256=digest(reg), native_runs=native, native_vs_lean=pairs,
                   ami_sdm_cu13_30_4_reduced_budget_vs_lean=ami_routes(),
                   scope="Archived inference; freshly checked command, inputs, RTTMs and score files. "
                         "No new inference or Strict decision.")
    (here / "nemo-vram.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
