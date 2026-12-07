"""Check which registered native Nemotron batches already fit the 16 GB host."""
from functools import cache
import hashlib
import json
from pathlib import Path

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
                   scope="Archived inference; freshly checked command, inputs, RTTMs and score files. "
                         "No new inference or Strict decision.")
    (here / "nemo-vram.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
