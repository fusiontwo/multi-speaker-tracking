"""Bind all accessible Table 1 trials to the pinned waveform and RTTM bytes and export usable NeMo manifests."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import tempfile

BASE = Path(__file__).resolve().parents[3]
ASSETS = (BASE / ".artifacts").resolve()
AUDIT = BASE / "audit/priority-20261210"
DATA = ASSETS / "data"
CONDITIONS = {
    "AliMeeting Test Near": "ali-near",
    "AliMeeting Test Far": "ali-far",
    "AMI Test MHM": "ihm",
    "AMI Test SDM": "sdm",
    "NOTSOFAR1 MHM": "nsf-mhm",
    "NOTSOFAR1 SC": "nsf-sc",
}


@lru_cache(maxsize=None)
def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_audio(path):
    # The shared /dev/shm mount may be private to the current process. Resolve the recorded disk relocation.
    p = path.resolve()
    if p.is_file():
        return p
    if p.is_relative_to("/dev/shm"):
        rel = p.relative_to("/dev/shm")
        staging = ASSETS / "staging/shm-relocated"
        location = json.loads((staging / "RELOCATED.json").read_bytes()).get(rel.parts[0])
        if location:
            candidate = Path(location["disk"]).joinpath(*rel.parts[1:]).resolve()
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(path)


def expected_inputs(code):
    ali = DATA / "nemotron-eval"
    if code in ("ihm", "sdm"):
        rows = json.loads((DATA / "ami/manifest.json").read_bytes())
        return {
            r["session"]: (
                r["sha256"],
                ASSETS / "src/forced/AMI/test" / (r["session"] + ".rttm"),
                r["frames"],
            )
            for r in rows
            if r["channel"] == code
        }
    source = ali / {"nsf-mhm": "mhm.json", "ali-near": "ali-mhm.json"}.get(code, "manifest.json")
    rows = {r["session"]: r for r in json.loads(source.read_bytes()) if r["condition"] == code}
    for r in rows.values():
        assert hash_file(Path(r["ref"]).resolve()) == r["reference_sha256"]
    return {uid: (r["sha256"], Path(r["ref"]), r["frames"]) for uid, r in rows.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export", type=Path, help="new directory for per-condition JSONLs and recording aliases"
    )
    args = p.parse_args()
    table = json.loads((AUDIT / "nemotron-table1.json").read_bytes())
    reports = {}
    manifests = {}
    for dataset, code in CONDITIONS.items():
        gold = expected_inputs(code)
        files = {}
        conditions = [c for c in table if c["dataset"] == dataset]
        for cell in conditions:
            for run in cell["measured"]:
                manifest = BASE / run["path"] / "audio.jsonl"
                assert hash_file(manifest.resolve()) == run["manifest_sha256"]
                rows = [json.loads(line) for line in manifest.read_text().splitlines()]
                assert (
                    len(rows) == len(gold)
                    and {Path(r["audio_filepath"]).stem for r in rows} == gold.keys()
                )
                for row in rows:
                    uid = Path(row["audio_filepath"]).stem
                    wave = resolve_audio(Path(row["audio_filepath"]))
                    ref = Path(row["rttm_filepath"]).resolve()
                    digest, expected_ref, frames = gold[uid]
                    assert hash_file(wave) == digest and hash_file(ref) == hash_file(
                        expected_ref.resolve()
                    )
                    assert (
                        row["offset"] == 0
                        and abs(row["duration"] - frames / 16000) < 0.001
                        and not row.get("uem_filepath")
                    )
                    if uid not in files:
                        files[uid] = (wave, ref, frames)
        assert len(conditions) == 3 and all(len(c["measured"]) == 2 for c in conditions)
        manifests[code] = files
        receipts = {
            uid: [hash_file(wave), hash_file(ref), frames] for uid, (wave, ref, frames) in files.items()
        }
        reports[code] = dict(
            trials=len(files),
            waveforms=len({v[0] for v in receipts.values()}),
            runs=sum(len(c["measured"]) for c in conditions),
            trials_sha256=hashlib.sha256(json.dumps(receipts, sort_keys=True).encode()).hexdigest(),
        )
    # Verify original close-talk microphones independently of the receipt for their local mixes.
    lock = json.loads((BASE / "locks/nsf-close.json").read_bytes())
    recordings = set()
    for item in lock["files"]:
        rel = Path(item["rfilename"])
        wave = resolve_audio(DATA / "nsf-close" / rel)
        assert wave.stat().st_size == item["size"] and hash_file(wave) == item["lfs"]["sha256"]
        recordings.add(rel.parent.parent.name)
    assert len(lock["files"]) == 379 and len(recordings) == reports["nsf-mhm"]["waveforms"]
    reports["nsf-mhm"]["headset_inputs"] = dict(
        source=lock["id"],
        revision=lock["sha"],
        files_verified=len(lock["files"]),
        meetings=len(recordings),
        manifest_sha256=hash_file(BASE / "locks/nsf-close.json"),
    )
    if args.export:
        destination = args.export.resolve()
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            source = Path(temp) / "export"
            source.mkdir()
            for code, files in manifests.items():
                directory = source / code
                directory.mkdir()
                with (directory / "audio.jsonl").open("w") as stream:
                    for uid, (wave, ref, frames) in files.items():
                        # Cache entries can be named only by hash. Read the actual codec from the header.
                        with wave.open("rb") as f:
                            magic = f.read(4)
                        suffix = {b"RIFF": ".wav", b"fLaC": ".flac"}[magic]
                        alias = directory / (uid + suffix)
                        alias.symlink_to(wave)
                        row = dict(
                            audio_filepath=str(destination / code / alias.name),
                            rttm_filepath=str(ref),
                            offset=0,
                            duration=frames / 16000,
                            label="infer",
                            text="-",
                        )
                        stream.write(json.dumps(row) + "\n")
            source.rename(destination)
    out = AUDIT / "nemotron-inputs.json"
    temp = out.with_suffix(".pending")
    temp.write_text(json.dumps(reports, indent=2) + "\n")
    temp.replace(out)


if __name__ == "__main__":
    main()
