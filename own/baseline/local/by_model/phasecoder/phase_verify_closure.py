"""Verify exported parameters, Adam step counters, draw counts and frozen registered totals."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def state(folder, record):
    step = record["last_local_step"]
    weight = folder / f"weights-{step}.npz"
    resume = folder / "resume.npz"
    absolute = step + (21504 if folder.name in ("transfer", "distilled") else 0)
    with np.load(weight) as w, np.load(resume) as r:
        names = list(r["__names__"])
        count = sum(k.startswith("[0]") for k in names)
        if count != len(w["__names__"]):
            raise ValueError(f"Incomplete weight export at {folder}")
        for i, key in enumerate(w["__names__"]):
            assert "[0]" + key == names[i]
            np.testing.assert_array_equal(r[f"{i:04d}"], w[f"{i:04d}"])
        for key in ("[1][0].count", "[2]"):
            assert int(r[f"{names.index(key):04d}"]) == absolute
        nparams = sum(w[f"{i:04d}"].size for i in range(count))
        assert nparams == 1533253
    return dict(
        parameters=nparams,
        optimizer_counter=absolute,
        weight_sha256=digest(weight),
        resume_sha256=digest(resume),
        sampled_inputs=record["samples"],
    )


def verify(root):
    base = root.parents[1]
    old = root.parent / "completion-20261212"
    hashes = (old / "SHA256SUMS").read_text().splitlines()
    for item in hashes:
        expected, name = item.split(maxsplit=1)
        if digest(base / name) != expected:
            raise ValueError(f"Frozen file changed: {name}")
    ledger = load_csv(base / "evidence/ledgers/PRACTICAL_REPRODUCTION_LEDGER.csv")
    assert len(ledger) == len({r["condition_id"] for r in ledger}) == 126
    practical = sum(r["practical_status"] == "PRACTICAL PASS" for r in ledger)
    strict = sum(r["strict_status"] == "PASS" for r in ledger)
    cards = load_csv(old / "nemotron-card.csv")
    assert len({(r["condition_id"], r["metric"]) for r in cards}) == len(cards) == 140
    measured = [r for r in cards if r["measured"]]
    within = sum(r["numerical_pass"] == "True" for r in measured)
    assert (len(hashes), practical, strict, len(measured), within) == (
        263,
        69,
        35,
        88,
        80,
    )
    training = json.loads((root / "exposure.json").read_text())["training"]
    return dict(
        frozen_sha256_verified=len(hashes),
        practical=practical,
        strict=strict,
        registered=len(ledger),
        nemotron_measured=len(measured),
        nemotron_within=within,
        remaining_cells=len(cards) - len(measured),
        models={k: state(root / k, v) for k, v in training.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(verify(args.folder.resolve()), indent=2) + "\n")
