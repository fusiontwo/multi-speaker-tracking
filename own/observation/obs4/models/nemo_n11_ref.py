"""Freeze WOLF proxy references and source hashes. No predictions accessed."""

from pathlib import Path
import hashlib
import json
import numpy as np

root = Path("../../../uma16-data-gen/data")
night = root / "N11_2026-12-12"
program = root / "programs/wolf_2"
out = Path("results/raw")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run():
    candidates = sorted((night / "episodes").glob("A*"))
    qc_status = {e.name: read(e / "qc.json")["verdict"] for e in candidates}
    ep = next(e for e in candidates if qc_status[e.name] == "pass")
    assert ep.name == "A3"
    qc = read(ep / "qc.json")
    episode = read(ep / "episode.json")
    prog = read(program / "program.json")
    mapping = read(night / "plan.json")["A"]["slots"]
    assert episode["program_sha256"] == prog["sha256"] and not episode["gains"]
    assert {s: p for s, p, _ in episode["ring"]} == mapping
    assert {slot["slot"]: slot["participant"] for slot in qc["slots"]} == mapping
    assert (
        sorted(mapping.values())
        == sorted(p["id"] for p in prog["participants"])
        == list("ABCDEFGHIJ")
    )
    assert prog["source"]["wolf"] == "wolf_2"
    n = qc["capture_frames"]
    center = np.arange((n + 159) // 160) * 160 + 80
    mask = np.ones(len(center), bool)
    y = np.zeros((len(center), 10), bool)
    ids = []
    for k, slot in enumerate(sorted(qc["slots"], key=lambda s: s["slot"])):
        ids.append(slot["participant"])
        p = next(p for p in prog["participants"] if p["id"] == slot["participant"])
        start, end = p["markers_s"]
        rate = (slot["end"]["frame"] - slot["start"]["frame"]) / (end - start)
        a = slot["start"]["frame"] + (prog["content_start_s"] - start) * rate
        mask &= (center >= a) & (center < a + prog["content_len_s"] * rate)
        for left, r, active in p["segments_s"]:
            assert active
            i, j = np.searchsorted(center, a + np.array([left, r]) * rate)
            y[i:j, k] = True
    np.savez(out / "nemo_N11_ref.npz", mask=mask, y=y[mask], ids=ids)
    files = [
        ep / "episode.json",
        ep / "qc.json",
        night / "plan.json",
        program / "program.json",
        *sorted(ep.glob("*.wv")),
    ]
    metadata = dict(
        episode=str(ep.resolve()),
        qc_status=qc_status,
        frames=n,
        ids=ids,
        mask_count=int(mask.sum()),
        segments=sum(len(p["segments_s"]) for p in prog["participants"]),
        proxy="10 ms headset energy VAD in recover16/program.py wolf()",
        hashes={str(path.resolve()): digest(path) for path in files},
    )
    (out / "nemo_N11_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata)


if __name__ == "__main__":
    run()
