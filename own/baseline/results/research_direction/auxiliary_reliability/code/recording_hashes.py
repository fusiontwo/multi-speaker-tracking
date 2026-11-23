"""Fingerprint local raw captures, dry stems and supplementary reference devices."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

from context import OUT, PRE, SPRINT, load
from auxlib import digest


def main():
    items = {}

    def add(path, dataset, sid, role, expected=None):
        p = Path(path)
        if p in items and role != items[p]["role"]:
            raise ValueError(f"Input has conflicting roles: {p}")
        items[p] = dict(path=str(p), dataset=dataset, session=sid, role=role, archived=expected)

    source = load(PRE / "recordings.json")
    for sid, r in source.items():
        if r["dataset"] == "libricss":
            add(r["raw"][0], "libricss", sid, "array", r["raw_sha"][0])
            add(r["stem"], "libricss", sid, "mapped_dry_stems", r["stem_sha"])
    inventory = pd.concat(
        [pd.read_csv(OUT / "meeting_inventory.csv"), pd.read_csv(OUT / "official_train_inventory.csv")]
    )
    devices = {
        r["session"]: r["files"]
        for r in load(SPRINT / "audio_cohort.json") + load(SPRINT / "protected_primary/train_audio.json")
    }
    for r in inventory.itertuples():
        for i, p in enumerate(devices[r.session]):
            previous = source.get(r.session, {}).get("raw_sha")
            add(p, "notsofar", r.session, "array", previous[i] if previous else None)
        for p in r.wearables.split("|"):
            add(p, "notsofar", r.session, "wearable")
        d = Path(r.microphone).parents[1]
        add(d / "gt_transcription.json", "notsofar", r.session, "transcript", r.transcript_sha256)
        add(d / "devices.json", "notsofar", r.session, "device_metadata")
    cross = pd.read_csv(OUT / "crossview_real.csv").dropna(subset=["other_capture"])
    for r in cross[["session", "other_capture"]].drop_duplicates().itertuples():
        add(r.other_capture, "notsofar", r.session, "independent_far_reference")

    def measure(p):
        item = items[p]
        checksum = digest(p)
        assert not item["archived"] or item["archived"] == checksum, p
        return dict(**item, bytes=p.stat().st_size, sha256=checksum)

    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(measure, sorted(items)))
    pd.DataFrame(rows).to_csv(OUT / "recording_sha256.csv", index=False)


if __name__ == "__main__":
    main()
