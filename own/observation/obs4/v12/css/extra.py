"""Check additional manifests and cross-session dependence."""

from itertools import combinations
from prepare import ROOT, HERE, digest, save, checks
from pathlib import Path
import json


def main():
    rows = json.loads((HERE / "css.json").read_text())
    events = json.loads((HERE / "utterances.json").read_text())
    uids = {e["uid"] for e in events}
    speakers = {e["speaker"] for e in events}
    hashes = {e["source_sha"] for e in events} | {r["sha"][0] for r in rows}
    out = {}
    union = set()
    for name in ("grow", "shift", "fresh", "synth_test", "synth_confirm", "stress"):
        f = (
            ROOT
            / {
                "grow": "v9/configs/grow.json",
                "shift": "v9/configs/shift.json",
                "fresh": "v11/configs/fresh.json",
                "synth_test": "data/splits/synth_test.jsonl",
                "synth_confirm": "data/splits/synth_confirm.jsonl",
                "stress": "data/manifests/stress.jsonl",
            }[name]
        )
        digest(f)
        recs = (
            json.loads(f.read_text())
            if f.suffix == ".json"
            else [json.loads(l) for l in f.read_text().splitlines()]
        )
        ids = speakers.intersection(s for r in recs for s in r["spk"])
        common = uids.intersection(Path(p).stem for r in recs for p in r["paths"])
        same = hashes.intersection(h for r in recs for h in r["sha"])
        assert len(same) == len(common)
        if name == "grow":
            assert not ids and not common
        else:
            union.update(common)
        out[name] = dict(
            records=len(recs),
            speakers=len(ids),
            uids=len(common),
            events=sum(t["uid"] in common for t in events),
        )
    out["eval_union"] = dict(
        distinct=len(union),
        events=sum(t["uid"] in union for t in events),
        unseen=sorted(uids - union),
    )
    print({k: len(v) for k, v in out["eval_union"].items() if k == "unseen"})
    out["eval_union"]["unseen_count"] = len(out["eval_union"].pop("unseen"))
    shared = []
    for a, b in combinations(rows, 2):
        sources = lambda row: {e["uid"] for e in events if e["id"] == row["id"]}
        shared.append(
            dict(
                a=a["id"],
                b=b["id"],
                speakers=len(set(a["spk"]) & set(b["spk"])),
                sources=len(sources(a) & sources(b)),
            )
        )
    print(
        out,
        "pairs with shared source",
        sum(bool(s["sources"]) for s in shared),
        "speaker",
        sum(bool(s["speakers"]) for s in shared),
    )
    out["shared"] = shared
    save(HERE / "extra.json", json.dumps(out, indent=2) + "\n")
    digest(HERE / "extra.py")
    digest(HERE / "ALIGNMENT_SHA256SUMS")
    save(HERE / "EXTRA_SHA256SUMS", "".join(f"{h}  {p}\n" for p, h in checks.items()))


if __name__ == "__main__":
    main()
