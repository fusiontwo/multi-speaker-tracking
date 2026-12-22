"""Source reuse is counted by FLAC digest, recording reuse by WAV digest."""

from recount import BASE, OUT, Path, digest, json
from itertools import combinations
from collections import Counter


def read(path):
    p = BASE / path
    return (
        json.loads(p.read_text())
        if p.suffix == ".json"
        else [json.loads(x) for x in p.read_text().splitlines()]
    )


def main():
    rows = read("v14/ov30/ov30.json")
    events = read("v14/ov30/utterances.json")
    assert {r["id"] for r in rows} == {f"ov30_{i:02}" for i in range(1, 10)}
    participants = {t["speaker"] for t in events}
    by_rec = {
        r["id"]: {t["source_sha"] for t in events if t["id"] == r["id"]} for r in rows
    }
    sha = {r["sha"][0] for r in rows}
    assert len(sha) == 9
    speakers = {r["id"]: set(r["spk"]) for r in rows}
    hist = Counter(t["source_sha"] for t in events)
    uid = {t["uid"]: t["source_sha"] for t in events}
    assert len(hist) == len(uid)
    for r in rows:
        mid = r["id"]
        folder = Path(r["paths"][0]).parents[1]
        assert (
            folder.parent.name == "OV30" and f"_session{int(mid[-2:])}_" in folder.name
        )
        source = folder / "transcription/meeting_info.txt"
        assert [
            l.split()[3] for l in source.read_text().splitlines()[1:] if l.strip()
        ] == [t["uid"] for t in events if t["id"] == mid]
    for key, h in uid.items():
        speaker, chapter, _ = key.split("-")
        src = (
            Path.home()
            / "speech-official-XyMSS1/data/librispeech-spatex-train/LibriSpeech/test-clean"
            / speaker
            / chapter
            / (key + ".flac")
        )
        assert digest(src) == h
    prior = read("v12/css/utterances.json")
    assert not sha.intersection(r["sha"][0] for r in read("v12/css/css.json"))

    def overlap(hashes, names):
        common = hist.keys() & hashes
        return dict(
            utterances=len(common),
            events=sum(hist[k] for k in common),
            speakers=len(participants & names),
        )

    out = dict(
        events=len(events),
        unique=len(hist),
        speakers=len(participants),
        pairs_shared_source=sum(
            bool(a & b) for a, b in combinations(by_rec.values(), 2)
        ),
        pairs_shared_speaker=sum(
            bool(a & b) for a, b in combinations(speakers.values(), 2)
        ),
    )
    prior_h = {t["source_sha"] for t in prior}
    prior_s = {t["speaker"] for t in prior}
    out["v12_css"] = overlap(prior_h, prior_s)
    out["v12_same_number_prior_events"] = sum(
        any(
            k["session"] == t["session"] and k["source_sha"] == t["source_sha"]
            for k in prior
        )
        for t in events
    )
    names = set()
    files = set()
    for f in [
        "data/splits/synth_test.jsonl",
        "data/splits/synth_confirm.jsonl",
        "data/manifests/stress.jsonl",
        "v9/configs/shift.json",
        "v11/configs/fresh.json",
    ]:
        rows = read(f)
        names.update(s for r in rows for s in r["spk"])
        files.update(k for r in rows for k in r["sha"])
    out["earlier_synthetic"] = overlap(files, names)
    out["synthetic_and_css_union"] = overlap(files | prior_h, names | prior_s)
    for f in [
        "data/splits/synth_train.jsonl",
        "data/splits/synth_dev.jsonl",
        "v12/forced/train.json",
        "v12/forced/dev.json",
        "data/splits/real_test.jsonl",
    ]:
        rows = read(f)
        x = {s for r in rows for s in r["spk"]}
        k = {h for r in rows for h in r["sha"]}
        assert not x & participants and not k & (sha | hist.keys())
    (OUT / "exposure.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
