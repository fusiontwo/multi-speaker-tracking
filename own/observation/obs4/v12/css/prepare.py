"""Freeze the specified LibriCSS split and verify evidence provenance, without scoring."""

from pathlib import Path
import hashlib, json, os
from collections import Counter
from decimal import Decimal
import soundfile as sf
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB = ROOT.parents[2] / "practice/datasets/libri_css/exp/data-orig/for_release"
LS = (
    Path.home()
    / "speech-official-XyMSS1/data/librispeech-spatex-train/LibriSpeech/test-clean"
)
checks = {}


def digest(p):
    if p not in checks:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        checks[p] = h.hexdigest()
    return checks[p]


def save(p, data):
    if p.exists():
        assert p.read_text() == data, p
    else:
        p.write_text(data)
    digest(p)


def gather(i, cond):
    (folder,) = (LIB / cond).glob(f"*_session{i}_actual*")
    wav = folder / "record/raw_recording.wav"
    source = folder / "transcription/meeting_info.txt"
    digest(source)
    idx = f"css{i:02}"
    ref = HERE / (idx + ".rttm")
    info = sf.info(wav)
    assert info.samplerate == 16000 and info.channels == 7
    sq = np.zeros(7)
    n = 0
    for a in sf.blocks(wav, blocksize=65536):
        n += len(a)
        sq += np.einsum("ij,ij->j", a, a)
    assert n == info.frames and (sq > 0).all() and np.isfinite(sq).all()
    rows = [s.split("\t")[:4] for s in source.read_text().splitlines()[1:] if s.strip()]
    ids = sorted({s[2] for s in rows})
    assert len(ids) == 8
    y = np.zeros(((n + 159) // 160, 8), bool)
    rttm = []
    items = []
    for a, b, k, uid in rows:
        st = Decimal(a)
        end = Decimal(b)
        sid, chapter, number = uid.split("-")
        assert k == sid and 0 <= st < end <= Decimal(n) / 16000
        fl = LS / sid / chapter / (uid + ".flac")
        assert fl.is_file()
        items.append(
            dict(
                id=idx,
                session=i,
                condition=cond,
                start=a,
                end=b,
                speaker=k,
                uid=uid,
                source_sha=digest(fl),
            )
        )
        rttm.append(f"SPEAKER {idx} 1 {a} {end - st:.6f} <NA> <NA> {k} <NA> <NA>\n")
        y[
            int(np.ceil(float(a) * 100 - 0.5)) : int(
                np.ceil((float(a) + float(end - st)) * 100 - 0.5)
            ),
            ids.index(k),
        ] = 1
    save(ref, "".join(rttm))
    out = dict(
        id=idx,
        room="LibriCSS",
        spk=ids,
        paths=[str(wav)],
        frames=n,
        annot=str(ref),
        sha=[digest(wav)],
        refsha=digest(ref),
    )
    stats = dict(
        id=idx,
        session=i,
        condition=cond,
        seconds=n / 16000,
        rows=len(rows),
        ref_s=y.sum() / 100,
        overlap_s=(y.sum(1) > 1).sum() / 100,
        counts=np.bincount(y.sum(1)).tolist(),
        rms=(sq / n) ** 0.5,
    )
    stats["rms"] = stats["rms"].tolist()
    return out, items, stats


def audit(items, records):
    uid = Counter(t["uid"] for t in items)
    ids = {t["speaker"] for t in items}
    hashes = {t["source_sha"] for t in items}
    raw = {r["sha"][0] for r in records}
    assert len(raw) == 9
    out = dict(
        utterances=len(items),
        distinct=len(uid),
        unique_sha=len(hashes),
        speakers=len(ids),
        repeated={k: v for k, v in uid.items() if v > 1},
    )
    comparisons = {}
    for f in [
        *sorted((ROOT / "data/splits").glob("*.jsonl")),
        ROOT / "data/manifests/stress.jsonl",
        ROOT / "data/manifests/ali.json",
        *(ROOT / "v9/configs" / (k + ".json") for k in ["train", "dev", "test"]),
        ROOT / "v11/ami/ami.json",
    ]:
        digest(f)
        rows = (
            json.loads(f.read_text())
            if f.suffix == ".json"
            else [json.loads(l) for l in f.read_text().splitlines()]
        )
        speakers = {s for r in rows for s in r["spk"]}
        utt = {Path(p).stem for r in rows for p in r["paths"]}
        files = {h for r in rows for h in r["sha"]}
        assert raw.isdisjoint(files)
        common = uid.keys() & utt
        stats = dict(
            speakers=sorted(ids & speakers),
            utterances=len(common),
            events=sum(uid[k] for k in common),
            hashes=len(hashes & files),
            by_session={
                r["id"]: sum(t["id"] == r["id"] and t["uid"] in common for t in items)
                for r in records
            },
        )
        comparisons[str(f.relative_to(ROOT))] = stats
        if "train" in f.stem or "dev" in f.stem:
            assert not common and not stats["speakers"] and not stats["hashes"]
    out["exposure"] = comparisons
    return out


def main():
    assert not os.getenv("CUDA_VISIBLE_DEVICES")
    records = []
    items = []
    logs = []
    for i, cond in enumerate(["0L", "OV20", "OV40"] * 3, 1):
        row, events, stat = gather(i, cond)
        records.append(row)
        items += events
        logs.append(stat)
    audit_log = audit(items, records)
    for p, content in [
        ("css.json", records),
        ("utterances.json", items),
        ("integrity.json", logs),
        ("exposure.json", audit_log),
    ]:
        save(HERE / p, json.dumps(content, indent=2) + "\n")
    digest(Path(__file__).resolve())
    save(HERE / "SHA256SUMS", "".join(f"{h}  {p}\n" for p, h in checks.items()))
    print(
        digest(HERE / "css.json"),
        sum(r["seconds"] for r in logs),
        sum(r["overlap_s"] for r in logs),
    )
    print({k: v for k, v in audit_log.items() if k not in ("exposure", "repeated")})
    print(
        [
            (p, len(v["speakers"]), v["utterances"], v["events"])
            for p, v in audit_log["exposure"].items()
            if v["speakers"] or v["events"]
        ]
    )


if __name__ == "__main__":
    main()
