"""AMI Array1. Verify existing audio/word-level references without model access."""

import os, hashlib, json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import soundfile as sf

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
P = ROOT.parents[2]
S = Path.home() / "speech-official-XyMSS1/src/ami"
M = P / "ami-test-data/amicorpus/ami_public_manual_1.6.2"
checks = {}


def sha(p):
    with open(p, "rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
        return h.hexdigest()


def lock(p):
    checks[p] = sha(p)
    return checks[p]


def write(p, data):
    if p.exists():
        assert p.read_text() == data, f"freeze mismatch {p}"
    else:
        p.write_text(data)


def exposure():
    exclude = set()
    files = [
        *sorted((ROOT / "data/splits").glob("*.jsonl")),
        ROOT / "data/manifests/stress.jsonl",
        ROOT / "data/manifests/ali.json",
        *[(ROOT / "v9/configs" / (k + ".json")) for k in ["train", "dev", "test"]],
    ]
    for f in files:
        lock(f)
        for r in (
            json.loads(f.read_text())
            if f.suffix == ".json"
            else map(json.loads, f.read_text().splitlines())
        ):
            exclude.update(
                [r["id"], *r["spk"], *r["sha"], r.get("refsha"), *r.get("paths", [])]
            )
            assert "ES2004" not in str(r) and "ES2008" not in str(r)
    return exclude


def meeting(mid, split, audio):
    xml = M / "corpusResources/meetings.xml"
    lock(xml)
    meta = ET.parse(xml).find(f".//meeting[@observation='{mid}']")
    mapping = {
        e.get("nxt_agent"): e.get("global_name") for e in meta.findall("speaker")
    }
    ids = [mapping[k] for k in "ABCD"]
    assert len(set(ids)) == 4
    ref = S / "only_words/rttms" / split / (mid + ".rttm")
    uem = S / "uems" / split / (mid + ".uem")
    lock(uem)
    paths = [audio / mid / "audio" / f"{mid}.Array1-{i:02d}.wav" for i in range(1, 9)]
    n = sf.info(paths[0]).frames
    uid, ch, a, b = uem.read_text().split()
    assert uid == mid and ch == "1" and float(a) == 0 and abs(float(b) * 16000 - n) < 1
    rms = []
    for p in paths:
        info = sf.info(p)
        assert (info.samplerate, info.channels, info.frames) == (16000, 1, n)
        count = sq = 0
        for z in sf.blocks(p, blocksize=65536):
            count += len(z)
            sq += z @ z
        assert count == n and np.isfinite(sq) and sq > 0
        rms.append(round(float((sq / n) ** 0.5), 7))
    y = np.zeros(((n + 159) // 160, 4), bool)
    rows = ref.read_text().splitlines()
    for l in rows:
        t = l.split()
        assert t[:3] == ["SPEAKER", mid, "1"]
        st = float(t[3])
        en = st + float(t[4])
        assert 0 <= st < en <= n / 16000
        y[
            int(np.ceil(st * 100 - 0.5)) : int(np.ceil(en * 100 - 0.5)), ids.index(t[7])
        ] = 1
    assert all(y.any(0))
    w = np.zeros_like(y)
    missing = 0
    for i, k in enumerate("ABCD"):
        word = M / "words" / f"{mid}.{k}.words.xml"
        lock(word)
        for e in ET.parse(word).iter("w"):
            if e.get("punc") == "true":
                continue
            if "starttime" not in e.attrib or "endtime" not in e.attrib:
                missing += 1
                continue
            st = float(e.attrib["starttime"])
            en = float(e.attrib["endtime"])
            w[int(np.ceil(st * 100 - 0.5)) : int(np.ceil(en * 100 - 0.5)), i] = 1
    counts = np.bincount(y.sum(1), minlength=5).tolist()
    return dict(
        id=mid,
        spk=ids,
        room="AMI_Edinburgh",
        paths=list(map(str, paths)),
        annot=str(ref),
        frames=n,
        sha=[lock(p) for p in paths],
        refsha=lock(ref),
    ), dict(
        id=mid,
        official=split,
        seconds=n / 16000,
        rms=rms,
        reference_turns=len(rows),
        ref_frames=y.sum(0).tolist(),
        count_frames=counts,
        overlap_s=sum(counts[2:]) / 100,
        missing_xml_times=missing,
        word_xml_diff=int((w != y).sum()),
    )


def main():
    assert not os.getenv("CUDA_VISIBLE_DEVICES")
    exclude = exposure()
    records = []
    audit = []
    for mid, split, audio in [
        ("ES2004a", "test", P / "ami-test-data/amicorpus"),
        ("ES2008a", "train", P / "practice/datasets/ami_meeting_corpus/amicorpus"),
    ]:
        r, stats = meeting(mid, split, audio)
        labels = [r["id"], *r["spk"], *r["sha"], *r["paths"], r["refsha"]]
        assert len(set(labels)) == len(labels) and exclude.isdisjoint(labels)
        exclude.update(labels)
        records.append(r)
        audit.append(stats)
    for filename, data in [("ami.json", records), ("integrity.json", audit)]:
        path = D / filename
        write(path, json.dumps(data, indent=2) + "\n")
        lock(path)
    lock(Path(__file__).resolve())
    write(D / "SHA256SUMS", "".join(f"{h}  {p}\n" for p, h in checks.items()))
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
