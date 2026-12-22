"""Extension cohort locked independently of inference. Every file contributes its center."""

from pathlib import Path
import soundfile as sf, json, hashlib
from data.freeze import root


def digest(f):
    with open(f, "rb") as src:
        h = hashlib.sha256()
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze():
    labels = Path(
        "/home/yereum/baseline-backup-20261125-zHoBz4/snapshot/data_external/alimeeting_test/alignment"
    )
    rows = []
    used = set()
    for split in Path("data/splits").glob("*.jsonl"):
        for l in split.read_text().splitlines():
            r = json.loads(l)
            used.update(r["sha"] + [r["id"], *r["spk"]])
    for f in sorted((root / "alimeeting-far-8ch").glob("*.wav")):
        key = "_".join(f.stem.split("_")[:2])
        rttm = labels / (key + ".rttm")
        speakers = sorted(set(l.split()[7] for l in rttm.read_text().splitlines() if l))
        info = sf.info(f)
        assert (
            info.samplerate == 16000 and info.channels == 8 and 1 < len(speakers) <= 8
        )
        sha = digest(f)
        assert used.isdisjoint([key, sha, *speakers])
        rows.append(
            dict(
                id="ali_" + key,
                paths=[str(f)],
                sha=[sha],
                room=key.split("_")[0],
                annot=str(rttm),
                refsha=digest(rttm),
                spk=speakers,
                start=(info.frames // 7680 - 32) * 3840,
                blocks=64,
            )
        )
    assert (
        len(rows)
        == len({r["id"] for r in rows})
        == len({r["sha"][0] for r in rows})
        == 20
    )
    path = Path("data/manifests/ali.json")
    txt = json.dumps(rows, indent=2)
    if path.exists():
        assert path.read_text() == txt
    else:
        path.write_text(txt)
    Path("configs/ali.sha256").write_text(digest(path) + "  " + str(path) + "\n")
    print(
        len(rows),
        len(set(r["room"] for r in rows)),
        len(set(s for r in rows for s in r["spk"])),
    )


if __name__ == "__main__":
    freeze()
