"""Additional utterance-disjoint confirmatory split for adaptations after probe scores."""

from data.scenes import *
from data.freeze import root, digest

if __name__ == "__main__":
    rng = np.random.default_rng(917)
    used = {
        p
        for s in ("train", "dev", "test")
        for r in manifest("synth", s)
        for p in r["sha"]
    }
    forbidden = {
        p for s in ("train", "dev") for r in manifest("synth", s) for p in r["spk"]
    }
    files = sorted(
        (root / "librispeech-spatex-train/LibriSpeech/test-clean").glob("*/*/*.flac")
    )
    rng.shuffle(files)
    rows = []
    lst = []
    for f in files:
        if sf.info(f).frames < 92160 or f.parent.parent.name in forbidden:
            continue
        if lst and lst[0].parent.parent == f.parent.parent:
            continue
        sha = digest(f)
        if sha in used:
            continue
        used.add(sha)
        lst.append(f)
        if len(lst) == 2:
            rows.append(
                dict(
                    id=f"confirm{len(rows):05}",
                    seed=int(rng.integers(2**31)),
                    paths=list(map(str, lst)),
                    sha=[digest(q) for q in lst],
                    spk=[p.parent.parent.name for p in lst],
                    room=f"confirm_{len(rows)}",
                    radius=0.065,
                )
            )
            lst = []
        if len(rows) == 256:
            break
    assert len(rows) >= 128
    rows = rows[: len(rows) // 16 * 16]
    print(len(rows), len({s for r in rows for s in r["spk"]}))
    dest = Path("data/splits/synth_confirm.jsonl")
    content = "".join(json.dumps(r) + "\n" for r in rows)
    if dest.exists():
        assert dest.read_text() == content
    else:
        dest.write_text(content)
    Path("data/splits/confirm.sha256").write_text(f"{digest(dest)}  {dest}\n")
    with Pool(2) as pool:
        pool.map(
            shard,
            [
                ("confirm", i, rows[16 * i : 16 * i + 16], mode)
                for mode in ["audio", "maps"]
                for i in range(len(rows) // 16)
            ],
        )
