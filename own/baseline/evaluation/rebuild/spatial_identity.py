"""Replay both author branches on six LibriCSS dev and sixteen held-out NOTSOFAR excerpts."""

import argparse
import json
from pathlib import Path
import time
from baselines.spatiospectral_diarization.run import audio, load, predict


def cohort(manifest, roster):
    test = sorted({r["session"] for r in json.loads(roster.read_text())})[::5]
    items = {}
    for r in map(json.loads, manifest.open()):
        if r["dataset"] == "libricss" and r["split"] == "dev":
            rec = r["recordings"][0]
        elif (
            r["dataset"] == "notsofar" and r["split"] == "test" and r["session"] in test
        ):
            rec = next(x for x in r["recordings"] if x["recording"] == "mc_plaza_0")
        else:
            continue
        items[r["session"]] = (r, rec)
    if len(items) != 22 or len(test) != 16:
        raise ValueError("Unexpected evaluation cohort")
    return sorted(items.items())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "roster", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument(
        "--stage-mono",
        action="store_true",
        help="Export the same first 180 s of microphone zero for an acoustic comparator",
    )
    p.add_argument(
        "--dataset",
        choices=["notsofar", "libricss"],
        help="Run only one of the two registered corpora",
    )
    a = p.parse_args()
    if not 0 <= a.shard < a.shards:
        raise ValueError("Invalid shard")
    a.out.mkdir(exist_ok=True, parents=True)
    items = cohort(a.manifest, a.roster)
    if a.dataset:
        items = [(sid, val) for sid, val in items if val[0]["dataset"] == a.dataset]
    if a.stage_mono:
        import soundfile as sf

        for sid, (_s, rec) in items:
            file = a.out / (sid + ".wav")
            if file.exists():
                raise FileExistsError(file)
            audio0, rate = sf.read(
                rec["audio_paths"][0], frames=180 * 16000, always_2d=True, dtype="int16"
            )
            if rate != 16000 or len(audio0) != 180 * rate:
                raise ValueError(sid)
            sf.write(file, audio0[:, 0], rate, subtype="PCM_16")
        return
    spatial = load(True)
    joint = load(False)
    for sid, (_s, rec) in items[a.shard :: a.shards]:
        wave = audio(rec["audio_paths"], 180)
        for name, model in [("spatial", spatial), ("joint", joint)]:
            dest = a.out / (sid + "_" + name + ".json")
            if dest.exists():
                continue
            start = time.perf_counter()
            try:
                row = predict(model, wave)
            except (
                ValueError,
                IndexError,
                AssertionError,
                TypeError,
                RuntimeError,
            ) as exc:
                row = dict(
                    failure=repr(exc), inference_seconds=time.perf_counter() - start
                )
            dest.with_suffix(".partial").write_text(json.dumps(row))
            dest.with_suffix(".partial").replace(dest)
            print(
                sid,
                name,
                row.get("failure", len(row.get("segments", []))),
                round(row["inference_seconds"], 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
