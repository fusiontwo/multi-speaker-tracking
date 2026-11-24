"""Export first microphones and cropped evaluation references, once per session."""

import argparse
import json
from pathlib import Path
import soundfile as sf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--dataset", default="notsofar")
    p.add_argument("--split", default="dev")
    p.add_argument("--seconds", type=float)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = (json.loads(line) for line in a.manifest.open())
    selected = sorted(
        (s for s in rows if s["split"] == a.split and s["dataset"] == a.dataset),
        key=lambda s: s["session"],
    )
    for s in selected[: a.limit]:
        rec = s["recordings"][0]
        if s["dataset"] == "notsofar":
            rec = next(r for r in s["recordings"] if r["recording"] == "mc_plaza_0")
        src = rec["audio_paths"][0]
        info = sf.info(src)
        if info.samplerate != 16000 or info.subtype != "PCM_16":
            raise ValueError(f"Expected 16 kHz PCM16: {src}")
        n = min(round(a.seconds * 16000), info.frames) if a.seconds else info.frames
        y, rate = sf.read(src, frames=n, dtype="int16", always_2d=True)
        target = a.out / s["session"]
        sf.write(target.with_suffix(".wav"), y[:, 0], rate, subtype="PCM_16")
        end = n / rate
        ref = [
            dict(
                start=u["start"],
                end=min(end, u["end"]),
                speaker=u["speaker"],
                text=u["text"],
                complete=u["end"] <= end,
            )
            for u in s["utterances"]
            if u["start"] < end
        ]
        uem = (
            [[lo, min(hi, end)] for lo, hi in s["uem"] if lo < end]
            if s["uem"]
            else None
        )
        target.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    dataset=s["dataset"],
                    session=s["session"],
                    group=s["leakage_group"],
                    split=s["split"],
                    source=src,
                    channel=0,
                    duration=end,
                    uem=uem,
                    reference=ref,
                )
            )
        )


if __name__ == "__main__":
    main()
