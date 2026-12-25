"""Verify the complete six-corpus run before reporting or plotting."""

import hashlib
import json
from pathlib import Path
import re
import wave

import numpy as np

from preprocess.input_data import DEFAULT_MEETINGS
from tools.analyze_phase import BRANCHES, RUN, OUT, read, save
from tools.paths import ROOT


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    logs = {p: p.read_text() for p in RUN.glob("*.log")}
    sessions = []
    index = []
    for corpus in ("mtsd", "ami", "notsofar", "libricss", "locata", "wolf"):
        for s in DEFAULT_MEETINGS[corpus]:
            d = RUN / s
            meta = json.loads((d / "run.json").read_text())
            assert meta["dataset"] == corpus and not meta["paced"]
            n = meta["chunks"]
            wav = Path(meta["input"])
            assert digest(wav) == meta["sha256"]
            with wave.open(str(wav)) as f:
                assert f.getframerate() == 16000 and f.getnframes() // 3840 == n
                assert f.getnchannels() == len(meta["xyz_m"])
            complete = [
                p
                for p, t in logs.items()
                if f"Session {s} | " in t and f"{s} | Nemotron cuda" in t
            ]
            log = max(complete, key=lambda p: p.name)
            section = logs[log].split(f"{s} | Nemotron cuda")[-1].split("UNPACED |")[0]
            assert f"{n} chunks" in section and f"Session {s} |" in section
            assert re.search(rf"^{n:03} +[0-9.]+– *[0-9.]+ +spatial ", section, re.M)
            wordrows = read(d / "words.csv")
            plus = read(d / "native/words.csv")
            assert wordrows and wordrows == [
                {k: v for k, v in r.items() if k != "native_context"} for r in plus
            ]
            control = RUN / "controls" / f"{s}.npz"
            v = np.load(control)
            assert v["scores"].shape == (n, 24, 8)
            assert v["acoustic"].shape == v["context"].shape == (n, 512)
            assert v["aligned"].shape == (n, 256)
            activity = np.load(d / "activity.npz")
            rep = np.load(d / "representations.npz")
            for block in (v, rep):
                for k in block.files:
                    assert np.isfinite(block[k]).all()
            assert f"complete {s} " in (RUN / "controls/inference.log").read_text()
            for branch in (*BRANCHES, "native_context"):
                if branch != "native_context":
                    assert activity[branch].shape == (n * 24, 24)
                    assert rep[branch].shape == (n, 256 if branch == "spatial" else 512)
                    csv = d / f"{branch}_log.csv"
                else:
                    csv = d / "native/context_log.csv"
                logged = read(csv)
                assert len(logged) > 0
                content = " ".join(r["발화내용"] for r in logged)
                assert "".join(content.split()) == "".join(
                    "".join(r["word"].split()) for r in plus
                )
                index.append(
                    dict(
                        session=s,
                        branch=branch,
                        rows=len(logged),
                        words=len(plus),
                        file=str(csv.relative_to(RUN)),
                        sha256=digest(csv),
                    )
                )
            sessions.append(
                dict(
                    dataset=corpus,
                    session=s,
                    channels=len(meta["xyz_m"]),
                    chunks=n,
                    seconds=round(n * 0.24, 2),
                    words=len(plus),
                    log=log.name,
                    input_sha256=meta["sha256"],
                    control_sha256=digest(control),
                    rttm_sha256=digest(ROOT / "data" / corpus / (s + ".rttm"))
                    if meta["reference"]
                    else "",
                )
            )
            print(s, n, len(plus), log.name)
    assert (
        len(sessions) == 7 and len(index) == 28 and len(read(OUT / "metrics.csv")) == 21
    )
    assert (
        len(read(OUT / "delay_vs_auc.csv")) == 110
        and len(read(OUT / "native_context_der.csv")) == 6
    )
    assert len(read(OUT / "auc.csv")) == 36
    save("sessions.csv", sessions)
    save("transcripts.csv", index)
    print(
        "Total",
        sum(x["chunks"] for x in sessions),
        sum(x["seconds"] for x in sessions),
        sum(x["words"] for x in sessions),
    )


if __name__ == "__main__":
    main()
