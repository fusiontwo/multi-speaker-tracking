"""Offline integrity diagnostic. No model imports. Never apply offsets to inference."""

from prepare import HERE, ROOT, LIB, digest, save, checks
import numpy as np
import soundfile as sf
from scipy.fft import rfft, irfft
from pathlib import Path
from itertools import combinations
import json


def peak(corr):
    p = np.abs(irfft(corr / (1e-9 + abs(corr)), axis=0))
    idx = p.argmax(0)
    return np.where(idx > len(p) // 2, idx - len(p), idx)


def main():
    records = json.loads((HERE / "css.json").read_text())
    events = json.loads((HERE / "utterances.json").read_text())
    pairs = list(combinations(range(7), 2))
    audit = []
    for r in records:
        p = Path(r["paths"][0])
        mix = p.parents[1] / "clean/mix.wav"
        digest(mix)
        assert sf.info(mix).frames + 16000 == r["frames"]
        delays = []
        cross = []
        for t in np.linspace(5, r["frames"] / 16000 - 13, 18):
            s = int(t * 16000)
            a = sf.read(p, start=s, frames=65536, dtype="float32")[0]
            b = sf.read(mix, start=s, frames=65536, dtype="float32")[0]
            z = rfft(a, axis=0)
            v = rfft(b)
            delays.append(int(peak(z[:, 0] * v.conj())))
            cross.append([int(peak(z[:, k] * z[:, j].conj())) for j, k in pairs])
        print(
            r["id"],
            np.percentile(delays, [0, 50, 100]),
            np.abs(cross).max(),
            (np.abs(cross) > 5).sum(),
        )
        audit.append(
            dict(id=r["id"], mix_to_raw0_samples=delays, cross_channel_samples=cross)
        )
    lags = np.concatenate([x["cross_channel_samples"] for x in audit])
    ids = {r["uid"] for r in events}
    hist = set()
    for f in [
        ROOT / "data/splits/synth_test.jsonl",
        ROOT / "data/splits/synth_confirm.jsonl",
        ROOT / "data/manifests/stress.jsonl",
    ]:
        hist.update(
            Path(p).stem
            for row in f.read_text().splitlines()
            for p in json.loads(row)["paths"]
        )
    d0 = set()
    for f in LIB.glob("*/*_session0_actual*/transcription/meeting_info.txt"):
        digest(f)
        d0.update(l.split()[3] for l in f.read_text().splitlines()[1:] if l.strip())
    print(
        "prior",
        len(ids & hist),
        sum(r["uid"] in hist for r in events),
        "session0",
        len(ids & d0),
        "cross",
        np.abs(lags).max(),
        np.abs(lags).size,
    )
    out = dict(
        prior_union_distinct=len(ids & hist),
        prior_union_events=sum(r["uid"] in hist for r in events),
        css0_distinct=len(ids & d0),
        css0_speakers=len(
            {s.split("-")[0] for s in d0} & {r["speaker"] for r in events}
        ),
        pairs=pairs,
        p95_absolute_lag_per_pair=np.percentile(np.abs(lags), 95, axis=0).tolist(),
        diagnostics=audit,
    )
    save(HERE / "alignment.json", json.dumps(out, indent=2) + "\n")
    digest(HERE / "SHA256SUMS")
    digest(HERE / "alignment.py")
    save(
        HERE / "ALIGNMENT_SHA256SUMS", "".join(f"{h}  {p}\n" for p, h in checks.items())
    )


if __name__ == "__main__":
    main()
