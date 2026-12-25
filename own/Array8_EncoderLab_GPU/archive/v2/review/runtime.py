"""Aggregate synchronized compute time. Exclude instrumentation and reference processing."""

from .data import save, read, OUT
import numpy as np


def main():
    rows = read(OUT / "timings_ms.csv")
    results = []
    for s in dict.fromkeys(q["session"] for q in rows):
        for part in (
            "frontend",
            "spatial",
            "acoustic",
            "context",
            "asr",
            "pipeline",
            "native",
        ):
            v = np.array([float(q[part]) for q in rows if q["session"] == s])
            results.append(
                dict(
                    session=s,
                    part=part,
                    chunks=len(v),
                    p50_ms=np.median(v),
                    p95_ms=np.percentile(v, 95),
                    over_240ms=(v > 240).sum(),
                    over_pct=100 * (v > 240).mean(),
                    unpaced_rtf=v.mean() / 240,
                    cuda_sync=True,
                    shared_ASR=part in ("asr", "pipeline"),
                )
            )
    save("runtime", results, OUT)


if __name__ == "__main__":
    main()
