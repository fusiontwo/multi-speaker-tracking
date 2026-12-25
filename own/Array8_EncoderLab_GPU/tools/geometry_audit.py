"""Compare source ordering hypotheses and relate empirical delay gaps to pure PhaseCoder."""

import numpy as np
from scipy.stats import spearmanr
from tools.analyze_phase import OUT, read, save


def main():
    rows = read(OUT / "geometry.csv")
    pairs = read(OUT / "pair_auc.csv")
    alignment, correlation, placement = [], [], []
    for s in dict.fromkeys(q["session"] for q in rows):
        speakers = [q for q in rows if q["session"] == s]
        assert speakers[0]["host"] == "1"
        names = [q["speaker"] for q in speakers]
        delays = [float(q["delay_samples"]) for q in speakers]
        raw = read(OUT / f"{s}_delay.csv")
        d = {q["speaker"]: float(q["delay_samples"]) for q in speakers}
        predicted = [
            float(q["mic8_minus_mic1_samples"])
            for q in read(OUT / f"{s}_coordinates.csv")
        ]
        assert len(predicted) == len(speakers) - 1
        for i, name in enumerate(names):
            obs = [float(q["delay_samples"]) for q in raw if q["speaker"] == name]
            alignment.append(
                dict(
                    session=s,
                    speaker=name,
                    host=int(i == 0),
                    pooled=delays[i],
                    compact=predicted[i - 1] if i else None,
                    source_index=predicted[i] if 0 < i < len(predicted) else None,
                    **{
                        f"quintile_{k + 1}": np.median(t)
                        for k, t in enumerate(np.array_split(obs, 5))
                    },
                )
            )
        # Use the same ten non-hosts for both hypotheses. The final non-host
        # indexes the first host RIR in the upstream code, absent from JSON.
        for tag, h in [("compact", predicted[:-1]), ("source_index", predicted[1:])]:
            m = delays[1:-1]
            correlation.append(
                dict(
                    session=s,
                    order=tag,
                    count=len(m),
                    spearman=spearmanr(m, h).statistic,
                    median_absolute_error_samples=np.median(abs(np.array(m) - h)),
                )
            )
        for q in pairs:
            if (
                q["session"] != s
                or q["branch"] != "spatial"
                or names[0] in (q["speaker_a"], q["speaker_b"])
            ):
                continue
            gap = abs(d[q["speaker_a"]] - d[q["speaker_b"]])
            placement.append(
                dict(
                    session=s,
                    speaker_a=q["speaker_a"],
                    speaker_b=q["speaker_b"],
                    gap_samples=round(gap, 2),
                    auc=float(q["auc"]),
                )
            )
        subset = [v for v in placement if v["session"] == s]
        if subset:
            print(
                s,
                len(subset),
                "rho",
                spearmanr(
                    [v["gap_samples"] for v in subset], [v["auc"] for v in subset]
                ).statistic,
            )
            for lo, hi in [(0, 2), (2, 10), (10, 80)]:
                v = [r["auc"] for r in subset if lo <= r["gap_samples"] < hi]
                print(
                    "delay bin", lo, hi, len(v), round(np.median(v), 4) if v else "n/a"
                )
    save("source_order.csv", alignment)
    save("source_order_stats.csv", correlation)
    save("delay_vs_auc.csv", placement)


if __name__ == "__main__":
    main()
