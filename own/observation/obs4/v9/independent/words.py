"""Sensitivity of reference labels to timeline definition. No model scoring or threshold changes."""

from audit import read, OUT, Path, frame, np, csvout
from crosscheck import stats
from scipy.optimize import linear_sum_assignment


def score(y, h):
    a, b = linear_sum_assignment(-y.astype("i8").T @ h.astype("i8"))
    hits = int((y[:, a] & h[:, b]).sum())
    err = int(np.maximum(y.sum(1), h.sum(1)).sum()) - hits
    return err


def main():
    rows = []
    for r in read(OUT.parent / "configs/test.json"):
        n = (r["frames"] + 159) // 160
        a = np.zeros((n, len(r["spk"])), bool)
        b = np.zeros_like(a)
        for s in read(Path(r["annot"])):
            j = r["spk"].index(s["speaker_id"])
            a[frame(s["start_time"]) : frame(s["end_time"]), j] = True
            for _, t, u in s["word_timing"]:
                b[max(0, frame(t)) : frame(u), j] = True
        with np.load(OUT.parent / "cache" / f"crop_{r['id']}_ac.npz") as d:
            h = d["p"].reshape(-1, 8) >= 0.5
            assert h.shape == (2400, 8)
        for scope, z in [
            ("full", slice(None)),
            ("crop", slice(r["start"] // 160, r["start"] // 160 + 2400)),
        ]:
            x, y = a[z], b[z]
            rows.append(
                dict(
                    id=r["id"],
                    scope=scope,
                    segment_speaker=stats(x)["ref"],
                    word_speaker=stats(y)["ref"],
                    segment_ov=stats(x)["ov"],
                    word_ov=stats(y)["ov"],
                    segment_only=int((x & ~y).sum()),
                    word_only=int((y & ~x).sum()),
                    nemotron_crop_segment_err=score(x, h) if scope == "crop" else 0,
                    nemotron_crop_word_err=score(y, h) if scope == "crop" else 0,
                )
            )
    csvout("word_sensitivity.csv", rows)
    for scope in ("full", "crop"):
        print(
            scope,
            {
                k: sum(r[k] for r in rows if r["scope"] == scope)
                for k in list(rows[0])[2:]
            },
        )


if __name__ == "__main__":
    main()
