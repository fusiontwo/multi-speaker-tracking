"""Measure count-specific contributions using the fixed native matching."""

from recount import BASE, OUT, reference, assign, json, np, write


def main():
    rows = []
    for r in json.loads((BASE / "v14/ov30/ov30.json").read_text()):
        mid = r["id"]
        y, _, _ = reference("ov30", r)
        with np.load(BASE / "v14/results" / (mid + ".npz")) as z:
            h = {
                k[4:]: np.unpackbits(z[k], axis=2).reshape(-1, 8)[: len(y)].astype(bool)
                for k in z.files
                if k.startswith("hyp_")
            }
            slot = z["slot"].ravel()[: len(y)]
            valid = z["valid"].ravel()[: len(y)]
        b = h["nemotron"]
        p = h["route"]
        target, permutation, weights = assign(y, b)
        n = y.sum(1)
        k = b.sum(1)
        assert np.all(p >= b)
        constrained = valid & target[np.arange(len(y)), slot]
        unconstrained = (target & ~b).any(1)
        for count, label in [(0, "zero"), (1, "one"), (2, "two_or_more")]:
            take = (k == count) if count < 2 else (k >= count)

            def err(a):
                return np.maximum(a.sum(1), n) - (a & target).sum(1)

            def added(a):
                return a & ~b

            for model in [
                "route",
                "fixed",
                "v13",
                "v13_same",
                "acoustic_reserve",
                "tuned",
            ]:
                a = h[model]
                act = added(a)
                rows.append(
                    dict(
                        id=mid,
                        branch=label,
                        model=model,
                        frames=take.sum(),
                        ref=n[take].sum(),
                        missed=(target & ~b)[take].sum(),
                        missed_frames=unconstrained[take].sum(),
                        valid=valid[take].sum(),
                        candidate_correct=constrained[take].sum(),
                        recovered=(act & target)[take].sum(),
                        wrong=(act & ~target)[take].sum(),
                        error_saving=(err(b) - err(a))[take].sum(),
                        unanchored=act[take][:, permutation[weights == 0]].sum(),
                        different_A=(a[take] != h["A"][take]).any(1).sum(),
                    )
                )
    write("branches.csv", rows)
    for m in ("route", "fixed", "v13", "v13_same"):
        for branch in ("zero", "one", "two_or_more"):
            t = [r for r in rows if r["model"] == m and r["branch"] == branch]
            print(m, branch, {k: sum(r[k] for r in t) for k in list(t[0])[3:]})


if __name__ == "__main__":
    main()
