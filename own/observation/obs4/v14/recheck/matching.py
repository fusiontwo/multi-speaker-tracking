"""Stress fixed-ID mapping ties via enumeration, without changing hypotheses."""

from recount import BASE, OUT, reference, assign, np, json, write
import itertools


def main():
    rows = []
    perms = np.asarray(list(itertools.permutations(range(8))))
    columns = np.arange(8)
    for r in json.loads((BASE / "v14/ov30/ov30.json").read_text()):
        mid = r["id"]
        y = reference("ov30", r)[0].astype(float)
        with np.load(BASE / "v14/results" / (mid + ".npz")) as z:

            def pred(k):
                return (
                    np.unpackbits(z["hyp_" + k], axis=2)
                    .reshape(-1, 8)[: len(y)]
                    .astype(bool)
                )

            b = pred("nemotron")
            inter = y.T @ b
            totals = inter[columns, perms].sum(1)
            ties = perms[totals == totals.max()]
            for key in ["route", "v13", "A", "acoustic_reserve", "tuned"]:
                h = pred(key)
                added = h & ~b
                new = y.T @ added
                matches = new[columns, ties].sum(1)
                all_scores = (inter + new)[columns, perms].sum(1)
                rows.append(
                    dict(
                        id=mid,
                        model=key,
                        baseline_ties=len(ties),
                        new_ties=(all_scores == all_scores.max()).sum(),
                        added=added.sum(),
                        recovered_min=int(matches.min()),
                        recovered_max=int(matches.max()),
                        remap_advantage=int(
                            all_scores.max() - totals.max() - matches.max()
                        ),
                    )
                )
    write("ties.csv", rows)
    for k in ["route", "v13", "A", "acoustic_reserve", "tuned"]:
        tab = [r for r in rows if r["model"] == k]
        print(
            k,
            "ties",
            [r["baseline_ties"] for r in tab],
            "minTP",
            sum(r["recovered_min"] for r in tab),
            "maxTP",
            sum(r["recovered_max"] for r in tab),
            "remap",
            sum(r["remap_advantage"] for r in tab),
        )


if __name__ == "__main__":
    main()
