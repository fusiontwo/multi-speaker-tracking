"""GT-only post-hoc block differences. No classifier tuning or model loading."""

from recount import BASE, OUT, write, np, json, assign, reference


def main():
    rows = []
    for job, path in [("primary", "forced/holdout"), ("css", "css/css")]:
        for r in json.loads((BASE / "v12" / (path + ".json")).read_text()):
            mid = r["id"]
            y = reference(job, r)[0]
            for ver in ["v12", "v13"]:
                with np.load(BASE / ver / "results" / (mid + ".npz")) as z:
                    a = z["action_route"]
                    tie = z["utility"][:, 0] == z["utility"][:, 1]
                    b, A, B, chosen = [
                        np.unpackbits(z["hyp_" + key], axis=2)
                        .reshape(-1, 8)[: len(y)]
                        .astype(bool)
                        for key in ["nemotron", "A", "B", "route"]
                    ]
                target, ab, inter = assign(y, b)

                def total(vals):
                    return (
                        np.pad(vals, (0, len(a) * 24 - len(y)))
                        .reshape(-1, 24)
                        .sum(axis=1)
                    )

                def err(h):
                    return total(np.maximum(y.sum(1), h.sum(1)) - (h & target).sum(1))

                def idnet(h):
                    return total((h & ~b & target).sum(1) - (h & ~b & ~target).sum(1))

                d = err(A) - err(B)
                n = idnet(B) - idnet(A)
                assert np.array_equal(a * d, err(A) - err(chosen))
                assert np.array_equal(a * n, idnet(chosen) - idnet(A))
                eq = total((A != B).any(1)) > 0
                anchored = inter > 0
                rows.append(
                    dict(
                        job=job,
                        ver=ver,
                        id=mid,
                        blocks=len(a),
                        output_diff=eq.sum(),
                        error_diff=(d != 0).sum(),
                        choice_B=a.sum(),
                        B_diff=(a * eq).sum(),
                        B_wins=(d * a > 0).sum(),
                        B_losses=(d * a < 0).sum(),
                        tie_miss=((d > 0) & tie).sum(),
                        opportunities=(d > 0).sum(),
                        oracle_frames=d.clip(min=0).sum(),
                        route_frames=(a * d).sum(),
                        route_net=(a * n).sum(),
                        added_to_unanchored=((chosen & ~b)[:, ab[~anchored]]).sum(),
                        correct_unanchored=(
                            (chosen & ~b & target)[:, ab[~anchored]]
                        ).sum(),
                        fixed_id_err=err(chosen).sum(),
                        base_err=err(b).sum(),
                    )
                )
        for v in ["v12", "v13"]:
            print(
                job,
                v,
                {
                    k: int(
                        sum(
                            row[k]
                            for row in rows
                            if row["job"] == job and row["ver"] == v
                        )
                    )
                    for k in list(rows[0])[3:]
                },
            )
    write("opportunity.csv", rows)


if __name__ == "__main__":
    main()
