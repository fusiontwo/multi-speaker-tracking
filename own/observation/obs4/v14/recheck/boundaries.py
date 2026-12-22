"""Diagnostic partition of existing predictions, no shifted labels, no rerouting."""

from recount import BASE, OUT, reference, assign, np, json, write
from scipy.ndimage import distance_transform_edt


def main():
    rows = []
    for r in json.loads((BASE / "v14/ov30/ov30.json").read_text()):
        mid = r["id"]
        y = reference("ov30", r)[0]
        with np.load(BASE / "v14/results" / (mid + ".npz")) as z:
            h = {
                k[4:]: np.unpackbits(z[k], axis=2).reshape(-1, 8)[: len(y)].astype(bool)
                for k in z.files
                if k.startswith("hyp_")
            }
        base = h["nemotron"]
        target = assign(y, base)[0]
        changes = np.r_[False, (y[1:] != y[:-1]).any(1)]
        near = distance_transform_edt(~changes) <= 25
        counts = base.sum(1)
        for branch, use in [
            ("all", counts >= 0),
            ("zero", counts == 0),
            ("one", counts == 1),
            ("multiple", counts >= 2),
        ]:
            for place, take in [("edge", near & use), ("inside", ~near & use)]:

                def err(k):
                    return (np.maximum(y.sum(1), h[k].sum(1)) - (h[k] & target).sum(1))[
                        take
                    ].sum()

                def net(k):
                    add = (h[k] & ~base)[take]
                    return (add & target[take]).sum() - (add & ~target[take]).sum()

                rows.append(
                    dict(
                        id=mid,
                        branch=branch,
                        region=place,
                        frames=take.sum(),
                        ref=y[take].sum(),
                        vs_native=err("nemotron") - err("route"),
                        vs_v13=err("v13") - err("route"),
                        vs_A=err("A") - err("route"),
                        net=net("route"),
                    )
                )
    write("boundaries.csv", rows)
    for i in range(8):
        print(
            rows[i]["branch"],
            rows[i]["region"],
            {k: sum(r[k] for r in rows[i::8]) for k in list(rows[i])[3:]},
        )


if __name__ == "__main__":
    main()
