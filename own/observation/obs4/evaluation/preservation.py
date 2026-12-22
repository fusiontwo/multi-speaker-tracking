"""Offline source-image analysis. The null axis comes only from the mixture."""

from data.scenes import render, manifest, RAW
from models.phase_probe import gather, score_maps, delta, GRID
from models.spatial import *
from models.recovery import spatial_model
from evaluation.score import OUT
import json, torch, csv


@torch.no_grad()
def spatial_test():
    t = gather("test", 24, True)
    spec = json.load(open("configs/locked.json"))["spatial"]
    maps = np.concatenate(
        [np.load(RAW / f"maps_test_{i:04}.npz")["features"] for i in range(24)]
    ).reshape(-1, 36, 10)
    report = {}
    for key, cut in spec.items():
        s = (
            maps[:, :, 0]
            if key == "srp"
            else torch.cat(
                [
                    spatial_model(key == "raw")(z)[0].sigmoid()
                    for z in torch.from_numpy(maps).split(512)
                ]
            ).numpy()
        )
        r = score_maps(s, t, cut["threshold"])
        solo = t["active"].sum(1) == 1
        gt = t["angles"][solo][t["active"][solo]]
        err = delta(GRID[s[solo].argmax(1)], gt)
        keep = s[solo].max(1) >= cut["threshold"]
        report[key] = dict(
            **r,
            solo=int(solo.sum()),
            returned=int(keep.sum()),
            mae=float(err[keep].mean()),
            acc10=float((keep & (err <= 10)).mean()),
            acc15=float((keep & (err <= 15)).mean()),
        )
    (OUT / "spatial_test.json").write_text(json.dumps(report, indent=2))


def measure():
    results = []
    for i, r in enumerate(manifest("synth", "confirm")):
        d = render(r, True)
        y = d["y"].reshape(24, 24, 2)
        overlap = y.all(2)
        power = (d["power"].reshape(24, 24, 2) * overlap[:, :, None]).sum(1)
        gap = 10 * np.log10((power.max(1) + 1e-12) / (power.min(1) + 1e-12))
        sep = abs((d["az"][0] - d["az"][1] + 180) % 360 - 180)
        take = np.flatnonzero((overlap.sum(1) >= 6) & (gap >= 6))
        if not len(take):
            continue
        x = d["x"].reshape(-1, 3840, 8)[take]
        for k, kind in [(2, "fixed"), (4, "fixed"), (4, "adaptive"), (8, "fixed")]:
            idx = select(x, k, kind)

            def z(v):
                return spectrum(np.take_along_axis(v, idx[:, None], axis=2))

            Z = z(x)
            images = np.stack([z(v.reshape(-1, 3840, 8)[take]) for v in d["images"]], 1)
            H = bank(d["xyz"]).transpose(1, 0, 2)[idx].transpose(0, 2, 1, 3)
            top = directional(Z, H)[:, :, 0].argmax(1)
            h = H[np.arange(len(x)), :, :, top][:, :, None, :]
            w = power[take].argmin(1)
            W = images[np.arange(len(x)), w]
            D = images[np.arange(len(x)), 1 - w]
            for strength in [0.0, 0.5, 1.0]:

                def project(v):
                    return v - strength * (v * h.conj()).sum(3, keepdims=True) * h / k

                def norm(v):
                    return (abs(v) ** 2).sum((1, 2, 3))

                weak = norm(project(W)) / np.maximum(1e-30, norm(W))
                strong = norm(project(D)) / np.maximum(1e-30, norm(D))
                residual = norm(project(Z)) / np.maximum(1e-30, norm(Z))
                R = project(Z)
                cov = R.transpose(0, 1, 3, 2) @ R.conj()
                coh = (abs(cov) ** 2).sum((2, 3)) / np.maximum(
                    1e-35, np.trace(cov, axis1=2, axis2=3).real ** 2
                )
                for j, b in enumerate(take):
                    results.append(
                        dict(
                            scene=i,
                            block=b,
                            method=kind,
                            k=k,
                            strength=strength,
                            angle=sep,
                            gap=gap[b],
                            snr_setting=d["snr"],
                            tail_setting=d["rt"],
                            strong_att=-10 * np.log10(max(strong[j], 1e-12)),
                            weak_preserved=weak[j],
                            mix_energy=residual[j],
                            concentration=coh[j].mean(),
                        )
                    )
    with (RAW / "source_images.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    from collections import defaultdict

    agg = defaultdict(list)
    for r in results:
        for angle in ["all", "near" if r["angle"] < 30 else "far"]:
            agg[f"{r['method']}{r['k']}_{r['strength']}_{angle}"].append(r)
    (OUT / "preservation.json").write_text(
        json.dumps(
            {
                k: dict(
                    n=len(v),
                    scenes=len(set(z["scene"] for z in v)),
                    **{
                        a: float(np.mean([z[a] for z in v]))
                        for a in [
                            "strong_att",
                            "weak_preserved",
                            "mix_energy",
                            "concentration",
                        ]
                    },
                )
                for k, v in agg.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    spatial_test()
    measure()
