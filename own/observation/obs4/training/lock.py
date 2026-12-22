"""Freeze dev-only selection and experiment scope before reading any system-level endpoints."""

from models.policy import *
from training.fusion import versions, datasets
from models.phase_probe import gather, score_maps
from data.scenes import RAW
import hashlib, json
from pathlib import Path


def soft_tune():
    d = datasets("adaptive")[1]
    # joint risk criterion and conventional fixed-identity dev DER
    rows = []
    for t in np.arange(0.01, 1, 0.01):
        per = []
        for _, _, p, y, v in d:
            pred = p >= t
            der = (torch.maximum(pred.sum(2), y.sum(2)) - (pred * y).sum(2)) * v
            per.append((der.sum() / y.sum()).item())
        rows.append([np.mean(per), t])
    return min(rows)


def maps_tune():
    d = gather("dev", 8, True)
    maps = np.concatenate(
        [np.load(RAW / f"maps_dev_{i:04}.npz")["features"] for i in range(8)]
    ).reshape(-1, 36, 10)
    vals = {}
    with torch.no_grad():
        for raw in [False, True]:
            scores = spatial(raw)(torch.from_numpy(maps))[0].sigmoid().numpy()
            vals["raw" if raw else "residual"] = score_maps(scores, d)
    vals["srp"] = score_maps(maps[:, :, 0], d)
    return vals


def main():
    out = dict(
        primary="m5_13",
        replicates=[13, 42, 73],
        control="best_fixed_same_gate",
        endpoints=["DER", "added_fp", "recover", "overlap_der", "net_per_ref"],
        limits=[
            "no post-test selection",
            "AISHELL first 125 blocks",
            "confirm separate source, same test readers",
            "A1 diagnostic",
            "N11 energy proxy",
        ],
        posterior=soft_tune(),
        spatial=maps_tune(),
    )
    for v, seed in versions():
        out[f"{v}_{seed}"] = load_head(f"{v}_{seed}")[1]
    out["policies"] = {
        f"{m}_{s}": load_policy(f"{m}_{s}")[1]
        for m in ("m5", "m6")
        for s in out["replicates"]
    }
    dst = Path("configs/locked.json")
    payload = json.dumps(out, indent=2)
    if dst.exists():
        assert dst.read_text() == payload
    else:
        dst.write_text(payload)
    files = (
        [
            p
            for p in sorted(Path("checkpoints").glob("*.pt"))
            if not p.name.startswith("last_")
        ]
        + sorted(Path("configs").glob("*.json"))
        + sorted(Path("data/splits").glob("*.jsonl"))
        + [Path("models/phaseweights.npz")]
    )
    Path("configs/locked.sha256").write_text(
        "".join(
            hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f) + "\n"
            for f in files
        )
    )
    print(payload)


if __name__ == "__main__":
    main()
