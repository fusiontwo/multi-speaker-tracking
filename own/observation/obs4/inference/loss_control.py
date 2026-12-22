"""Recover the loss control separately for v1 evidence without replacing a single original prediction."""

from inference.replay import get_cache, load_head, posterior, corrected, RAW, atomic, np


def supplement(name):
    path = RAW / f"loss_{name}.npz"
    if path.exists():
        return
    common, _, features, *_ = get_cache(name)
    p = common["p"]

    def emit(key):
        model, t = load_head(key + "_13")
        q = posterior(model, features["g"], features["s"], p)
        return np.packbits(corrected(p, q, t), axis=2)

    with np.load(RAW / f"evidence_{name}.npz") as d:
        assert np.array_equal(emit("full"), d["prediction_full"])
    atomic(path, no_damage_loss=emit("no_damage"))


if __name__ == "__main__":
    for f in sorted(RAW.glob("evidence_*.npz")):
        name = f.stem[9:]
        print(name, flush=True)
        supplement(name)
