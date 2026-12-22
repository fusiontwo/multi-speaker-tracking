from models.contrast import *
from inference.replay import get_cache, apply
from models.policy import load_policy, decide
from data.scenes import RAW, atomic, manifest
import sys


def run(name):
    c, ch, _, _, _, _ = get_cache(name)
    gate, floor = load_policy("m5_13")
    a = decide(gate, c["obs"], floor=floor)[0]
    out = {}
    for seed in [13, 42, 73]:
        m = Contrast()
        m.load_state_dict(
            torch.load(
                f"checkpoints/contrast_{seed}.pt",
                map_location="cpu",
                weights_only=False,
            )["model"]
        )
        b, d = m.choose(c["obs"], a)
        out[f"contrast_{seed}"] = np.packbits(apply(c, ch, b)[0], axis=2)
        out[f"delta_{seed}"] = d
        out[f"action_{seed}"] = b
        x = c["obs"]
        swapped = np.c_[x[:, 9:18], x[:, :9], x[:, 18:]]
        np.testing.assert_allclose(d, -m.choose(swapped, a)[1], atol=1e-6)
    atomic(RAW / f"contrast_{name}.npz", **out)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
