"""Calibrate the frozen Neural-SRP representation on the controlled 7-channel array."""

import numpy as np
from phase import CONDITIONS, fit
from spatial import Neural
from controls import stems, mix
from language import rows
from manifest import HERE


def main():
    cache = HERE / "assets/neural_features"
    cache.mkdir(exist_ok=True)
    net = Neural("cuda")
    shared = []

    def capture(module, inputs):
        shared.append(inputs[0].detach().mean(dim=1).cpu().numpy())

    handle = net.net.fnn_doa.register_forward_pre_hook(capture)
    for row in rows("pairs"):
        path = cache / (row["pair"] + ".npz")
        if path.exists():
            continue
        data = stems(row)
        waves = [mix(data, a, s)[0] for a, s in CONDITIONS] + [data["strong"], data["30"]]
        shared.clear()
        for i in range(0, len(waves), 4):
            net.forward(waves[i : i + 4])
        np.savez(path, emb=np.concatenate(shared))
    handle.remove()
    fit(cache, "Neural-SRP + head", "neural-adapted")


if __name__ == "__main__":
    main()
