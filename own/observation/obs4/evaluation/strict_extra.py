"""Independent crop decoding for post-hoc strict scoring of the additional evaluation sets."""

import json, numpy as np, sys
from pathlib import Path
from models import phase_strict as strict
from training.features import annotation


def records(dataset):
    if dataset == "stress":
        for i in range(4):
            name = f"stress_{i:04}"
            with np.load(strict.RAW / f"audio_{name}.npz") as f:
                labels = f["y"]
            with np.load(strict.RAW / f"evidence_{name}.npz") as d:
                data = strict.read(d)
            for j, y in enumerate(labels):
                yield (
                    name + f"_{j}",
                    y,
                    np.ones(len(y), bool),
                    {k: z[24 * j : 24 * (j + 1)] for k, z in data.items()},
                )
        return
    root = Path("data")
    ais = {
        json.loads(x)["id"]: json.loads(x)
        for x in (root / "splits/real_test.jsonl").read_text().splitlines()
    }
    for item in json.loads((root / f"manifests/{dataset}.json").read_text()):
        name = item["id"]
        row = item if dataset == "ali" else ais[name[len("middle_") :]]
        start = item["start"] // 160
        y = annotation(row)[0][start : start + item["blocks"] * 24]
        with np.load(strict.RAW / f"evidence_{name}.npz") as d:
            yield name, y, np.ones(len(y), bool), strict.read(d)


if __name__ == "__main__":
    strict.clips = records
    assert set(sys.argv[1:]) == {"ali", "middle", "stress"}
    strict.main()
