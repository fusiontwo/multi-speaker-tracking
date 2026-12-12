"""Continuous DiariZen-v2 scored with a speaker mapping fitted only on the enrollment clips."""

import json
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import toml
from pyannote.audio.core.task import Problem, Resolution, Specifications
from diarizen.pipelines.inference import DiariZenPipeline
from language import RESULTS, records, rows
from manifest import OWN, FS


def run():
    torch.set_num_threads(3)
    base = OWN / "baseline/.artifacts/models"
    cfg = toml.load(base / "diarizen-v2/config.toml")
    cfg["inference"]["args"]["batch_size"] = 2
    with torch.serialization.safe_globals(
        [Problem, Resolution, Specifications, torch.torch_version.TorchVersion]
    ):
        engine = DiariZenPipeline(
            base / "diarizen-v2", str(base / "embedding/pytorch_model.bin"), config_parse=cfg
        )
    dst = RESULTS / "acoustic-diarizen-meeting.jsonl"
    output = []
    for m, info in reversed(list(records().items())):
        if info["role"] not in ("test", "dev"):
            continue
        path = RESULTS / (m + ".rttm")
        if not path.exists():
            annotation = engine(info["channels"][0], sess_name=m)
            temp = path.with_suffix(".tmp")
            temp.write_text(annotation.to_rttm())
            temp.replace(path)
        clusters = defaultdict(list)
        for line in path.read_text().splitlines():
            cols = line.split()
            a = float(cols[3])
            clusters[cols[7]].append((a, a + float(cols[4])))
        en = [r for r in rows("enrollment") if r["meeting"] == m]
        ids = sorted({e["speaker"] for e in en})
        tracks = sorted(clusters)

        def coverage(r, track):
            lo, hi = r["lo"] / FS, r["hi"] / FS
            return sum(max(0, min(hi, b) - max(lo, a)) for a, b in clusters[track]) / (hi - lo)

        benefit = np.array(
            [[sum(coverage(r, tr) for r in en if r["speaker"] == s) for tr in tracks] for s in ids]
        )
        ix, iy = linear_sum_assignment(-benefit)
        mapping = {ids[i]: tracks[j] for i, j in zip(ix, iy) if benefit[i, j] > 0}
        for t in rows("targets"):
            if t["meeting"] != m:
                continue
            scores = {s: coverage(t, mapping[s]) if s in mapping else 0.0 for s in ids}
            output.append(
                dict(
                    uid=t["uid"],
                    meeting=m,
                    split=info["role"],
                    model="diarizen",
                    kind="meeting",
                    pred=max(scores, key=scores.get) if max(scores.values()) > 0 else None,
                    scores=scores,
                )
            )
    with dst.open("w") as out:
        for r in output:
            out.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    run()
