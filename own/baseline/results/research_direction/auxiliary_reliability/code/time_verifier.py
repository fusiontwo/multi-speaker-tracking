"""Measure incremental single-request service time on fixed query IDs and unchanged inputs."""

from tempfile import TemporaryDirectory
from time import perf_counter_ns
import numpy as np
import pandas as pd
from context import OUT, PRE, POLICIES, SEED, load, stable
from blind_features import Embeddings, acoustic, spatial
from verify_aux import score_table
from stream_io import raw_block, beam_pair


def main():
    a = (
        pd.read_csv(PRE / "anchors.csv")
        .query("dataset=='libricss' and purged_keep and split=='test'")
        .copy()
    )
    a["order"] = a.candidate.map(stable)
    chosen = pd.concat([g.sort_values("order").head(9) for _, g in a.groupby("parent")])
    weights = load(PRE / "verifier.json")
    recordings = load(PRE / "recordings.json")
    results = []
    rng = np.random.default_rng(SEED)
    with TemporaryDirectory(dir="/dev/shm") as temp:
        encoder = Embeddings(temp)
        for i, r in enumerate(chosen.itertuples()):
            raw = raw_block(recordings[r.session], r.block)
            pair = beam_pair(raw)[0]
            for mode in rng.permutation(POLICIES):
                start = perf_counter_ns()
                features = {}
                if mode != "Spatial-only":
                    features.update(acoustic(pair))
                    features.update(encoder.batch([pair])[0])
                if mode != "Acoustic-only":
                    features.update(spatial(raw, pair))
                score = float(score_table(pd.DataFrame([features]), weights, mode)[0][0])
                elapsed = (perf_counter_ns() - start) / 1e6
                if i % 9:
                    results.append(
                        dict(
                            candidate=r.candidate,
                            parent=r.parent,
                            policy=mode,
                            score=score,
                            milliseconds=elapsed,
                        )
                    )
    pd.DataFrame(results).to_csv(OUT / "runtime.csv", index=False)


if __name__ == "__main__":
    main()
