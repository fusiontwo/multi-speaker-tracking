"""Cold load excluded; time actual single-candidate CPU feature and score computations on resident weights."""

from tempfile import TemporaryDirectory
from time import perf_counter_ns
import pandas as pd
import numpy as np
from auxlib import MODES, OUT, SEED, TMP, read, stable
from blind_features import Embeddings, acoustic, spatial
from verify_aux import score_table
from stream_io import raw_block, beam_pair


def main():
    rows = pd.read_csv(OUT / "anchors.csv").query("split=='train' and purged_keep")
    rows = rows.assign(order=rows.candidate.map(stable)).sort_values("order").head(25)
    rec = read(OUT / "recordings.json")
    weights = read(OUT / "verifier.json")
    results = []
    rng = np.random.default_rng(SEED)
    with TemporaryDirectory(dir=TMP) as t:
        emb = Embeddings(t)
        for i, row in enumerate(rows.itertuples()):
            x = raw_block(rec[row.session], row.block)
            y, _ = beam_pair(x)
            for m in rng.permutation(MODES):
                before = perf_counter_ns()
                if m != "No Verification":
                    v = {}
                    if m != "Spatial-only":
                        v.update(acoustic(y))
                        v.update(emb.batch([y])[0])
                    if m != "Acoustic-only":
                        v.update(spatial(x, y))
                    prob = float(score_table(pd.DataFrame([v]), weights, m)[0][0])
                else:
                    prob = 1.0
                elapsed = (perf_counter_ns() - before) / 1.0e6
                if i:
                    results.append(
                        dict(candidate=row.candidate, policy=m, milliseconds=elapsed, score=prob)
                    )
    pd.DataFrame(results).to_csv(OUT / "runtime.csv", index=False)


if __name__ == "__main__":
    main()
