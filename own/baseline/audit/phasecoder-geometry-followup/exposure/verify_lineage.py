"""Cross-check the shared nested bank against independently archived K4 inputs and histories."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan import HERE, HISTORY, BASE, read, write
from train import R, gate, bank_for, array_hash

if __name__ == "__main__":
    pool = R.load_pool(R.train_pool_files(9, 900), threads=1)
    source, geom = np.random.default_rng(1000), np.random.default_rng(571)
    eq = read(BASE / "audit/phasecoder-continuous-rotation/cpu-equivalence.json")
    bank = bank_for(16)
    np.testing.assert_array_equal(bank[:8], bank_for(8))
    for row in eq["train_batches"]:
        m = gate._gate3d_microphones(None, 128, 4, bank[:4], geom)
        values = gate._gate3d_source_scene(source, m, pool[:600], R.grids())
        assert [array_hash(a) for a in values] == row["k4"]
    keys = ("acc10","mae","classes","train_geometries_acc10","train_loss")
    matched = {}
    for k in (2, 4):
        path = HISTORY.with_name(f"gate3-exposure-k{k}.json")
        orig = read(HISTORY)["runs"][f"rotation-K{k}"]["history"]
        later = read(path)["runs"][f"rotation-exposure-K{k}"]["history"]
        for a, b in zip(orig, later, strict=False):
            assert a["step"]==b["step"] and all(a[key]==b[key] for key in keys)
        matched[str(k)] = [row["step"] for row in orig]
    write(HERE/"prefix-lineage.json",dict(k4_archive_batches=len(eq["train_batches"]),fields=eq["fields"],
          earlier_exposure_exact_prefix_steps=matched,exact_history_fields=keys))
