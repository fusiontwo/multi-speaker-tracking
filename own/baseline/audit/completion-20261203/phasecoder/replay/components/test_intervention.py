"""A head-bias transition must be both sufficient and necessary on this synthetic control."""
import copy
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from intervention import compare


def main():
    before = {"cls_tokens":0,"proj_layer":0,"transformer_block_list":{0:0,1:0},
              "dense_1":0,"dense_2":0,"dense_azimuth":{"bias":0,"kernel":0},
              "dense_elevation":0,"dense_dist":0}
    after = copy.deepcopy(before)
    after["dense_azimuth"]["bias"] = 1
    after["dense_dist"] = 42
    def predict(p):
        v = np.array([23,23,23]) if p["dense_azimuth"]["bias"] else np.array([4,23,13])
        return np.stack((v,v),axis=1)
    results, vectors = compare(before,after,predict,predict(before),predict(after),23)
    assert results["changed"] == 2
    for name,row in results["groups"].items():
        expected = name in ("azimuth_bias","azimuth_head")
        assert row["necessary"] == expected and row["sufficient"] == expected
    np.testing.assert_array_equal(vectors["other_heads_alone"],predict(before))
    np.testing.assert_array_equal(vectors["other_heads_reverted"],predict(after))
    print("Verified group substitutions, both class outputs and previously constant rows.")


if __name__ == "__main__":
    main()
