import numpy as np

from baselines.spatiospectral_diarization.run import REPOS, ROOT
from evaluation.rebuild.libricss_gss import activity_mask


def test_upstream_requires_more_than_half_a_window(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/".runtime/spatiospectral"))
    for name in REPOS:
        monkeypatch.syspath_prepend(str(ROOT/"vendor"/name))
    path = tmp_path/"mask.rttm"
    path.write_text("SPEAKER a 1 0.032 0.064 <NA> <NA> a <NA>\n")
    names, center = activity_mask(path,2048,16000,"center")
    _, majority = activity_mask(path,2048,16000,"upstream-majority")
    assert names == ["a"]
    np.testing.assert_array_equal(center, [[1,1,1,1,0]])
    np.testing.assert_array_equal(majority, [[0,1,1,1,0]])
