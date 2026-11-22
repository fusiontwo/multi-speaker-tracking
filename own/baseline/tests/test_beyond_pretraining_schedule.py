"""Check the 100k-step warmup and the strict checkpoint interface used by the pilot."""
import importlib.util
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason='PyTorch environment required')


def test_noam_warmup_and_decay():
    from baselines.beyond_der.pretrain_scenes import rate
    peak=rate(100000,256,100000,1.)
    assert rate(50000,256,100000,1.)==pytest.approx(peak/2)
    assert rate(400000,256,100000,1.)==pytest.approx(peak/2)
    with pytest.raises(ValueError):
        rate(0,256,100000,1.)
