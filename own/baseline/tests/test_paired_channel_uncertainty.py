import numpy as np
from experiments.spatial_channel_uncertainty import paired_rates


def test_paired_identical_outcomes_and_zero_support_draws():
    # One parent has no eligible misses. Paired metric differences must stay
    # exactly zero, while all-zero-support draws are omitted and disclosed.
    result=paired_rates([[0,0,0],[3,3,0]],[0,6],draws=1000,seed=7)
    assert result['value']==[.5,.5,0.]
    assert result['ci_low']==result['ci_high']==[.5,.5,0.]
    assert result['undefined_zero_denominator_draws']>0


def test_one_parent_does_not_fabricate_population_uncertainty():
    result=paired_rates([[2,-1]],[4])
    assert result['value']==[.5,-.25]
    assert result['ci_low'] is result['ci_high'] is None
    assert paired_rates([[0],[0]],[0,0])['value'] is None
