import pandas as pd
from experiments.spatial_full_analysis import recovery_interval


def test_undefined_bootstrap_denominators_are_disclosed():
    frame=pd.DataFrame({'leakage_group':['a','b'],'recovered_activity':[1,0],'initial_misses':[2,0]})
    result=recovery_interval(frame)
    assert result['value']==result['ci_low']==result['ci_high']==.5
    assert 0<result['undefined_zero_miss_resamples']<2000
    result=recovery_interval(frame.iloc[1:])
    assert result['value'] is None and result['reason']=='No initial misses'
