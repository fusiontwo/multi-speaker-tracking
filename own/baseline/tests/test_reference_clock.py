import numpy as np
import pytest
from evaluation.reference_clock import measure_lag, fit_clock, predict_lag


def test_measured_lag_sign_and_silence():
    rng=np.random.default_rng(12);source=rng.normal(size=2000)
    delayed=np.r_[np.zeros(17),source[:-17]]
    result=measure_lag(delayed,source,1000)
    assert abs(result['lag_samples']-17)<.05
    assert measure_lag(source*0,source,1000)['status']=='silent'


def test_shared_rate_independent_delays_and_outlier():
    rows=[]
    for speaker,offset in [('a',-400),('b',90)]:
        for time in range(0,601,30):
            rows.append(dict(speaker=speaker,midpoint_seconds=time,
                lag_samples=offset+12e-6*16000*(time-300),partition='calibration'))
    rows[3]['lag_samples']+=200
    fit=fit_clock(rows)
    assert abs(fit['apparent_drift_ppm']-12)<.05
    assert abs(predict_lag(fit,'b',150)-(90+12e-6*16000*(-150)))<.1


def test_validation_data_and_unidentifiable_fit_rejected():
    with pytest.raises(ValueError,match='calibration'):
        fit_clock([dict(partition='validation')])
    with pytest.raises(ValueError,match='four calibration'):
        fit_clock([dict(partition='calibration',speaker='a',midpoint_seconds=0,lag_samples=1)])


def test_optimizer_cannot_mutate_residual_design(monkeypatch):
    import evaluation.reference_clock as module
    original=module.least_squares
    def checked(fun, initial, **kwargs):
        before=fun(initial).copy()
        jacobian=kwargs['jac'](initial)
        jacobian[:]=0
        np.testing.assert_array_equal(fun(initial),before)
        return original(fun,initial,**kwargs)
    monkeypatch.setattr(module,'least_squares',checked)
    rows=[dict(partition='calibration',speaker='a',midpoint_seconds=t,
        lag_samples=80+.2*t) for t in range(0,601,30)]
    fit=fit_clock(rows)
    assert abs(fit['apparent_drift_ppm']-12.5)<1e-5
