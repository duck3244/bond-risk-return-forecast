"""Nelson-Siegel / DNS / 벤치마크 테스트."""
import numpy as np

from bond_risk.curve import (
    AR1Forecaster,
    DynamicNelsonSiegel,
    RandomWalkForecaster,
    fit_nelson_siegel,
    ns_yield,
)
from bond_risk.data import synthetic_yield_panel


def test_ns_fit_recovers_betas():
    mats = np.array([1, 2, 3, 5, 7, 10, 20, 30], float)
    true = np.array([4.0, -1.5, 2.0])  # level, slope, curvature
    y = ns_yield(mats, *true)
    est = fit_nelson_siegel(mats, y)
    assert np.allclose(est, true, atol=1e-6)


def test_ns_long_end_approaches_level():
    # tau→∞ 에서 수익률 → beta0(level)
    y_long = ns_yield([1000.0], 4.0, -1.5, 2.0)[0]
    assert abs(y_long - 4.0) < 0.05


def test_dns_fit_forecast_shapes():
    mats = np.array([1, 3, 5, 10, 20, 30], float)
    panel = synthetic_yield_panel("2020-01-01", "2021-12-31", list(mats), grades=[])
    dns = DynamicNelsonSiegel().fit(panel, mats)
    assert dns.betas_.shape == (len(panel), 3)
    fc = dns.forecast(h=1)
    assert fc.shape == (len(mats),)
    assert np.all(np.isfinite(fc))


def test_dns_fitted_curve_close_to_actual():
    # NS 3요인으로 6개 만기를 잘 근사해야 함(in-sample)
    mats = np.array([1, 3, 5, 10, 20, 30], float)
    panel = synthetic_yield_panel("2020-01-01", "2020-12-31", list(mats), grades=[])
    dns = DynamicNelsonSiegel().fit(panel, mats)
    fitted = dns.fitted_curve(-1)
    actual = panel.iloc[-1].values
    assert np.sqrt(np.mean((fitted - actual) ** 2)) < 0.5  # RMSE < 0.5%p


def test_random_walk_forecast_equals_last():
    mats = [1, 3, 5, 10, 20, 30]
    panel = synthetic_yield_panel("2020-01-01", "2020-06-30", mats, grades=[])
    rw = RandomWalkForecaster().fit(panel)
    assert np.allclose(rw.forecast(1), panel.values[-1])


def test_ar1_forecast_finite():
    mats = [1, 3, 5, 10, 20, 30]
    panel = synthetic_yield_panel("2020-01-01", "2021-06-30", mats, grades=[])
    ar = AR1Forecaster().fit(panel)
    fc = ar.forecast(1)
    assert fc.shape == (len(mats),) and np.all(np.isfinite(fc))
