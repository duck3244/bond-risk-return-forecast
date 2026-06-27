"""DLNS 예측기 + 공정 비교 하니스 테스트 (torch 필요 시 skip)."""
import numpy as np
import pandas as pd
import pytest

from bond_risk.data import synthetic_yield_panel

torch = pytest.importorskip("torch")  # torch 미설치 시 모듈 전체 skip

from bond_risk.models.dl_curve import DLNSForecaster  # noqa: E402

MATS = [1, 3, 5, 10, 20, 30]


def _panel(n_days=400):
    # 충분히 긴 합성 패널(lookback+train 확보)
    return synthetic_yield_panel("2018-01-01", "2020-12-31", MATS, grades=[])[: n_days]


def test_dlns_fit_forecast_shape_and_finite():
    panel = _panel()
    dl = DLNSForecaster(backbone="gru", lookback=30, hidden=16, epochs=5).fit(
        panel, np.array(MATS, float)
    )
    fc = dl.forecast(h=1)
    assert fc.shape == (len(MATS),)
    assert np.all(np.isfinite(fc))


def test_dlns_predict_from_betas():
    panel = _panel()
    mats = np.array(MATS, float)
    dl = DLNSForecaster(lookback=30, hidden=16, epochs=5).fit(panel, mats)
    # 요인 수준 윈도우(lookback+1) → 다음 요인 수준(3,)
    window = dl._betas[-31:]
    beta_next = dl.predict_from_betas(window)
    assert beta_next.shape == (3,)
    assert np.all(np.isfinite(beta_next))


def test_dlns_deterministic_with_seed():
    panel = _panel()
    mats = np.array(MATS, float)
    a = DLNSForecaster(lookback=30, hidden=16, epochs=5, seed=7).fit(panel, mats).forecast(1)
    b = DLNSForecaster(lookback=30, hidden=16, epochs=5, seed=7).fit(panel, mats).forecast(1)
    assert np.allclose(a, b)


def test_dlns_too_short_raises():
    short = _panel(n_days=20)
    with pytest.raises(ValueError):
        DLNSForecaster(lookback=60, epochs=5).fit(short, np.array(MATS, float))


def test_walk_forward_eval_includes_all_models():
    from bond_risk.experiments import walk_forward_curve_eval

    panel = _panel()
    res = walk_forward_curve_eval(
        panel, MATS, train_ratio=0.7, lookback=30,
        dl_kwargs={"backbone": "gru", "epochs": 5},
    )
    assert {"RandomWalk", "AR(1)", "DNS", "DLNS"}.issubset(res["models"].keys())
    for m in res["models"].values():
        assert np.isfinite(m["rmse"]) and m["rmse"] >= 0
        assert len(m["rmse_by_maturity"]) == len(MATS)
    assert res["n_test"] > 0


def test_walk_forward_eval_without_dl():
    from bond_risk.experiments import walk_forward_curve_eval

    panel = _panel()
    res = walk_forward_curve_eval(panel, MATS, train_ratio=0.7, lookback=30, include_dl=False)
    assert "DLNS" not in res["models"]
    assert "RandomWalk" in res["models"]


def _fake_exog(panel):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "base_rate": np.linspace(1.5, 3.0, len(panel)),
            "cpi_yoy": 2 + rng.normal(0, 0.3, len(panel)),
            "m2_yoy": 6 + rng.normal(0, 0.5, len(panel)),
        },
        index=panel.index,
    )


def test_dlnsx_fit_forecast_with_exog():
    panel = _panel()
    mats = np.array(MATS, float)
    exog = _fake_exog(panel)
    dlx = DLNSForecaster(lookback=30, hidden=16, epochs=5).fit(panel, mats, exog=exog)
    assert dlx.n_exog == 3
    fc = dlx.forecast(h=1)
    assert fc.shape == (len(MATS),) and np.all(np.isfinite(fc))


def test_eval_multi_horizon_finite():
    from bond_risk.experiments import walk_forward_curve_eval

    panel = _panel()
    res = walk_forward_curve_eval(
        panel, MATS, train_ratio=0.6, lookback=20, horizon=5,
        dl_kwargs={"backbone": "gru", "epochs": 5},
    )
    assert res["horizon"] == 5 and res["n_test"] > 0
    for m in res["models"].values():
        assert np.isfinite(m["rmse"])


def test_eval_with_exog_includes_dlnsx():
    from bond_risk.experiments import walk_forward_curve_eval

    panel = _panel()
    exog = _fake_exog(panel)
    res = walk_forward_curve_eval(
        panel, MATS, train_ratio=0.6, lookback=20, horizon=1, exog=exog,
        dl_kwargs={"backbone": "gru", "epochs": 5},
    )
    assert {"DLNS", "DLNS-X"}.issubset(res["models"].keys())
    assert np.isfinite(res["models"]["DLNS-X"]["rmse"])
