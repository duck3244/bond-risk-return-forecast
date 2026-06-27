"""신용 타이밍 전략 백테스트 테스트."""
import numpy as np
import pytest

from bond_risk.data import synthetic_yield_panel
from bond_risk.experiments import backtest_spread_timing
from bond_risk.experiments.spread_strategy import _corp_col

MATS = [1, 3, 5, 10, 20, 30]


def _panel():
    return synthetic_yield_panel("2017-01-01", "2020-12-31", MATS, grades=["AA-", "BBB-"])


def test_corp_col_parsing():
    assert _corp_col("SPREAD_AA-_3Y_bp") == ("CORP_AA-_3Y", 3.0)
    assert _corp_col("SPREAD_BBB-_3Y_bp") == ("CORP_BBB-_3Y", 3.0)
    with pytest.raises(ValueError):
        _corp_col("not_a_spread")


def test_backtest_structure_and_metrics():
    panel = _panel()
    res = backtest_spread_timing(panel, "SPREAD_AA-_3Y_bp", horizon=20, model_kind="ridge")
    assert res["n_test"] > 0
    assert 0.0 <= res["pct_long"] <= 1.0
    for key in ["sharpe", "sortino", "CVaR_5pct", "max_drawdown", "ann_return"]:
        assert key in res["strategy"] and key in res["buy_hold"]
    # 전략은 벤치마크(buy&hold) 대비 IR 산출
    assert "information_ratio" in res["strategy"]


def test_long_flat_positions_nonnegative():
    panel = _panel()
    res = backtest_spread_timing(panel, "SPREAD_AA-_3Y_bp", horizon=10, allow_short=False)
    # long/flat 모드: 신용보유비중은 0~1
    assert 0.0 <= res["pct_long"] <= 1.0


def test_short_mode_runs():
    panel = _panel()
    res = backtest_spread_timing(
        panel, "SPREAD_BBB-_3Y_bp", horizon=10, allow_short=True, model_kind="ridge"
    )
    assert np.isfinite(res["strategy"]["sharpe"]) or np.isnan(res["strategy"]["sharpe"])


def test_cost_reduces_return():
    panel = _panel()
    no_cost = backtest_spread_timing(panel, "SPREAD_AA-_3Y_bp", horizon=10, cost_bp=0.0)
    with_cost = backtest_spread_timing(panel, "SPREAD_AA-_3Y_bp", horizon=10, cost_bp=5.0)
    # 비용이 있으면 전략 연수익은 같거나 더 낮아야 함
    assert with_cost["strategy"]["ann_return"] <= no_cost["strategy"]["ann_return"] + 1e-9
