"""포트폴리오 배분·백테스트 테스트."""
import numpy as np

from bond_risk.backtest import bond_total_return, evaluate_strategy
from bond_risk.data import synthetic_yield_panel
from bond_risk.risk import (
    cvar_risk_parity_weights,
    mean_variance_weights,
    risk_parity_weights,
)

RNG = np.random.default_rng(0)


def _sample_returns(n=600, k=4):
    cov = np.diag([0.0001, 0.0004, 0.0009, 0.0016])
    return RNG.multivariate_normal(np.full(k, 0.0003), cov, size=n)


def test_weights_sum_to_one_and_nonneg():
    R = _sample_returns()
    cov = np.cov(R, rowvar=False)
    mu = R.mean(axis=0)
    for w in [
        mean_variance_weights(mu, cov, risk_aversion=10.0),
        risk_parity_weights(cov),
        cvar_risk_parity_weights(R),
    ]:
        assert np.isclose(w.sum(), 1.0, atol=1e-6)
        assert (w >= -1e-9).all()


def test_risk_parity_tilts_to_low_vol():
    # ERC 는 저변동 자산에 더 큰 비중
    R = _sample_returns()
    cov = np.cov(R, rowvar=False)
    w = risk_parity_weights(cov)
    assert w[0] > w[-1]  # 자산0(저변동) > 자산3(고변동)


def test_cvar_risk_parity_equalizes_tail_contrib():
    R = _sample_returns()
    w = cvar_risk_parity_weights(R)
    # 저변동 자산에 더 큰 비중(꼬리위험 균등배분 → 고위험 자산 비중 축소)
    assert w[0] > w[-1]


def test_mean_variance_prefers_high_return():
    cov = np.eye(3) * 0.01
    mu = np.array([0.01, 0.02, 0.05])
    w = mean_variance_weights(mu, cov, risk_aversion=1.0)
    assert np.argmax(w) == 2  # 최고 기대수익 자산에 최대 비중


def test_bond_total_return_and_eval():
    panel = synthetic_yield_panel("2020-01-01", "2021-12-31", [1, 3, 5, 10], [])
    rets = bond_total_return(panel, duration=5.0)
    assert len(rets) == len(panel) - 1  # diff 로 1 감소
    port = rets.mean(axis=1)
    summary = evaluate_strategy(port, rf=0.025)
    for k in ["sharpe", "sortino", "VaR_5pct", "CVaR_5pct", "max_drawdown", "calmar"]:
        assert k in summary
    assert summary["CVaR_5pct"] >= summary["VaR_5pct"]
