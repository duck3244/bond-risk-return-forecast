"""위험지표 단위테스트 — 수학적 성질 검증."""
import numpy as np
import pytest

from bond_risk.risk import metrics as M


def test_sharpe_positive_for_positive_drift():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.005, 1000)
    assert M.sharpe_ratio(r, rf=0.0) > 0


def test_sharpe_zero_vol_is_nan():
    assert np.isnan(M.sharpe_ratio([0.01, 0.01, 0.01]))


def test_sortino_ge_sharpe_when_downside_small():
    # 하방변동이 전체변동보다 작으면 Sortino >= Sharpe
    rng = np.random.default_rng(1)
    r = rng.normal(0.001, 0.004, 2000)
    assert M.sortino_ratio(r) >= M.sharpe_ratio(r) - 1e-9


def test_cvar_ge_var():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.01, 5000)
    var = M.value_at_risk(r, 0.05)
    cvar = M.conditional_var(r, 0.05)
    assert cvar >= var  # 꼬리평균 손실 ≥ 분위 손실


def test_var_loss_is_positive_for_risky_series():
    r = np.array([-0.05, -0.03, -0.01, 0.0, 0.02, 0.04])
    assert M.value_at_risk(r, 0.2) > 0


def test_max_drawdown_known_path():
    # +10% 후 -50% → 최대낙폭 0.5
    r = np.array([0.10, -0.50, 0.10])
    assert M.max_drawdown(r) == pytest.approx(0.5, abs=1e-9)


def test_information_ratio_zero_when_equal_to_benchmark():
    r = np.array([0.01, -0.02, 0.03, 0.0, 0.015])
    assert np.isnan(M.information_ratio(r, r))  # active=0 → te=0 → nan


def test_zero_coupon_duration_equals_maturity():
    # 무이표채(coupon=0)의 Macaulay duration == 만기
    assert M.macaulay_duration(0.03, 0.0, 5.0, freq=1) == pytest.approx(5.0, abs=1e-9)


def test_modified_lt_macaulay():
    mac = M.macaulay_duration(0.04, 0.05, 10, freq=2)
    mod = M.modified_duration(0.04, 0.05, 10, freq=2)
    assert mod < mac


def test_convexity_positive():
    assert M.convexity(0.04, 0.05, 10, freq=2) > 0


def test_duration_decreases_with_coupon():
    # 쿠폰이 높을수록 듀레이션은 짧아진다(동일 만기·금리)
    low = M.macaulay_duration(0.04, 0.02, 10, freq=2)
    high = M.macaulay_duration(0.04, 0.08, 10, freq=2)
    assert high < low
