"""데이터 패널·파생피처 테스트."""
import numpy as np

from bond_risk.data import (
    credit_spread,
    load_yield_panel,
    synthetic_yield_panel,
    term_structure_features,
)


def test_synthetic_panel_schema():
    p = synthetic_yield_panel("2020-01-01", "2020-12-31", [1, 3, 5, 10], ["AA-", "BBB-"])
    assert "KTB_1Y" in p.columns and "KTB_10Y" in p.columns
    assert any(c.startswith("CORP_AA-") for c in p.columns)
    assert (p.values > 0).all()  # 수익률 양수


def test_synthetic_reproducible():
    a = synthetic_yield_panel("2020-01-01", "2020-06-30", [1, 5, 10], seed=7)
    b = synthetic_yield_panel("2020-01-01", "2020-06-30", [1, 5, 10], seed=7)
    assert np.allclose(a.values, b.values)


def test_credit_spread_positive():
    p = synthetic_yield_panel("2020-01-01", "2020-12-31", [1, 3, 5, 10], ["AA-", "BBB-"])
    sp = credit_spread(p)
    assert sp.shape[1] > 0
    # 회사채 스프레드는 양수(회사채 > 국고채)
    assert (sp.mean() > 0).all()
    # BBB- 스프레드가 AA- 보다 크다(신용위험 단조성)
    aa = sp[[c for c in sp.columns if "AA-" in c]].mean().mean()
    bbb = sp[[c for c in sp.columns if "BBB-" in c]].mean().mean()
    assert bbb > aa


def test_term_structure_features():
    p = synthetic_yield_panel("2020-01-01", "2020-12-31", [1, 3, 5, 10, 20, 30], [])
    f = term_structure_features(p)
    assert set(["level", "slope", "curvature", "short_rate"]).issubset(f.columns)
    assert len(f) == len(p)


def test_load_yield_panel_synthetic_fallback():
    # use_synthetic=False 라도 pykrx 없으면 합성으로 폴백(예외 없이 동작)
    p = load_yield_panel("2020-01-01", "2020-03-31", [1, 3, 5], use_synthetic=False)
    assert len(p) > 0 and "KTB_1Y" in p.columns
