"""PD/LGD 신용위험 모듈 테스트."""
import math

import pytest

from bond_risk.risk import credit as C


def test_rating_pd_monotonic_across_ratings():
    order = ["AAA", "AA-", "A", "BBB-", "BB", "B", "CCC"]
    pds = [C.rating_pd(r) for r in order]
    # 등급 하락 → PD 증가(단조)
    assert all(pds[i] < pds[i + 1] for i in range(len(pds) - 1))


def test_rating_pd_horizon_cumulative():
    p1 = C.rating_pd("BBB-", 1)
    p5 = C.rating_pd("BBB-", 5)
    assert p5 > p1
    # 누적 공식 일치
    assert p5 == pytest.approx(1 - (1 - C.RATING_PD_1Y["BBB-"]) ** 5)


def test_rating_pd_unknown_raises():
    with pytest.raises(KeyError):
        C.rating_pd("ZZZ")


def test_spread_implied_pd_credit_triangle():
    # 600bp, LGD 0.6 → hazard 0.1/yr, 1년 PD_RN = 1-exp(-0.1)
    pd = C.spread_implied_pd(600, lgd=0.6, horizon_years=1)
    assert pd == pytest.approx(1 - math.exp(-0.1), rel=1e-6)
    # 스프레드↑ → PD↑, 호라이즌↑ → PD↑
    assert C.spread_implied_pd(1200, 0.6) > C.spread_implied_pd(600, 0.6)
    assert C.spread_implied_pd(600, 0.6, 3) > C.spread_implied_pd(600, 0.6, 1)


def test_spread_implied_pd_in_unit_interval():
    for s in [0, 50, 700, 5000, 50000]:
        pd = C.spread_implied_pd(s, 0.6, 5)
        assert 0.0 <= pd <= 1.0


def test_lgd_recovery_and_bounds():
    assert C.lgd_from_recovery(0.4) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        C.lgd_from_recovery(1.5)
    with pytest.raises(ValueError):
        C.spread_implied_pd(100, lgd=0.0)


def test_expected_and_unexpected_loss():
    assert C.expected_loss(0.1, 0.6) == pytest.approx(0.06)
    # UL 은 PD=0.5 부근에서 최대, 0/1 에서 0
    assert C.unexpected_loss(0.0, 0.6) == 0.0
    assert C.unexpected_loss(0.5, 0.6) > C.unexpected_loss(0.1, 0.6)


def test_decompose_spread_el_plus_premium():
    d = C.decompose_spread(700, "BBB-", lgd=0.6)
    # EL + 위험프리미엄 = 시장 스프레드
    assert d["el_spread_bp"] + d["risk_premium_bp"] == pytest.approx(700)
    # BBB- 는 위험프리미엄이 EL 보다 큼(투자등급 스프레드 대부분이 프리미엄)
    assert d["risk_premium_bp"] > d["el_spread_bp"]


def test_credit_metrics_full():
    m = C.credit_metrics(700, rating="BBB-", lgd=0.6, horizon_years=3)
    assert m["pd_market_rn"] > m["pd_rating"]  # 위험중립 > 실세계
    assert "decomposition" in m and "el_rating" in m


def test_credit_metrics_without_rating():
    m = C.credit_metrics(100, rating=None)
    assert "pd_market_rn" in m and "pd_rating" not in m
