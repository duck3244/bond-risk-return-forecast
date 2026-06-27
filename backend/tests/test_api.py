"""FastAPI 엔드포인트 + 서비스 레이어 테스트 (합성 데이터, 오프라인)."""
import pytest

fastapi = pytest.importorskip("fastapi")
from app import service  # noqa: E402
from app.api import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app)
# 테스트 속도: 짧은 구간 합성 패널
S, E, SRC = "2019-01-01", "2020-12-31", "synthetic"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "ecos_has_key" in r.json()


def test_yield_curve_endpoint():
    r = client.get("/yield-curve", params={"start": S, "end": E, "source": SRC})
    assert r.status_code == 200
    body = r.json()
    assert len(body["maturities"]) == len(body["observed"])
    assert len(body["fitted_maturities"]) == len(body["fitted"])
    assert set(body["ns_betas"]) == {"level", "slope", "curvature"}


def test_series_endpoint_and_404():
    r = client.get("/series/KTB_3Y", params={"start": S, "end": E, "source": SRC})
    assert r.status_code == 200
    assert len(r.json()["values"]) > 0
    assert client.get("/series/NOPE", params={"start": S, "end": E}).status_code == 404


def test_credit_surface_endpoint():
    r = client.get("/credit-surface", params={"slope_k": 0.5, "start": S, "end": E, "source": SRC})
    assert r.status_code == 200
    body = r.json()
    assert "AA-" in body["spreads_bp"]
    assert len(body["spreads_bp"]["AA-"]["latest"]) == len(body["maturities"])


def test_spread_forecast_endpoint():
    r = client.get("/spread-forecast",
                   params={"horizon": 20, "kind": "ridge", "start": S, "end": E, "source": SRC})
    assert r.status_code == 200
    body = r.json()
    assert body["horizon"] == 20
    for r_ in body["grades"].values():
        assert "RandomWalk" in r_["models"] and "ridge" in r_["models"]


def test_portfolio_endpoint_ktb_and_corp():
    for uni in ("ktb", "corp"):
        r = client.get("/portfolio",
                       params={"universe": uni, "start": S, "end": E, "source": SRC})
        assert r.status_code == 200
        body = r.json()
        allocs = body["allocations"]
        assert "CVaR-RiskParity" in allocs
        # 가중치 길이 = 자산 수, 합 ≈ 1
        w = allocs["CVaR-RiskParity"]["weights"]
        assert len(w) == len(body["assets"])
        assert abs(sum(w) - 1.0) < 1e-6


def test_credit_risk_endpoint():
    r = client.get("/credit-risk",
                   params={"lgd": 0.6, "start": S, "end": E, "source": SRC})
    assert r.status_code == 200
    body = r.json()
    assert "AA-" in body["items"]
    row = body["items"]["AA-"][0]
    # EL + 위험프리미엄 = 스프레드
    assert abs(row["el_spread_bp"] + row["risk_premium_bp"] - row["spread_bp"]) < 1e-6
    assert 0.0 <= row["pd_market_rn"] <= 1.0


def test_credit_risk_lgd_validation():
    assert client.get("/credit-risk", params={"lgd": 0}).status_code == 422
    assert client.get("/credit-risk", params={"lgd": 1.5}).status_code == 422


def test_invalid_source_rejected():
    r = client.get("/yield-curve", params={"source": "bogus"})
    assert r.status_code == 422  # pattern 검증 실패


def test_service_cache_returns_same_object():
    a = service.get_panel(S, E, SRC)
    b = service.get_panel(S, E, SRC)
    assert a is b  # 동일 키 → 캐시 재사용
