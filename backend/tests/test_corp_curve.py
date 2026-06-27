"""회사채 등급×만기 surface 빌더 테스트."""
import numpy as np
import pytest

from bond_risk.data import build_corp_surface, credit_spread, synthetic_yield_panel
from bond_risk.data.corp_curve import (
    FreeSISCorpCurve,
    PykrxCorpCurve,
    spread_shape,
)

MATS = [1, 3, 5, 10, 20, 30]


def _panel():
    return synthetic_yield_panel("2019-01-01", "2020-12-31", MATS, grades=["AA-", "BBB-"])


def test_spread_shape_anchor_is_one():
    sh = spread_shape([1, 3, 5, 10], slope_k=0.5)
    # 만기 3년(anchor)에서 형상=1
    assert sh[1] == pytest.approx(1.0)
    # 단조 증가(slope_k>0)
    assert np.all(np.diff(sh) > 0)


def test_spread_shape_flat_when_k_zero():
    sh = spread_shape([1, 3, 5, 10], slope_k=0.0)
    assert np.allclose(sh, 1.0)


def test_build_corp_surface_columns_and_anchor():
    panel = _panel()
    surf = build_corp_surface(panel, grades=["AA-", "BBB-"], maturities=[1, 3, 5, 10])
    # 등급×만기 컬럼 생성
    for g in ["AA-", "BBB-"]:
        for m in [1, 3, 5, 10]:
            assert f"CORP_{g}_{m:g}Y" in surf.columns
    # 국고채 컬럼 보존
    assert "KTB_3Y" in surf.columns
    # 만기 3년은 원본 회사채를 정확히 복원(앵커 실측 보존)
    assert np.allclose(surf["CORP_AA-_3Y"].values, panel["CORP_AA-_3Y"].values, atol=1e-9)


def test_surface_spread_increases_with_maturity():
    panel = _panel()
    surf = build_corp_surface(panel, grades=["AA-"], maturities=[1, 3, 5, 10], slope_k=0.5)
    sp = credit_spread(surf)
    # 평균 스프레드가 만기 따라 증가(기간구조 우상향)
    m1 = sp["SPREAD_AA-_1Y_bp"].mean()
    m10 = sp["SPREAD_AA-_10Y_bp"].mean()
    assert m10 > m1 > 0


def test_build_corp_surface_requires_anchor():
    panel = synthetic_yield_panel("2020-01-01", "2020-06-30", MATS, grades=[])  # 회사채 없음
    with pytest.raises(ValueError):
        build_corp_surface(panel, grades=["AA-"], maturities=[1, 3, 5])


def test_real_source_adapters_are_stubs():
    for src in (FreeSISCorpCurve(), PykrxCorpCurve()):
        with pytest.raises(NotImplementedError):
            src.fetch("2024-01-01", "2024-12-31", ["AA-"], [1, 3, 5])
