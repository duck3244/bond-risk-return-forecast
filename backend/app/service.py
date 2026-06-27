"""대시보드 분석 서비스 — FastAPI·Streamlit 공유. JSON 친화 dict 반환.

데이터는 (start,end,source) 키로 메모리 캐시. source="ecos" 면 실데이터(키 필요),
아니면 합성 패널(오프라인). 무거운 계산(스프레드 ML)은 ridge 기본으로 가볍게 유지.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bond_risk.backtest import bond_total_return, evaluate_strategy
from bond_risk.config import load_config
from bond_risk.curve.nelson_siegel import fit_nelson_siegel, ns_yield
from bond_risk.data import (
    build_corp_surface,
    credit_spread,
    fetch_macro_features,
    load_yield_panel,
)
from bond_risk.experiments import walk_forward_spread_eval
from bond_risk.risk import (
    credit_metrics,
    cvar_risk_parity_weights,
    mean_variance_weights,
    risk_parity_weights,
)

_PANEL_CACHE: dict = {}
DEFAULT_START = "2015-01-01"
DEFAULT_END = "2024-12-31"


def _f(x) -> float:
    return float(x)


def get_panel(start: str = DEFAULT_START, end: str = DEFAULT_END, source: str = "synthetic"):
    """수익률 패널 로딩(+캐시). source: 'synthetic' | 'ecos'."""
    key = (start, end, source)
    if key not in _PANEL_CACHE:
        cfg = load_config()
        _PANEL_CACHE[key] = load_yield_panel(
            start=start, end=end, maturities=cfg.data.treasury_maturities,
            grades=["AA-", "BBB-"], use_synthetic=(source != "ecos"),
            ecos_config=cfg.ecos, seed=cfg.seed,
        ).dropna()
    return _PANEL_CACHE[key]


def data_status() -> dict:
    """ECOS 키 보유 여부 등 데이터 상태."""
    cfg = load_config()
    return {"ecos_has_key": bool(cfg.ecos.has_key),
            "default_start": DEFAULT_START, "default_end": DEFAULT_END}


def _ktb(panel: pd.DataFrame):
    cols = [c for c in panel.columns if c.startswith("KTB_")]
    mats = [float(c.replace("KTB_", "").replace("Y", "")) for c in cols]
    return cols, np.array(mats, float)


def yield_curve(start=DEFAULT_START, end=DEFAULT_END, source="synthetic") -> dict:
    """최신 국고채 수익률곡선(관측) + Nelson-Siegel 적합 곡선."""
    panel = get_panel(start, end, source)
    cols, mats = _ktb(panel)
    last = panel.iloc[-1][cols].values.astype(float)
    betas = fit_nelson_siegel(mats, last)
    fine = np.linspace(float(mats.min()), float(mats.max()), 40)
    fitted = ns_yield(fine, *betas)
    return {
        "date": str(panel.index[-1].date()),
        "maturities": [_f(m) for m in mats],
        "observed": [_f(v) for v in last],
        "ns_betas": {"level": _f(betas[0]), "slope": _f(betas[1]), "curvature": _f(betas[2])},
        "fitted_maturities": [_f(m) for m in fine],
        "fitted": [_f(v) for v in fitted],
    }


def series_history(label: str, start=DEFAULT_START, end=DEFAULT_END, source="synthetic") -> dict:
    """단일 컬럼(예: KTB_3Y) 시계열."""
    panel = get_panel(start, end, source)
    if label not in panel.columns:
        raise KeyError(f"{label} 없음. 가용: {list(panel.columns)}")
    s = panel[label]
    return {"label": label, "dates": [str(d.date()) for d in s.index],
            "values": [_f(v) for v in s.values]}


def credit_surface(slope_k=0.5, start=DEFAULT_START, end=DEFAULT_END, source="synthetic",
                   grades=("AA-", "BBB-"), maturities=(1, 2, 3, 5, 10)) -> dict:
    """등급×만기 신용스프레드(bp) surface — 최신 스냅샷 + 평균."""
    panel = get_panel(start, end, source)
    surf = build_corp_surface(panel, grades=list(grades), maturities=list(maturities),
                              slope_k=slope_k)
    sp = credit_spread(surf)
    mats = list(maturities)
    rows = {}
    for g in grades:
        cols = [f"SPREAD_{g}_{m:g}Y_bp" for m in mats if f"SPREAD_{g}_{m:g}Y_bp" in sp.columns]
        rows[g] = {
            "latest": [_f(sp[c].iloc[-1]) for c in cols],
            "mean": [_f(sp[c].mean()) for c in cols],
        }
    return {"date": str(panel.index[-1].date()), "maturities": [_f(m) for m in mats],
            "grades": list(grades), "spreads_bp": rows, "slope_k": _f(slope_k)}


def spread_forecast(horizon=20, kind="ridge", start=DEFAULT_START, end=DEFAULT_END,
                    source="synthetic", with_macro=True) -> dict:
    """등급별 신용스프레드 h스텝 예측 성과(RMSE bp·방향정확도). RW/AR(1) + ML(kind)."""
    panel = get_panel(start, end, source)
    exog = None
    if source == "ecos" and with_macro:
        cfg = load_config()
        if cfg.ecos.has_key:
            exog = fetch_macro_features(cfg.ecos, start, end, bdays_index=panel.index)
    res = walk_forward_spread_eval(panel, exog=exog, horizon=horizon, models=(kind,))
    out = {"horizon": horizon, "kind": kind, "grades": {}}
    for col, r in res.items():
        out["grades"][col] = {
            "n_test": r["n_test"],
            "models": {n: {"rmse_bp": _f(v["rmse_bp"]),
                           "dir_acc": (None if v["dir_acc"] != v["dir_acc"] else _f(v["dir_acc"]))}
                       for n, v in r.items() if isinstance(v, dict)},
        }
    return out


def credit_risk(lgd=0.6, start=DEFAULT_START, end=DEFAULT_END, source="synthetic",
                grades=("AA-", "BBB-"), maturities=(1, 2, 3, 5, 10), slope_k=0.5) -> dict:
    """등급×만기 신용위험(PD/LGD) — 실 스프레드 → 위험중립 PD·등급 PD·EL·위험프리미엄 분해.

    등급명(AA-/BBB-)을 신용등급으로 사용. 만기를 PD 호라이즌(누적)으로 사용.
    ⚠️ 등급 PD 는 글로벌 proxy, 시장 PD 는 위험중립(실세계 PD 과대) — 격차=위험프리미엄.
    """
    panel = get_panel(start, end, source)
    surf = build_corp_surface(panel, grades=list(grades), maturities=list(maturities),
                              slope_k=slope_k)
    sp = credit_spread(surf)
    out = {"lgd": _f(lgd), "date": str(panel.index[-1].date()),
           "maturities": [_f(m) for m in maturities], "grades": list(grades), "items": {}}
    for g in grades:
        rows = []
        for m in maturities:
            col = f"SPREAD_{g}_{m:g}Y_bp"
            if col not in sp.columns:
                continue
            spread_bp = _f(sp[col].iloc[-1])
            cm = credit_metrics(spread_bp, rating=g, lgd=lgd, horizon_years=float(m))
            rows.append({
                "maturity": _f(m), "spread_bp": spread_bp,
                "pd_market_rn": _f(cm["pd_market_rn"]),
                "pd_rating": _f(cm["pd_rating"]),
                "el_rating": _f(cm["el_rating"]),
                "el_spread_bp": _f(cm["decomposition"]["el_spread_bp"]),
                "risk_premium_bp": _f(cm["decomposition"]["risk_premium_bp"]),
            })
        out["items"][g] = rows
    return out


def portfolio(universe="ktb", alpha=0.05, start=DEFAULT_START, end=DEFAULT_END,
              source="synthetic", slope_k=0.5) -> dict:
    """위험조정 배분(EqualWeight/ERC/CVaR-RP) 가중치 + 성과지표.

    universe: 'ktb'(국고채 만기축) | 'corp'(회사채 등급×만기 래더).
    """
    panel = get_panel(start, end, source)
    cfg = load_config()
    if universe == "corp":
        surf = build_corp_surface(panel, slope_k=slope_k)
        cols = [c for c in surf.columns if c.startswith("CORP_")]
        dur = {c: float(c.split("_")[-1].replace("Y", "")) for c in cols}
        rets = bond_total_return(surf[cols], duration=dur, periods=cfg.risk.periods_per_year)
    else:
        cols, _ = _ktb(panel)
        dur = {c: float(c.replace("KTB_", "").replace("Y", "")) for c in cols}
        rets = bond_total_return(panel[cols], duration=dur, periods=cfg.risk.periods_per_year)
    R = rets.values
    mu, cov = R.mean(axis=0), np.cov(R, rowvar=False)
    allocs = {
        "EqualWeight": np.full(R.shape[1], 1.0 / R.shape[1]),
        "RiskParity(ERC)": risk_parity_weights(cov),
        "CVaR-RiskParity": cvar_risk_parity_weights(R, alpha=alpha),
        "MeanVariance": mean_variance_weights(mu, cov, risk_aversion=20.0),
    }
    out = {"universe": universe, "assets": list(cols), "allocations": {}}
    for name, w in allocs.items():
        m = evaluate_strategy(R @ w, rf=cfg.risk.rf_annual,
                              periods=cfg.risk.periods_per_year, alpha=alpha)
        out["allocations"][name] = {
            "weights": [_f(x) for x in w],
            "metrics": {k: (None if (isinstance(v, float) and v != v) else _f(v))
                        for k, v in m.items()},
        }
    return out
