"""M4 — 위험조정 포트폴리오 비교: 등가중 vs 평균분산 vs ERC vs CVaR 리스크패리티.

만기별 국고채 총수익을 산출 → 4개 배분의 위험조정 성과(Sharpe/Sortino/CVaR/MDD)를 비교.
연구 근거(Pacific-Basin Finance J. 2025): CVaR 리스크패리티가 Sharpe·Calmar 개선.
"""
from __future__ import annotations

import argparse

import numpy as np

from bond_risk.backtest import bond_total_return, evaluate_strategy
from bond_risk.config import load_config
from bond_risk.data import load_yield_panel
from bond_risk.risk import (
    cvar_risk_parity_weights,
    mean_variance_weights,
    risk_parity_weights,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="실 ECOS 데이터로 재검증")
    args = ap.parse_args()

    cfg = load_config()
    panel = load_yield_panel(
        start=cfg.data.start, end=cfg.data.end,
        maturities=cfg.data.treasury_maturities, grades=[],
        use_synthetic=not args.real, ecos_config=cfg.ecos, seed=cfg.seed,
    )
    ktb = panel[[c for c in panel.columns if c.startswith("KTB_")]].dropna()
    # 만기별 듀레이션 근사(만기≈듀레이션 상한)로 총수익 산출
    dur = {c: float(c.replace("KTB_", "").replace("Y", "")) for c in ktb.columns}
    rets = bond_total_return(ktb, duration=dur, periods=cfg.risk.periods_per_year)
    R = rets.values
    mu = R.mean(axis=0)
    cov = np.cov(R, rowvar=False)

    weights = {
        "EqualWeight": np.full(R.shape[1], 1.0 / R.shape[1]),
        "MeanVariance": mean_variance_weights(mu, cov, risk_aversion=20.0),
        "RiskParity(ERC)": risk_parity_weights(cov),
        "CVaR-RiskParity": cvar_risk_parity_weights(R, alpha=cfg.risk.var_alpha),
    }
    src = "ECOS 실데이터" if args.real and cfg.ecos.has_key else "합성"
    print(f"[M4] 만기축 배분별 위험조정 성과(국고채, {src}, n={len(ktb)}):\n")
    header = f"{'strategy':18s} {'Sharpe':>8s} {'Sortino':>8s} {'CVaR5%':>9s} {'MaxDD':>8s} {'AnnRet':>8s}"
    print(header)
    print("-" * len(header))
    for name, w in weights.items():
        port = R @ w
        m = evaluate_strategy(port, rf=cfg.risk.rf_annual, periods=cfg.risk.periods_per_year,
                              alpha=cfg.risk.var_alpha)
        print(f"{name:18s} {m['sharpe']:8.3f} {m['sortino']:8.3f} "
              f"{m['CVaR_5pct']:9.5f} {m['max_drawdown']:8.4f} {m['ann_return']:8.4f}")
    note = "" if args.real else "  ※ 합성 데이터 기준 예시. --real 로 실 ECOS 재검증 가능."
    if note:
        print(f"\n{note}")


if __name__ == "__main__":
    main()
