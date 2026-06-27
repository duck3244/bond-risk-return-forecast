"""M5-D — 회사채 등급×만기 surface 구성 + 신용 래더 위험조정 포트폴리오.

실 ECOS 앵커(KTB 곡선 + 실 3년 AA-/BBB- 스프레드)에 신용스프레드 기간구조를 모델링해
등급×만기 회사채 수익률 surface 를 만들고, 만기 래더 신용 포트폴리오를 CVaR-RP 등으로 배분한다.
⚠️ 만기 3년은 실측, 그 외 만기 스프레드 형상은 모델(앵커는 실측). 실 다만기 데이터는 FreeSIS/
pykrx 어댑터로 교체 가능.

usage:
  python scripts/m5d_corp_surface.py --real --slope-k 0.5
"""
from __future__ import annotations

import argparse

import numpy as np

from bond_risk.backtest import bond_total_return, evaluate_strategy
from bond_risk.config import load_config
from bond_risk.data import build_corp_surface, credit_spread, load_yield_panel
from bond_risk.risk import cvar_risk_parity_weights, risk_parity_weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--slope-k", type=float, default=0.5, help="스프레드 기간구조 기울기")
    ap.add_argument("--grades", default="AA-,BBB-")
    ap.add_argument("--maturities", default="1,2,3,5,10")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2024-12-31")
    args = ap.parse_args()

    grades = args.grades.split(",")
    cmats = [float(x) for x in args.maturities.split(",")]
    cfg = load_config()
    panel = load_yield_panel(
        start=args.start, end=args.end, maturities=cfg.data.treasury_maturities,
        grades=grades, use_synthetic=not args.real, ecos_config=cfg.ecos, seed=cfg.seed,
    ).dropna()

    surface = build_corp_surface(panel, grades=grades, maturities=cmats, slope_k=args.slope_k)
    spreads = credit_spread(surface)
    src = "ECOS 실데이터(3년 실측)+모델형상" if args.real and cfg.ecos.has_key else "합성"
    print(f"[M5d] 소스={src}  surface={surface.shape}  slope_k={args.slope_k}")
    corp_cols = [c for c in surface.columns if c.startswith("CORP_")]
    print(f"[M5d] 회사채 컬럼({len(corp_cols)}): {corp_cols}\n")

    print("[M5d] 등급×만기 신용스프레드(bp) — 최근 평균:")
    for g in grades:
        row = {f"{int(m)}Y": spreads.get(f"SPREAD_{g}_{m:g}Y_bp")
               for m in cmats if f"SPREAD_{g}_{m:g}Y_bp" in spreads.columns}
        vals = "  ".join(f"{k}={v.tail(60).mean():6.1f}" for k, v in row.items())
        print(f"  {g:4s}: {vals}")

    # 신용 래더 총수익 → 위험조정 배분
    dur = {c: float(c.split("_")[-1].replace("Y", "")) for c in corp_cols}
    rets = bond_total_return(surface[corp_cols], duration=dur, periods=cfg.risk.periods_per_year)
    R = rets.values
    cov = np.cov(R, rowvar=False)
    weights = {
        "EqualWeight": np.full(R.shape[1], 1.0 / R.shape[1]),
        "RiskParity(ERC)": risk_parity_weights(cov),
        "CVaR-RiskParity": cvar_risk_parity_weights(R, alpha=cfg.risk.var_alpha),
    }
    print("\n[M5d] 신용 래더(등급×만기) 위험조정 배분 성과:")
    header = f"  {'strategy':18s} {'Sharpe':>8s} {'CVaR5%':>9s} {'MaxDD':>8s} {'AnnRet':>8s}"
    print(header + "\n  " + "-" * (len(header) - 2))
    for name, w in weights.items():
        m = evaluate_strategy(R @ w, rf=cfg.risk.rf_annual,
                              periods=cfg.risk.periods_per_year, alpha=cfg.risk.var_alpha)
        print(f"  {name:18s} {m['sharpe']:8.3f} {m['CVaR_5pct']:9.5f} "
              f"{m['max_drawdown']:8.4f} {m['ann_return']:8.4f}")
    print("\n  ※ 3년 스프레드=실측, 그 외 만기 형상=모델. FreeSIS/pykrx 어댑터로 실 다만기 교체 가능.")


if __name__ == "__main__":
    main()
