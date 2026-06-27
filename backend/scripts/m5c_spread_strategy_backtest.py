"""M5-C — 신용 타이밍 전략 백테스트: M5-B 스프레드 방향예측 → 위험조정 수익.

축소 예측 시 회사채(신용) 보유, 확대 예측 시 회피(또는 숏). 전략 vs 매수보유의
Sharpe/Sortino/CVaR/MDD/IR 을 비교해 스프레드 예측의 실익을 '수익'으로 연결한다.

usage:
  python scripts/m5c_spread_strategy_backtest.py --real --horizon 20 --kind gbr
  python scripts/m5c_spread_strategy_backtest.py --real --horizon 20 --short --cost-bp 1
"""
from __future__ import annotations

import argparse

from bond_risk.config import load_config
from bond_risk.data import fetch_macro_features, load_yield_panel
from bond_risk.experiments import backtest_spread_timing


def _fmt(m: dict) -> str:
    return (f"Sharpe={m['sharpe']:6.3f}  Sortino={m['sortino']:6.3f}  "
            f"CVaR5%={m['CVaR_5pct']:.5f}  MaxDD={m['max_drawdown']:.4f}  "
            f"AnnRet={m['ann_return']:+.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--kind", default="gbr", choices=["ridge", "gbr"])
    ap.add_argument("--short", action="store_true", help="확대 예측 시 숏 허용")
    ap.add_argument("--cost-bp", type=float, default=0.0, help="포지션 변경 비용(bp)")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2024-12-31")
    args = ap.parse_args()

    cfg = load_config()
    panel = load_yield_panel(
        start=args.start, end=args.end, maturities=cfg.data.treasury_maturities,
        grades=["AA-", "BBB-"], use_synthetic=not args.real, ecos_config=cfg.ecos, seed=cfg.seed,
    )
    exog = None
    if args.real and cfg.ecos.has_key:
        exog = fetch_macro_features(cfg.ecos, args.start, args.end, bdays_index=panel.index)

    src = "ECOS 실데이터" if args.real and cfg.ecos.has_key else "합성"
    spread_cols = [c.replace("CORP_", "SPREAD_").replace("_3Y", "_3Y_bp")
                   for c in panel.columns if c.startswith("CORP_")]
    mode = "long/short" if args.short else "long/flat"
    print(f"[M5c] 소스={src}  전략={args.kind} h={args.horizon}일 {mode} 비용={args.cost_bp}bp\n")

    for col in spread_cols:
        res = backtest_spread_timing(
            panel, col, exog=exog, horizon=args.horizon, model_kind=args.kind,
            allow_short=args.short, cost_bp=args.cost_bp,
            rf_annual=cfg.risk.rf_annual, alpha=cfg.risk.var_alpha,
        )
        print(f"[{col}]  test n={res['n_test']}  신용보유비중={res['pct_long']:.1%}")
        print(f"  전략    : {_fmt(res['strategy'])}  IR={res['strategy'].get('information_ratio', float('nan')):.3f}")
        print(f"  매수보유: {_fmt(res['buy_hold'])}")
        s, b = res["strategy"], res["buy_hold"]
        verdict = "✅ 전략 우위" if s["sharpe"] > b["sharpe"] else "❌ 매수보유 우위"
        print(f"  → {verdict} (Sharpe {s['sharpe']:.3f} vs {b['sharpe']:.3f})\n")

    print("※ 신용 초과수익(듀레이션매칭 국채 대비) 기준. 거래비용·유동성은 단순화.")


if __name__ == "__main__":
    main()
