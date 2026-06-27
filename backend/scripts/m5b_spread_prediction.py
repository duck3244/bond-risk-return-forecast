"""M5-B — 회사채 신용스프레드(AA-/BBB- 3년) 예측: Ridge/GBR vs AR(1) vs RandomWalk.

가설: 수익률곡선 수준 예측에선 RW가 최강이었지만(M3/M5-A), 신용스프레드는 평균회귀·다요인
구동이라 ML이 RW를 이길 여지가 크다. RMSE(bp)와 방향성 정확도(확대/축소 적중)로 검증한다.

usage:
  python scripts/m5b_spread_prediction.py --real --horizons 5,20,60
"""
from __future__ import annotations

import argparse

from bond_risk.config import load_config
from bond_risk.data import fetch_macro_features, load_yield_panel
from bond_risk.experiments import walk_forward_spread_eval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--horizons", default="5,20,60")
    ap.add_argument("--no-macro", action="store_true", help="거시 피처 제외")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2024-12-31")
    args = ap.parse_args()

    horizons = [int(x) for x in args.horizons.split(",")]
    cfg = load_config()
    panel = load_yield_panel(
        start=args.start, end=args.end, maturities=cfg.data.treasury_maturities,
        grades=["AA-", "BBB-"], use_synthetic=not args.real, ecos_config=cfg.ecos, seed=cfg.seed,
    )
    exog = None
    if args.real and cfg.ecos.has_key and not args.no_macro:
        exog = fetch_macro_features(cfg.ecos, args.start, args.end, bdays_index=panel.index)

    src = "ECOS 실데이터" if args.real and cfg.ecos.has_key else "합성"
    spread_cols = [c for c in panel.columns if c.startswith("CORP_")]
    print(f"[M5b] 소스={src}  패널={panel.shape}  회사채={spread_cols}  거시={'O' if exog is not None else 'X'}\n")

    for h in horizons:
        res = walk_forward_spread_eval(panel, exog=exog, horizon=h, train_ratio=0.7)
        print(f"===== horizon h={h}일 =====")
        for grade, r in res.items():
            print(f"[{grade}]  (test n={r['n_test']})")
            print(f"  {'model':12s} {'RMSE(bp)':>10s} {'방향정확도':>10s}")
            print("  " + "-" * 34)
            ranked = sorted(
                [(n, v) for n, v in r.items() if isinstance(v, dict)],
                key=lambda kv: kv[1]["rmse_bp"],
            )
            for n, v in ranked:
                da = "  n/a " if v["dir_acc"] != v["dir_acc"] else f"{v['dir_acc']:.3f}"
                print(f"  {n:12s} {v['rmse_bp']:10.2f} {da:>10s}")
            best = ranked[0][0]
            print(f"  → 최우수(RMSE): {best}\n")

    print("※ ML이 RW보다 RMSE↓ 또는 방향정확도>0.5 면 스프레드 예측의 실익 입증.")


if __name__ == "__main__":
    main()
