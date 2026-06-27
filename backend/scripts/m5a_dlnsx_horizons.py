"""M5-A — DLNS-X(거시결합) vs DLNS / DNS / AR(1) / RW, 다중 horizon 비교.

가설: 1일 horizon 에서는 단순 벤치마크가 우월(M3 확인). 거시변수(기준금리·CPI YoY·M2 YoY)
결합과 '더 긴 horizon(주·월 단위)'에서 DL이 가치를 입증하는지 검증한다.

usage:
  python scripts/m5a_dlnsx_horizons.py --real                 # 실 ECOS(국고채+거시)
  python scripts/m5a_dlnsx_horizons.py --real --horizons 1,5,20,60 --epochs 300
"""
from __future__ import annotations

import argparse

from bond_risk.config import load_config
from bond_risk.data import fetch_macro_features, load_yield_panel
from bond_risk.experiments import walk_forward_curve_eval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="실 ECOS 데이터 사용")
    ap.add_argument("--backbone", default="lstm", choices=["lstm", "gru", "mlp"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--horizons", default="1,5,20,60")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2024-12-31")
    args = ap.parse_args()

    horizons = [int(x) for x in args.horizons.split(",")]
    cfg = load_config()
    mats = cfg.data.treasury_maturities
    panel = load_yield_panel(
        start=args.start, end=args.end, maturities=mats, grades=[],
        use_synthetic=not args.real, ecos_config=cfg.ecos, seed=cfg.seed,
    )
    ktb_cols = [c for c in panel.columns if c.startswith("KTB_")]
    ktb = panel[ktb_cols].dropna()
    used_mats = [float(c.replace("KTB_", "").replace("Y", "")) for c in ktb_cols]

    exog = None
    macro_note = "거시 없음"
    if args.real and cfg.ecos.has_key:
        exog = fetch_macro_features(cfg.ecos, args.start, args.end, bdays_index=ktb.index)
        ktb = ktb.loc[ktb.index.isin(exog.index)]  # 거시 가용 구간으로 정렬
        macro_note = f"거시={list(exog.columns)}"

    src = "ECOS 실데이터" if args.real and cfg.ecos.has_key else "합성"
    print(f"[M5a] 소스={src}  KTB={ktb.shape}  {macro_note}")
    print(f"[M5a] backbone={args.backbone} lookback={args.lookback} epochs={args.epochs}\n")

    dl_kwargs = {"backbone": args.backbone, "epochs": args.epochs}
    rows = {}
    n_tests = {}
    for h in horizons:
        res = walk_forward_curve_eval(
            ktb, used_mats, train_ratio=0.7, lookback=args.lookback, horizon=h,
            exog=exog, dl_kwargs=dl_kwargs,
        )
        n_tests[h] = res["n_test"]
        for name, m in res["models"].items():
            rows.setdefault(name, {})[h] = m["rmse"]

    # 표: 행=모형, 열=horizon
    names = ["RandomWalk", "AR(1)", "DNS", "DLNS", "DLNS-X"]
    names = [n for n in names if n in rows]
    head = "model".ljust(12) + "".join(f"h={h:<8d}" for h in horizons)
    print(head)
    print("-" * len(head))
    for name in names:
        line = name.ljust(12) + "".join(f"{rows[name][h]:<10.5f}" for h in horizons)
        print(line)
    print("\nhorizon별 test 표본수:", {h: n_tests[h] for h in horizons})

    # horizon별 최우수
    print("\n[M5a] horizon별 최우수 모형:")
    for h in horizons:
        best = min(names, key=lambda n: rows[n][h])
        print(f"  h={h:>3d}일:  {best}  (RMSE={rows[best][h]:.5f})")
    print("\n  ※ DLNS-X가 긴 horizon에서 RW/DNS를 이기면 거시결합의 가치 입증. 아니면 그것도 결론.")


if __name__ == "__main__":
    main()
