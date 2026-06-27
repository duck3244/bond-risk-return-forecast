"""M3 — DLNS(LSTM/GRU) vs DNS vs AR(1) vs RandomWalk 공정 비교.

실 ECOS 국고채 데이터(키 보유 시) 또는 합성 패널에서 동일 train/test 분할로 1스텝 예측
RMSE를 비교한다. 연구 교훈대로 단순 벤치마크를 반드시 함께 평가해 'DL이 한국 KTB에서
실제로 이기는지'를 검증한다.

usage:
  python scripts/m3_dl_vs_benchmarks.py                 # 합성(빠름)
  python scripts/m3_dl_vs_benchmarks.py --real          # 실 ECOS
  python scripts/m3_dl_vs_benchmarks.py --real --backbone gru --epochs 300
"""
from __future__ import annotations

import argparse

from bond_risk.config import load_config
from bond_risk.data import load_yield_panel
from bond_risk.experiments import walk_forward_curve_eval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="실 ECOS 데이터 사용")
    ap.add_argument("--backbone", default="lstm", choices=["lstm", "gru", "mlp"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2024-12-31")
    args = ap.parse_args()

    cfg = load_config()
    mats = cfg.data.treasury_maturities
    panel = load_yield_panel(
        start=args.start, end=args.end, maturities=mats, grades=[],
        use_synthetic=not args.real, ecos_config=cfg.ecos, seed=cfg.seed,
    )
    ktb_cols = [c for c in panel.columns if c.startswith("KTB_")]
    ktb = panel[ktb_cols].dropna()
    used_mats = [float(c.replace("KTB_", "").replace("Y", "")) for c in ktb_cols]
    src = "ECOS 실데이터" if args.real and cfg.ecos.has_key else "합성"
    print(f"[M3] 소스={src}  패널={ktb.shape}  만기={used_mats}")
    print(f"[M3] backbone={args.backbone} lookback={args.lookback} epochs={args.epochs}\n")

    res = walk_forward_curve_eval(
        ktb, used_mats, train_ratio=0.7, lookback=args.lookback,
        dl_kwargs={"backbone": args.backbone, "epochs": args.epochs},
    )
    print(f"[M3] test 표본수={res['n_test']} (test_start idx={res['test_start']})\n")
    print(f"{'model':12s} {'RMSE(전체)':>12s}")
    print("-" * 26)
    ranked = sorted(res["models"].items(), key=lambda kv: kv[1]["rmse"])
    for name, m in ranked:
        print(f"{name:12s} {m['rmse']:12.5f}")
    best = ranked[0][0]
    print(f"\n[M3] 최우수: {best}")
    print("  ※ DL이 단순 벤치마크를 못 이기면 그 자체가 유효한 결론(한국 저유동성·데이터량 한계).")

    # 만기별 상세(최우수 모형)
    print(f"\n[M3] {best} 만기별 RMSE:")
    for k, v in ranked[0][1]["rmse_by_maturity"].items():
        print(f"  {k:>4s}  {v:.5f}")


if __name__ == "__main__":
    main()
