"""M1 — 수익률 패널 구축(실데이터 시도 → 합성 폴백) + 신용스프레드·기간구조 피처 산출.

usage:
  python scripts/m1_build_panel.py            # config 기반(기본 합성)
  python scripts/m1_build_panel.py --real      # pykrx 실데이터 시도
"""
from __future__ import annotations

import argparse

from bond_risk.config import load_config
from bond_risk.data import credit_spread, load_yield_panel, term_structure_features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="pykrx 실데이터 시도(실패 시 합성)")
    args = ap.parse_args()

    cfg = load_config()
    panel = load_yield_panel(
        start=cfg.data.start,
        end=cfg.data.end,
        maturities=cfg.data.treasury_maturities,
        grades=cfg.data.corporate_grades,
        use_synthetic=not args.real,
        seed=cfg.seed,
    )
    spreads = credit_spread(panel)
    feats = term_structure_features(panel)

    print(f"[M1] 패널 shape={panel.shape}  기간={panel.index.min().date()}~{panel.index.max().date()}")
    print(f"[M1] 컬럼: {list(panel.columns)}")
    print("\n[M1] 수익률(%) tail:")
    print(panel.tail(3).round(3).to_string())
    print("\n[M1] 신용스프레드(bp) tail:")
    print(spreads.tail(3).round(1).to_string())
    print("\n[M1] 기간구조 피처 tail:")
    print(feats.tail(3).round(3).to_string())


if __name__ == "__main__":
    main()
