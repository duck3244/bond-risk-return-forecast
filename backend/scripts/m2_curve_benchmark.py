"""M2 — DNS vs RandomWalk vs AR(1) 수익률곡선 1스텝 예측 백테스트(워크포워드 RMSE).

연구 교훈: ML/DL 우위는 데이터·horizon 의존적이며 47년 미국국채에서는 RW/ARIMA 가
전반 우월. 따라서 단순 벤치마크를 1급으로 두고 공정 비교한다.
"""
from __future__ import annotations

import numpy as np

from bond_risk.config import load_config
from bond_risk.curve import AR1Forecaster, DynamicNelsonSiegel, RandomWalkForecaster
from bond_risk.data import load_yield_panel


def walk_forward_rmse(panel, maturities, model_factory, h=1, min_train=250):
    cols = [c for c in panel.columns if c.startswith("KTB_")]
    ktb = panel[cols]
    errs = []
    for t in range(min_train, len(ktb) - h):
        train = ktb.iloc[:t]
        model = model_factory()
        if isinstance(model, DynamicNelsonSiegel):
            model.fit(train, maturities)
        else:
            model.fit(train)
        pred = model.forecast(h)
        actual = ktb.iloc[t + h - 1].values
        errs.append((pred - actual) ** 2)
    return float(np.sqrt(np.mean(errs)))


def main() -> None:
    cfg = load_config()
    mats = np.array(cfg.data.treasury_maturities, float)
    panel = load_yield_panel(
        start=cfg.data.start, end=cfg.data.end,
        maturities=cfg.data.treasury_maturities, use_synthetic=True, seed=cfg.seed,
    )
    models = {
        "RandomWalk": RandomWalkForecaster,
        "AR(1)": AR1Forecaster,
        "DNS": DynamicNelsonSiegel,
    }
    print("[M2] 워크포워드 1스텝 예측 RMSE (낮을수록 우수):")
    for name, factory in models.items():
        rmse = walk_forward_rmse(panel, mats, factory, h=1)
        print(f"  {name:12s}  RMSE={rmse:.4f}")
    print("\n  ※ DL(M3) 구현 시 동일 분할에서 위 벤치마크와 비교할 것.")


if __name__ == "__main__":
    main()
