"""수익률곡선 h스텝 예측 공정 비교 — DLNS-X / DLNS / DNS / AR(1) / RandomWalk.

프로토콜(apples-to-apples): 단일 train/test 분할. train 으로 모든 모형을 1회 학습한 뒤,
test 구간에서 '실제 과거(t-h까지)'를 입력으로 h스텝(t) 예측 → 실제값과 RMSE 비교.
신경망은 매 스텝 재학습하지 않고(현실적·공정), 실제 요인 윈도우만 갱신해 입력한다.

연구 교훈을 코드로: DL/거시결합(DLNS-X)이 단순 벤치마크(RW/AR/DNS)를 한국 데이터에서 실제로
능가하는지, 그리고 'horizon 이 길수록' 우위가 생기는지 검증한다. 한 모형이라도 빠지면 결론을
신뢰할 수 없다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bond_risk.curve.benchmarks import AR1Forecaster
from bond_risk.curve.nelson_siegel import DEFAULT_LAMBDA, DynamicNelsonSiegel, ns_loadings


def _rmse(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(actual)) ** 2)))


def _ar_h_step(y0: np.ndarray, phi: np.ndarray, c: np.ndarray, h: int) -> np.ndarray:
    y = y0.copy()
    for _ in range(h):
        y = c + phi * y
    return y


def walk_forward_curve_eval(
    panel: pd.DataFrame,
    maturities,
    train_ratio: float = 0.7,
    lookback: int = 60,
    horizon: int = 1,
    lam: float = DEFAULT_LAMBDA,
    include_dl: bool = True,
    exog: pd.DataFrame | None = None,
    dl_kwargs: dict | None = None,
) -> dict:
    """KTB 패널에 대해 각 모형의 test 구간 h스텝 RMSE(전체·만기별) 산출.

    exog(거시 DataFrame) 제공 시 DLNS-X(거시결합)도 함께 학습·평가한다.

    Returns
    -------
    dict: {"n_test","test_start","horizon","models":{name:{"rmse","rmse_by_maturity"}}}
    """
    mats = np.asarray(maturities, float)
    vals = panel.values.astype(float)
    T = len(vals)
    h = horizon
    loads = ns_loadings(mats, lam)
    pinv = np.linalg.pinv(loads)
    betas = (pinv @ vals.T).T  # (T, 3) 전체 요인(평가 입력용)

    exog_full = None
    if exog is not None:
        exog_full = exog.reindex(panel.index).ffill().bfill().values.astype(float)

    split = int(T * train_ratio)
    test_start = max(split, lookback + h)  # 수준 lookback+1 윈도우가 t-h 에서 시작 가능해야 함
    if test_start >= T:
        raise ValueError("test 구간이 비었습니다. 데이터 길이/lookback/horizon/train_ratio 확인.")

    train_panel = panel.iloc[:split]

    # --- 모형 학습(train 1회) ---
    ar1 = AR1Forecaster().fit(train_panel)
    ar1_phi, ar1_c = ar1.coef_[:, 0], ar1.coef_[:, 1]
    dns = DynamicNelsonSiegel(lam=lam).fit(train_panel, mats)
    dns_phi, dns_c = dns.ar_coef_[:, 0], dns.ar_coef_[:, 1]

    dl = dlx = None
    if include_dl:
        from bond_risk.models.dl_curve import DLNSForecaster

        dl = DLNSForecaster(lookback=lookback, lam=lam, **(dl_kwargs or {}))
        dl.fit(train_panel, mats)
        if exog is not None:
            dlx = DLNSForecaster(lookback=lookback, lam=lam, **(dl_kwargs or {}))
            dlx.fit(train_panel, mats, exog=exog.reindex(train_panel.index).ffill().bfill())

    model_names = ["RandomWalk", "AR(1)", "DNS"]
    if dl:
        model_names.append("DLNS")
    if dlx:
        model_names.append("DLNS-X")

    preds = {m: [] for m in model_names}
    actuals = []
    for t in range(test_start, T):
        a = t - h - lookback                  # 수준 윈도우 시작 인덱스
        y_base = vals[t - h]
        beta_base = betas[t - h]
        actuals.append(vals[t])

        preds["RandomWalk"].append(y_base)    # naive: t-h 값 유지
        preds["AR(1)"].append(_ar_h_step(y_base, ar1_phi, ar1_c, h))
        preds["DNS"].append(loads @ _ar_h_step(beta_base, dns_phi, dns_c, h))
        if dl:
            win = betas[a : t - h + 1]                       # (lookback+1, 3)
            preds["DLNS"].append(loads @ dl.predict_h_from_betas(win, h))
        if dlx:
            win = betas[a : t - h + 1]
            exog_win = exog_full[a + 1 : t - h + 1]          # (lookback, k)
            preds["DLNS-X"].append(loads @ dlx.predict_h_from_betas(win, h, exog_win))

    actuals = np.array(actuals)
    out = {"n_test": len(actuals), "test_start": int(test_start), "horizon": h, "models": {}}
    for name in model_names:
        P = np.array(preds[name])
        by_mat = {f"{m:g}Y": _rmse(P[:, i], actuals[:, i]) for i, m in enumerate(mats)}
        out["models"][name] = {"rmse": _rmse(P, actuals), "rmse_by_maturity": by_mat}
    return out
