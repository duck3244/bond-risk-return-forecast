"""신용스프레드 h스텝 예측 공정 비교 — Ridge/GBR vs AR(1) vs RandomWalk.

타깃: 회사채 등급별 신용스프레드(bp). 평가지표 두 가지를 모두 산출한다.
  - RMSE(bp): 점예측 정확도
  - 방향성 정확도(directional accuracy): 스프레드 확대/축소 방향을 맞춘 비율
    (위험조정 트레이딩에선 방향이 핵심 — RW는 Δ=0 이라 방향 신호 없음 → NaN)

프로토콜: 단일 train/test 분할, train 1회 학습 후 test 에서 '실제 과거(t-h)' 피처로 h스텝 예측.
누수 방지: 학습 표본은 타깃 시점이 train 구간 내(i+h < split)인 것만 사용.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bond_risk.data.panel import credit_spread, term_structure_features
from bond_risk.models.spread import SpreadForecaster


def build_spread_dataset(
    panel: pd.DataFrame,
    exog: pd.DataFrame | None = None,
    momentum: tuple[int, ...] = (5, 20),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """패널 → (피처 X, 타깃 스프레드 S). 피처: 기간구조·자금시장·스프레드 수준/모멘텀·거시."""
    spreads = credit_spread(panel)              # bp
    feats = term_structure_features(panel)      # level/slope/curvature/short_rate

    # 자금시장 스트레스: CD - 콜 (있으면)
    if "CD_91D" in panel.columns and "CALL_ON" in panel.columns:
        feats = feats.assign(cd_call=panel["CD_91D"] - panel["CALL_ON"])

    # 스프레드 수준 + 모멘텀(과거 변화) — 평균회귀·추세 신호
    for c in spreads.columns:
        feats[c + "_lvl"] = spreads[c]
        for k in momentum:
            feats[c + f"_mom{k}"] = spreads[c].diff(k)

    if exog is not None:
        ex = exog.reindex(panel.index).ffill().bfill()
        for c in ex.columns:
            feats[c] = ex[c]

    feats = feats.dropna()
    spreads = spreads.loc[feats.index]
    return feats, spreads


def _dir_acc(pred_change: np.ndarray, actual_change: np.ndarray) -> float:
    """방향성 정확도 — 실제 변화가 0이 아닌 표본에서 부호 일치 비율."""
    mask = actual_change != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.sign(pred_change[mask]) == np.sign(actual_change[mask])))


def walk_forward_spread_eval(
    panel: pd.DataFrame,
    exog: pd.DataFrame | None = None,
    horizon: int = 5,
    train_ratio: float = 0.7,
    models: tuple[str, ...] = ("ridge", "gbr"),
    momentum: tuple[int, ...] = (5, 20),
    seed: int = 42,
) -> dict:
    """등급별 스프레드 h스텝 예측 RMSE(bp)·방향성 정확도. RW/AR(1) + ML 비교.

    Returns
    -------
    dict: {grade_col: {"n_test", model: {"rmse_bp","dir_acc"}}}
    """
    F, S = build_spread_dataset(panel, exog, momentum)
    Fv = F.values.astype(float)
    T = len(F)
    h = horizon
    split = int(T * train_ratio)
    test_start = max(split, max(momentum) + h)
    if test_start >= T:
        raise ValueError("test 구간이 비었습니다. 데이터 길이/horizon/train_ratio 확인.")

    out: dict = {}
    for col in S.columns:
        s = S[col].values.astype(float)

        # 학습 표본: 타깃 시점 i+h 가 train 내(<split)인 것만 → 누수 방지
        tr_i = np.arange(0, split - h)
        Xtr, ytr = Fv[tr_i], s[tr_i + h] - s[tr_i]      # Δ 타깃
        fitted = {m: SpreadForecaster(kind=m, seed=seed).fit(Xtr, ytr) for m in models}

        # AR(1) on 스프레드 수준(train 적합)
        s0, s1 = s[: split - 1], s[1:split]
        A = np.column_stack([np.ones_like(s0), s0])
        (c_ar, phi_ar), *_ = np.linalg.lstsq(A, s1, rcond=None)

        names = ["RandomWalk", "AR(1)", *models]
        preds = {n: [] for n in names}
        actual = []
        for t in range(test_start, T):
            base = s[t - h]
            x = Fv[t - h][None]
            actual.append(s[t])
            preds["RandomWalk"].append(base)              # Δ=0
            y = base
            for _ in range(h):
                y = c_ar + phi_ar * y
            preds["AR(1)"].append(y)
            for m in models:
                preds[m].append(base + fitted[m].predict(x)[0])

        actual = np.array(actual)
        base_arr = s[np.arange(test_start, T) - h]
        actual_change = actual - base_arr
        res = {"n_test": int(len(actual))}
        for n in names:
            P = np.array(preds[n])
            rmse = float(np.sqrt(np.mean((P - actual) ** 2)))
            da = float("nan") if n == "RandomWalk" else _dir_acc(P - base_arr, actual_change)
            res[n] = {"rmse_bp": rmse, "dir_acc": da}
        out[col] = res
    return out
