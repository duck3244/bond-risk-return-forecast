"""신용 타이밍 전략 백테스트 — M5-B 스프레드 방향예측을 매매 신호로 전환.

경제논리: 신용스프레드 '축소' 예측 → 회사채(신용)가 듀레이션매칭 국채 대비 초과수익 →
신용 보유(long credit). '확대' 예측 → 신용 회피(국채/현금) 또는 숏. 예측을 실제 위험조정
수익(Sharpe/Sortino/CVaR/MDD)으로 연결해 M5-B 성과의 실익을 검증한다.

신용 초과수익(1일, 듀레이션매칭 국채 대비):
  exc_t = spread_t/10000/252  -  mdur_t * (spread_{t+1}-spread_t)/10000
  (= 스프레드 캐리 - 듀레이션 × 스프레드 변화). spread 단위 bp.

전략수익_t = position_t * exc_t. position ∈ {0,1}(long/flat) 또는 {-1,0,1}(long/short).
신호는 모델의 h일 앞 스프레드 변화 예측 부호. 매일 리밸런싱(1일 보유 실현).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from bond_risk.backtest import evaluate_strategy
from bond_risk.experiments.spread_eval import build_spread_dataset
from bond_risk.models.spread import SpreadForecaster
from bond_risk.risk.metrics import modified_duration

_SPREAD_RE = re.compile(r"^SPREAD_(.+)_(\d+(?:\.\d+)?)Y_bp$")


def _corp_col(spread_col: str) -> tuple[str, float]:
    """'SPREAD_AA-_3Y_bp' → ('CORP_AA-_3Y', 3.0)."""
    m = _SPREAD_RE.match(spread_col)
    if not m:
        raise ValueError(f"스프레드 컬럼명 형식 오류: {spread_col}")
    grade, mat = m.group(1), float(m.group(2))
    return f"CORP_{grade}_{mat:g}Y", mat


def backtest_spread_timing(
    panel: pd.DataFrame,
    spread_col: str,
    exog: pd.DataFrame | None = None,
    horizon: int = 20,
    train_ratio: float = 0.7,
    model_kind: str = "gbr",
    allow_short: bool = False,
    cost_bp: float = 0.0,
    momentum: tuple[int, ...] = (5, 20),
    periods: int = 252,
    rf_annual: float = 0.025,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """단일 등급 신용 타이밍 백테스트. 전략 vs 매수보유(buy&hold) 위험조정 성과 반환.

    cost_bp: 포지션 변경 1회당 비용(bp). 왕복 비용 근사.
    """
    F, S = build_spread_dataset(panel, exog, momentum)
    if spread_col not in S.columns:
        raise ValueError(f"{spread_col} 없음. 가용: {list(S.columns)}")
    corp_col, mat = _corp_col(spread_col)
    yld = panel[corp_col].reindex(F.index).ffill().bfill().values  # 회사채 수익률(%)

    Fv = F.values.astype(float)
    s = S[spread_col].values.astype(float)
    T = len(F)
    h = horizon
    split = int(T * train_ratio)
    test_start = max(split, max(momentum) + h)
    if test_start >= T - 1:
        raise ValueError("test 구간이 비었습니다.")

    # 학습: Δ스프레드(h스텝) 예측 (누수 방지: 타깃 i+h < split)
    tr_i = np.arange(0, split - h)
    model = SpreadForecaster(kind=model_kind, seed=seed).fit(Fv[tr_i], s[tr_i + h] - s[tr_i])

    strat, bh, positions = [], [], []
    prev_pos = 0.0
    for t in range(test_start, T - 1):  # t+1 실현수익 필요
        pred_change = float(model.predict(Fv[t][None])[0])
        if pred_change < 0:            # 축소 예측 → 신용 보유
            pos = 1.0
        else:                          # 확대 예측 → 회피(또는 숏)
            pos = -1.0 if allow_short else 0.0

        mdur = modified_duration(yld[t] / 100.0, yld[t] / 100.0, mat, freq=2)
        exc = s[t] / 10000.0 / periods - mdur * (s[t + 1] - s[t]) / 10000.0
        cost = abs(pos - prev_pos) * cost_bp / 10000.0  # 포지션 변경 비용
        strat.append(pos * exc - cost)
        bh.append(exc)                 # 매수보유: 항상 신용 보유
        positions.append(pos)
        prev_pos = pos

    strat = np.array(strat)
    bh = np.array(bh)
    return {
        "spread_col": spread_col,
        "n_test": int(len(strat)),
        "pct_long": float(np.mean(np.array(positions) > 0)),
        "strategy": evaluate_strategy(strat, rf=rf_annual, periods=periods, alpha=alpha,
                                      benchmark=bh),
        "buy_hold": evaluate_strategy(bh, rf=rf_annual, periods=periods, alpha=alpha),
    }
