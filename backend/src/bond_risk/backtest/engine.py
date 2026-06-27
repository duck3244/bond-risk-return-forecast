"""백테스트 — 수익률 변화로부터 채권 총수익 근사 + 전략 위험조정 성과 평가."""
from __future__ import annotations

import numpy as np
import pandas as pd

from bond_risk.risk.metrics import (
    calmar_ratio,
    conditional_var,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    value_at_risk,
)


def bond_total_return(
    yields: pd.DataFrame, duration: float | dict[str, float] = 5.0, periods: int = 252
) -> pd.DataFrame:
    """수익률(%) 패널 → 듀레이션 근사 총수익률(기간단위) 패널.

    total_return ≈ carry(=y/periods) - duration * Δy   (1차 근사, %p→소수 변환)
    duration 은 스칼라(공통) 또는 컬럼별 dict.
    """
    y = yields / 100.0
    dy = y.diff()
    carry = y.shift(1) / periods
    if isinstance(duration, dict):
        dur = pd.Series({c: duration.get(c, 5.0) for c in yields.columns})
        price_ret = -dy * dur
    else:
        price_ret = -dy * duration
    total = (carry + price_ret).dropna(how="all")
    return total


def evaluate_strategy(
    returns: pd.Series | np.ndarray,
    rf: float = 0.025,
    periods: int = 252,
    alpha: float = 0.05,
    benchmark: pd.Series | np.ndarray | None = None,
) -> dict[str, float]:
    """단일 수익률 시리즈의 위험조정 성과 요약 dict."""
    out = {
        "ann_return": float((1 + np.nanmean(returns)) ** periods - 1),
        "ann_vol": float(np.nanstd(returns, ddof=1) * np.sqrt(periods)),
        "sharpe": sharpe_ratio(returns, rf, periods),
        "sortino": sortino_ratio(returns, rf, periods),
        "VaR_5pct": value_at_risk(returns, alpha),
        "CVaR_5pct": conditional_var(returns, alpha),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar_ratio(returns, periods),
    }
    if benchmark is not None:
        from bond_risk.risk.metrics import information_ratio

        out["information_ratio"] = information_ratio(returns, benchmark, periods)
    return out
