"""단순 벤치마크 예측기 — 연구 교훈상 반드시 ML/DL 과 함께 비교해야 함.

47년 미국국채 비교연구에서 ARIMA·naive(random walk) 가 ML/DL 을 전반적으로 능가했다.
따라서 random walk·AR(1) 을 1급 시민(벤치마크)으로 둔다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class RandomWalkForecaster:
    """Naive: 마지막 관측값을 그대로 예측(martingale). 채권 수익률의 강력한 베이스라인."""

    def __init__(self) -> None:
        self._last: np.ndarray | None = None

    def fit(self, panel: pd.DataFrame) -> RandomWalkForecaster:
        self._last = panel.values[-1]
        return self

    def forecast(self, h: int = 1) -> np.ndarray:
        if self._last is None:
            raise RuntimeError("fit() 먼저 호출하세요.")
        return self._last.copy()


class AR1Forecaster:
    """컬럼별 독립 AR(1) 예측기."""

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None  # (n_cols, 2) [phi, c]
        self._last: np.ndarray | None = None

    def fit(self, panel: pd.DataFrame) -> AR1Forecaster:
        vals = panel.values
        coefs = []
        for j in range(vals.shape[1]):
            x = vals[:, j]
            x0, x1 = x[:-1], x[1:]
            X = np.column_stack([np.ones_like(x0), x0])
            sol, *_ = np.linalg.lstsq(X, x1, rcond=None)
            coefs.append(sol[::-1])
        self.coef_ = np.array(coefs)
        self._last = vals[-1]
        return self

    def forecast(self, h: int = 1) -> np.ndarray:
        if self.coef_ is None or self._last is None:
            raise RuntimeError("fit() 먼저 호출하세요.")
        x = self._last.copy()
        for _ in range(h):
            x = self.coef_[:, 1] + self.coef_[:, 0] * x
        return x
