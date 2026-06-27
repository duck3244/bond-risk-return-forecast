"""신용스프레드 예측기 — 피처 기반 ML(Ridge/GBR)로 스프레드 '변화'를 예측.

연구 근거(An & Lim 2023): 한국 회사채 스프레드는 신용등급·기간구조(장단기금리차)·기준금리·
거시(GDP/CPI) 등 다요인에 구동되며 비선형. 수익률곡선 수준 예측과 달리 스프레드는
평균회귀·예측가능성이 커 ML이 RW를 이길 여지가 상대적으로 크다(M5-B 가설).

설계: 비정상성 회피 위해 'h스텝 스프레드 변화(Δ)'를 타깃으로 학습 → base + Δ̂ 로 복원.
(RW = Δ̂=0 에 해당). Ridge 는 표준화 파이프라인, GBR 은 비선형.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class SpreadForecaster:
    """피처 X → h스텝 스프레드 변화 Δ 예측기. kind: {"ridge","gbr"}."""

    def __init__(self, kind: str = "gbr", seed: int = 42, **kw):
        self.kind = kind
        if kind == "ridge":
            self.model = Pipeline(
                [("sc", StandardScaler()), ("rg", Ridge(alpha=kw.get("alpha", 1.0)))]
            )
        elif kind == "gbr":
            self.model = HistGradientBoostingRegressor(
                max_depth=kw.get("max_depth", 3),
                learning_rate=kw.get("learning_rate", 0.05),
                max_iter=kw.get("max_iter", 300),
                l2_regularization=kw.get("l2_regularization", 1.0),
                random_state=seed,
            )
        else:
            raise ValueError(f"지원하지 않는 kind: {kind}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> SpreadForecaster:
        self.model.fit(np.asarray(X, float), np.asarray(y, float))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(np.asarray(X, float))
