"""Nelson-Siegel / Dynamic Nelson-Siegel(DNS) 수익률곡선 모델.

연구 근거: DNS 는 한국 국고채 포트폴리오 최적화(KCI ART002525312)의 기대수익률·
공분산 산출에 쓰였고, 딥러닝 확장(DLNS)의 베이스라인이다. 신규 프로젝트에서는
DNS 를 '반드시 같이 돌려야 하는 단순 벤치마크'로 둔다(ML 우위 검증의 기준선).

수식 (Diebold-Li 2006 형태):
  y(tau) = beta0 + beta1 * (1-exp(-l*tau))/(l*tau)
                 + beta2 * [ (1-exp(-l*tau))/(l*tau) - exp(-l*tau) ]
  beta0=level, beta1=slope(부호 반전된 short-term), beta2=curvature, l=lambda(decay).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_LAMBDA = 0.0609 * 12  # Diebold-Li 월별 0.0609 → 연 단위 근사


def ns_loadings(maturities: np.ndarray, lam: float) -> np.ndarray:
    """NS 3-요인 로딩 행렬 (len(tau), 3) = [1, slope_load, curve_load]."""
    tau = np.asarray(maturities, dtype=float)
    z = lam * tau
    slope = np.where(z == 0, 1.0, (1 - np.exp(-z)) / z)
    curve = slope - np.exp(-z)
    return np.column_stack([np.ones_like(tau), slope, curve])


def ns_yield(maturities, beta0: float, beta1: float, beta2: float, lam: float = DEFAULT_LAMBDA):
    """주어진 요인으로 만기별 수익률 산출."""
    loads = ns_loadings(np.atleast_1d(maturities), lam)
    betas = np.array([beta0, beta1, beta2])
    return loads @ betas


def fit_nelson_siegel(
    maturities: np.ndarray, yields: np.ndarray, lam: float = DEFAULT_LAMBDA
) -> np.ndarray:
    """lambda 고정 시 NS 적합은 선형회귀(OLS). beta=[level,slope,curvature] 반환."""
    loads = ns_loadings(np.asarray(maturities, float), lam)
    y = np.asarray(yields, float)
    betas, *_ = np.linalg.lstsq(loads, y, rcond=None)
    return betas


@dataclass
class DynamicNelsonSiegel:
    """DNS: 날짜별 NS 요인을 적합 → 각 요인을 AR(1) 로 예측 → 미래 곡선 복원.

    lam 고정(2단계 DNS). fit(panel) 후 forecast(h) 로 h스텝 앞 만기별 수익률 예측.
    """

    lam: float = DEFAULT_LAMBDA
    maturities: np.ndarray | None = None
    betas_: pd.DataFrame | None = None          # index=date, cols=[level,slope,curvature]
    ar_coef_: np.ndarray | None = None          # 각 요인 AR(1) (phi, c)
    _last_beta: np.ndarray | None = None

    def fit(self, panel: pd.DataFrame, maturities: np.ndarray) -> DynamicNelsonSiegel:
        self.maturities = np.asarray(maturities, float)
        loads = ns_loadings(self.maturities, self.lam)
        pinv = np.linalg.pinv(loads)
        betas = (pinv @ panel.values.T).T  # (n_dates, 3)
        self.betas_ = pd.DataFrame(
            betas, index=panel.index, columns=["level", "slope", "curvature"]
        )
        # 요인별 AR(1): x_t = c + phi*x_{t-1}
        coefs = []
        for j in range(3):
            x = betas[:, j]
            x0, x1 = x[:-1], x[1:]
            X = np.column_stack([np.ones_like(x0), x0])
            sol, *_ = np.linalg.lstsq(X, x1, rcond=None)
            coefs.append(sol[::-1])  # (phi, c)
        self.ar_coef_ = np.array(coefs)  # (3, 2) -> [phi, c]
        self._last_beta = betas[-1]
        return self

    def forecast_betas(self, h: int = 1) -> np.ndarray:
        if self.ar_coef_ is None or self._last_beta is None:
            raise RuntimeError("fit() 먼저 호출하세요.")
        beta = self._last_beta.copy()
        for _ in range(h):
            phi, c = self.ar_coef_[:, 0], self.ar_coef_[:, 1]
            beta = c + phi * beta
        return beta

    def forecast(self, h: int = 1, maturities: np.ndarray | None = None) -> np.ndarray:
        mats = self.maturities if maturities is None else np.asarray(maturities, float)
        beta = self.forecast_betas(h)
        return ns_loadings(mats, self.lam) @ beta

    def fitted_curve(self, date_idx: int = -1) -> np.ndarray:
        """적합된 요인으로 복원한 (in-sample) 곡선 — 적합도 점검용."""
        if self.betas_ is None:
            raise RuntimeError("fit() 먼저 호출하세요.")
        beta = self.betas_.iloc[date_idx].values
        return ns_loadings(self.maturities, self.lam) @ beta
