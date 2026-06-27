"""포트폴리오 가중 — 평균분산 / 리스크패리티 / CVaR 리스크패리티.

연구 근거(Pacific-Basin Finance J. 2025): 분산 대신 꼬리위험(CVaR) 을 균등배분하는
CVaR 리스크패리티 + ML 예측 결합이 Sharpe·Calmar 개선·MDD 감소를 달성.
여기서는 scipy 최적화로 ERC(equal risk contribution)·CVaR-RP 를 구현한다.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from bond_risk.risk.metrics import conditional_var


def _normalize(w: np.ndarray) -> np.ndarray:
    w = np.clip(w, 0, None)
    s = w.sum()
    return w / s if s > 0 else np.full_like(w, 1.0 / len(w))


def mean_variance_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float = 1.0,
    long_only: bool = True,
) -> np.ndarray:
    """평균분산 최적화: max  wᵀμ - (λ/2) wᵀΣw,  s.t. Σw=1 (long_only면 w≥0).

    DNS 가 산출한 기대수익률(mu)·공분산(cov) 과 직접 연결된다(국고채 포트폴리오 사례).
    """
    mu = np.asarray(mu, float)
    cov = np.asarray(cov, float)
    n = len(mu)

    def neg_util(w):
        return -(w @ mu - 0.5 * risk_aversion * w @ cov @ w)

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(0.0, 1.0)] * n if long_only else [(-1.0, 1.0)] * n
    res = minimize(
        neg_util, np.full(n, 1.0 / n), method="SLSQP", bounds=bounds, constraints=cons
    )
    return _normalize(res.x) if long_only else res.x


def risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    """ERC: 각 자산의 변동성 위험기여를 균등화 (long-only, Σw=1)."""
    cov = np.asarray(cov, float)
    n = cov.shape[0]

    def obj(w):
        port_var = w @ cov @ w
        if port_var <= 0:
            return 0.0
        rc = w * (cov @ w)                 # risk contribution
        rc_frac = rc / port_var            # 스케일 불변(분산 절대크기 무관) → SLSQP 수렴 안정
        return np.sum((rc_frac - 1.0 / n) ** 2)

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(1e-6, 1.0)] * n
    res = minimize(
        obj, np.full(n, 1.0 / n), method="SLSQP", bounds=bounds, constraints=cons,
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return _normalize(res.x)


def cvar_risk_parity_weights(returns: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """CVaR 리스크패리티: 각 자산의 CVaR(꼬리위험) 기여를 균등배분.

    returns: (T, n) 자산별 과거 수익률 행렬. 분산 대신 포트폴리오 CVaR 에 대한
    오일러 분해 기여(유한차분 근사) 를 균등화한다.
    """
    R = np.asarray(returns, float)
    n = R.shape[1]

    def port_cvar(w):
        return conditional_var(R @ w, alpha)

    def cvar_contributions(w, eps=1e-5):
        base = port_cvar(w)
        mrc = np.empty(n)
        for i in range(n):
            wp = w.copy()
            wp[i] += eps
            mrc[i] = (port_cvar(wp) - base) / eps
        return w * mrc  # 오일러 기여 ≈ w_i * ∂CVaR/∂w_i

    def obj(w):
        rc = cvar_contributions(w)
        total = rc.sum()
        if total == 0:
            return 0.0
        rc_frac = rc / total               # 스케일 불변 → 꼬리위험 기여 균등배분
        return np.sum((rc_frac - 1.0 / n) ** 2)

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(1e-6, 1.0)] * n
    res = minimize(
        obj, np.full(n, 1.0 / n), method="SLSQP", bounds=bounds,
        constraints=cons, options={"maxiter": 300, "ftol": 1e-12},
    )
    return _normalize(res.x)
