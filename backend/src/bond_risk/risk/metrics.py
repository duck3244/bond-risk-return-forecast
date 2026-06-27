"""위험조정수익 지표 + 채권 고유 위험지표.

성과지표 : Sharpe / Sortino / Information ratio / VaR / CVaR(ES) / MaxDD / Calmar
채권지표 : Macaulay·Modified duration / convexity

규약: returns 는 '기간(period) 단위 단순수익률' 시리즈. 연율화는 periods 인자로 제어.
VaR/CVaR 는 손실을 양수로 보고하는 관례(positive loss) 를 따른다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ArrayLike = np.ndarray | pd.Series | list


def _arr(x: ArrayLike) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    return a[~np.isnan(a)]


# --------------------------------------------------------------------------- #
# 포트폴리오 성과지표
# --------------------------------------------------------------------------- #
def sharpe_ratio(returns: ArrayLike, rf: float = 0.0, periods: int = 252) -> float:
    """연율화 Sharpe = (평균초과수익 / 표준편차) * sqrt(periods).

    rf 는 '연율' 무위험수익률 — 기간수익률로 변환해 차감.
    """
    r = _arr(returns)
    if r.size < 2:
        return float("nan")
    rf_period = rf / periods
    excess = r - rf_period
    sd = excess.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods))


def sortino_ratio(returns: ArrayLike, rf: float = 0.0, periods: int = 252) -> float:
    """하방위험만 벌점화하는 Sortino. 하방편차=음(-)초과수익의 RMS."""
    r = _arr(returns)
    if r.size < 2:
        return float("nan")
    rf_period = rf / periods
    excess = r - rf_period
    downside = excess[excess < 0]
    if downside.size == 0:
        return float("inf")
    dd = np.sqrt(np.mean(downside**2))
    if dd == 0:
        return float("nan")
    return float(excess.mean() / dd * np.sqrt(periods))


def information_ratio(returns: ArrayLike, benchmark: ArrayLike, periods: int = 252) -> float:
    """초과수익(active return) 의 Sharpe — 벤치마크 대비 일관 초과 능력."""
    r = _arr(returns)
    b = _arr(benchmark)
    n = min(r.size, b.size)
    if n < 2:
        return float("nan")
    active = r[-n:] - b[-n:]
    te = active.std(ddof=1)  # tracking error
    if te == 0:
        return float("nan")
    return float(active.mean() / te * np.sqrt(periods))


def value_at_risk(returns: ArrayLike, alpha: float = 0.05) -> float:
    """역사적 VaR — alpha 분위 손실(양수 보고). 5% VaR = 하위 5% 손실 임계."""
    r = _arr(returns)
    if r.size == 0:
        return float("nan")
    q = np.quantile(r, alpha)
    return float(-q)


def conditional_var(returns: ArrayLike, alpha: float = 0.05) -> float:
    """CVaR / Expected Shortfall — VaR 초과 손실의 평균(양수 보고).

    꼬리위험 균등배분(CVaR 리스크패리티)의 기반 지표. 항상 VaR 이상.
    """
    r = _arr(returns)
    if r.size == 0:
        return float("nan")
    q = np.quantile(r, alpha)
    tail = r[r <= q]
    if tail.size == 0:
        return float(-q)
    return float(-tail.mean())


def max_drawdown(returns: ArrayLike) -> float:
    """누적수익 경로의 최대낙폭(양수 보고, 예: 0.2 = -20%)."""
    r = _arr(returns)
    if r.size == 0:
        return float("nan")
    curve = np.cumprod(1 + r)
    peak = np.maximum.accumulate(curve)
    dd = (curve - peak) / peak
    return float(-dd.min())


def calmar_ratio(returns: ArrayLike, periods: int = 252) -> float:
    """연율화 수익 / 최대낙폭."""
    r = _arr(returns)
    if r.size < 2:
        return float("nan")
    ann_return = (1 + r.mean()) ** periods - 1
    mdd = max_drawdown(r)
    if mdd == 0:
        return float("nan")
    return float(ann_return / mdd)


# --------------------------------------------------------------------------- #
# 채권 고유 위험지표 (duration / convexity)
# --------------------------------------------------------------------------- #
def _cashflow_schedule(
    face: float, coupon_rate: float, maturity: float, freq: int
) -> tuple[np.ndarray, np.ndarray]:
    """(시점[년], 현금흐름) 생성. coupon_rate 연율, freq=연 지급횟수."""
    n = int(round(maturity * freq))
    times = np.arange(1, n + 1) / freq
    cpn = face * coupon_rate / freq
    cfs = np.full(n, cpn)
    cfs[-1] += face
    return times, cfs


def macaulay_duration(
    ytm: float, coupon_rate: float, maturity: float, freq: int = 2, face: float = 100.0
) -> float:
    """Macaulay duration(년). 무이표채면 만기와 동일."""
    times, cfs = _cashflow_schedule(face, coupon_rate, maturity, freq)
    disc = (1 + ytm / freq) ** (-times * freq)
    pv = cfs * disc
    price = pv.sum()
    if price == 0:
        return float("nan")
    return float((times * pv).sum() / price)


def modified_duration(
    ytm: float, coupon_rate: float, maturity: float, freq: int = 2, face: float = 100.0
) -> float:
    """Modified duration = Macaulay / (1 + ytm/freq). 가격민감도(-dP/P per dy)."""
    mac = macaulay_duration(ytm, coupon_rate, maturity, freq, face)
    return float(mac / (1 + ytm / freq))


def convexity(
    ytm: float, coupon_rate: float, maturity: float, freq: int = 2, face: float = 100.0
) -> float:
    """Convexity — 듀레이션의 금리 볼록성 보정항(연 단위)."""
    times, cfs = _cashflow_schedule(face, coupon_rate, maturity, freq)
    disc = (1 + ytm / freq) ** (-times * freq)
    pv = cfs * disc
    price = pv.sum()
    if price == 0:
        return float("nan")
    t = times * freq  # 기간수
    conv_periods = (pv * t * (t + 1)).sum() / (price * (1 + ytm / freq) ** 2)
    return float(conv_periods / freq**2)
