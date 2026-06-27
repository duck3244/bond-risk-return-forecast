"""PD/LGD 신용위험 — 신용등급 proxy + 스프레드 역산(credit triangle).

배경(연구 결과): 한국 기업 부도 라벨 데이터는 무료 공개가 없고 KIS/NICE 유료 종속.
따라서 PD 를 두 경로의 'proxy' 로 추정한다.
  ① 등급 기반 실세계 PD: 공표 글로벌 회사채 평균 부도율 테이블(proxy, 한국 발행사별 PD는
     KIS/NICE 독점 → 근사). rating → 연 PD.
  ② 스프레드 역산 위험중립 PD(credit triangle): spread ≈ hazard × LGD →
     λ = spread/LGD, PD_RN = 1 - exp(-λ·T). 실 ECOS 스프레드로 시장내재 PD 산출.

스프레드 분해: market_spread = 기대손실(EL) 성분 + 위험프리미엄.
  EL_spread(연,bp) ≈ 실세계연PD × LGD × 10000,  위험프리미엄 = market_spread - EL_spread.
⚠️ ①은 글로벌 proxy(한국 보정 아님), ②는 위험중립(실세계 PD 과대) — 둘의 격차가 위험프리미엄.
"""
from __future__ import annotations

import math

# 등급별 1년 실세계 부도확률(proxy, 연, 소수) — 공표 글로벌 회사채 평균 기반 근사.
# 한국 발행사별 실측 PD 는 KIS/NICE 독점이므로 등급 proxy 로 대체(문서화된 가정).
RATING_PD_1Y: dict[str, float] = {
    "AAA": 0.0001, "AA+": 0.0002, "AA": 0.0003, "AA-": 0.0005,
    "A+": 0.0008, "A": 0.0012, "A-": 0.0020,
    "BBB+": 0.0030, "BBB": 0.0050, "BBB-": 0.0090,
    "BB+": 0.0150, "BB": 0.0250, "BB-": 0.0400,
    "B+": 0.0650, "B": 0.1000, "B-": 0.1400, "CCC": 0.2800,
}
DEFAULT_LGD = 0.60  # 선순위 무담보 표준(회수율 40%)


def lgd_from_recovery(recovery_rate: float) -> float:
    """LGD = 1 - 회수율."""
    if not 0.0 <= recovery_rate <= 1.0:
        raise ValueError("회수율은 [0,1] 범위여야 합니다.")
    return 1.0 - recovery_rate


def rating_pd(rating: str, horizon_years: float = 1.0) -> float:
    """등급 기반 누적 PD(proxy). 연 PD 를 호라이즌만큼 복리 누적: 1-(1-pd1)^T."""
    if rating not in RATING_PD_1Y:
        raise KeyError(f"미등록 등급: {rating}. 가용: {list(RATING_PD_1Y)}")
    pd1 = RATING_PD_1Y[rating]
    return 1.0 - (1.0 - pd1) ** horizon_years


def spread_implied_pd(spread_bp: float, lgd: float = DEFAULT_LGD,
                      horizon_years: float = 1.0) -> float:
    """credit triangle 위험중립 누적 PD: λ=spread/LGD, PD_RN=1-exp(-λ·T).

    spread_bp: 연율 스프레드(bp). lgd∈(0,1]. 결과는 [0,1] 위험중립 PD.
    """
    if not 0.0 < lgd <= 1.0:
        raise ValueError("LGD 는 (0,1] 범위여야 합니다.")
    hazard = (spread_bp / 10000.0) / lgd
    return 1.0 - math.exp(-hazard * horizon_years)


def expected_loss(pd: float, lgd: float = DEFAULT_LGD) -> float:
    """기대손실 EL = PD × LGD (소수)."""
    return pd * lgd


def unexpected_loss(pd: float, lgd: float = DEFAULT_LGD, exposure: float = 1.0) -> float:
    """단일 익스포저 비기대손실 UL = exposure × LGD × sqrt(PD(1-PD)) (부도 베르누이 변동성)."""
    pd = min(max(pd, 0.0), 1.0)
    return exposure * lgd * math.sqrt(pd * (1.0 - pd))


def decompose_spread(spread_bp: float, rating: str, lgd: float = DEFAULT_LGD) -> dict:
    """시장 스프레드(연,bp)를 기대손실(EL) 성분과 위험프리미엄으로 분해(1년 기준).

    EL_spread = 연실세계PD × LGD × 10000(bp). 위험프리미엄 = 시장스프레드 - EL_spread.
    """
    pd1 = RATING_PD_1Y.get(rating)
    if pd1 is None:
        raise KeyError(f"미등록 등급: {rating}")
    el_spread_bp = pd1 * lgd * 10000.0
    return {
        "spread_bp": float(spread_bp),
        "el_spread_bp": float(el_spread_bp),
        "risk_premium_bp": float(spread_bp - el_spread_bp),
        "el_share": float(el_spread_bp / spread_bp) if spread_bp else float("nan"),
    }


def credit_metrics(spread_bp: float, rating: str | None = None,
                   lgd: float = DEFAULT_LGD, horizon_years: float = 1.0) -> dict:
    """종합 신용지표 — 스프레드 역산 PD(위험중립) + (등급 주어지면) 등급 PD·EL·분해."""
    out = {
        "spread_bp": float(spread_bp),
        "lgd": float(lgd),
        "horizon_years": float(horizon_years),
        "pd_market_rn": spread_implied_pd(spread_bp, lgd, horizon_years),
    }
    out["el_market_rn"] = expected_loss(out["pd_market_rn"], lgd)
    if rating is not None:
        pd_r = rating_pd(rating, horizon_years)
        out["rating"] = rating
        out["pd_rating"] = pd_r
        out["el_rating"] = expected_loss(pd_r, lgd)
        out["unexpected_loss_rating"] = unexpected_loss(pd_r, lgd)
        out["decomposition"] = decompose_spread(spread_bp, rating, lgd)
    return out
