"""회사채 등급×만기 수익률 surface 구성 — 실데이터 앵커 + 어댑터 인터페이스.

데이터 제약(2026-06 검증): 등급×만기 회사채 원자료의 무인증 접근 경로가 없다.
  - pykrx : KRX 로그인(KRX_ID/KRX_PW) 필수 → 미설정 시 NotSupportedError
  - FreeSIS: JS/세션 렌더링·로그인 게이트(공개 JSON 엔드포인트 없음)
  - ECOS  : 회사채는 3년 등급물(AA-/BBB-)만 제공
따라서 본 모듈은 (a) 실 ECOS 앵커(전체 KTB 곡선 + 실제 3년 스프레드)에 신용스프레드
'기간구조'를 모델링해 만기축을 확장하고, (b) 실데이터 소스를 끼울 수 있는 CorpCurveSource
어댑터 프로토콜과 FreeSIS/pykrx 스텁을 제공한다. ⚠️ 만기 3년은 실측, 그 외 만기의 '스프레드
형상(shape)'은 모델 가정이다(앵커는 실측). 독립적 만기별 스프레드 '예측'에는 실 다만기 데이터 필요.
"""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np
import pandas as pd

_KTB_RE = re.compile(r"^KTB_(\d+(?:\.\d+)?)Y$")
ANCHOR_MATURITY = 3.0


def _ktb_cols(panel: pd.DataFrame) -> dict[float, str]:
    out = {}
    for c in panel.columns:
        m = _KTB_RE.match(c)
        if m:
            out[float(m.group(1))] = c
    return out


def _ktb_at(panel: pd.DataFrame, m: float, ktb: dict[float, str]) -> pd.Series:
    """만기 m 국고채 수익률(없으면 만기축 선형보간)."""
    if m in ktb:
        return panel[ktb[m]]
    mats = np.array(sorted(ktb))
    lo = mats[mats <= m].max(initial=mats.min())
    hi = mats[mats >= m].min(initial=mats.max())
    if lo == hi:
        return panel[ktb[lo]]
    w = (m - lo) / (hi - lo)
    return panel[ktb[lo]] * (1 - w) + panel[ktb[hi]] * w


def spread_shape(maturities, slope_k: float = 0.5, anchor: float = ANCHOR_MATURITY) -> np.ndarray:
    """신용스프레드 기간구조 형상 f(m) = (m/anchor)^slope_k. f(anchor)=1(실측 보존).

    slope_k>0 → 만기 길수록 스프레드 확대(투자등급 기본형). 0이면 평탄(만기 무관).
    """
    m = np.asarray(maturities, float)
    return (m / anchor) ** slope_k


def build_corp_surface(
    panel: pd.DataFrame,
    grades: list[str] | None = None,
    maturities: list[float] | None = None,
    slope_k: float = 0.5,
) -> pd.DataFrame:
    """실 ECOS 앵커 패널 → 등급×만기 회사채 수익률 surface.

    CORP_{grade}_{m}Y = KTB_{m}Y + spread_3Y(grade) * shape(m).
    입력 panel 에 CORP_{grade}_3Y, KTB_3Y, 대상 만기 KTB 컬럼이 있어야 한다.
    만기 3년은 입력 회사채를 정확히 복원, 그 외는 모델 형상으로 확장한다.
    """
    grades = grades if grades is not None else ["AA-", "BBB-"]
    maturities = maturities if maturities is not None else [1, 2, 3, 5, 10]
    ktb = _ktb_cols(panel)
    if not ktb:
        raise ValueError("국고채(KTB_*) 컬럼이 필요합니다.")
    ktb3 = _ktb_at(panel, ANCHOR_MATURITY, ktb)

    shape = spread_shape(maturities, slope_k)
    out = {}
    for g in grades:
        anchor_col = f"CORP_{g}_3Y"
        if anchor_col not in panel.columns:
            continue  # 앵커 없는 등급은 건너뜀
        spread3 = panel[anchor_col] - ktb3            # 실측 3년 스프레드(%)
        for m, sh in zip(maturities, shape, strict=True):
            out[f"CORP_{g}_{m:g}Y"] = _ktb_at(panel, m, ktb) + spread3 * sh
    if not out:
        raise ValueError("회사채 앵커(CORP_*_3Y)가 없어 surface 를 만들 수 없습니다.")
    surface = pd.DataFrame(out, index=panel.index)
    # 국고채 컬럼은 그대로 보존(스프레드 계산·총수익에 필요)
    return pd.concat([panel[[ktb[m] for m in sorted(ktb)]], surface], axis=1)


# --------------------------------------------------------------------------- #
# 실데이터 소스 어댑터 (자격 확보 시 교체)
# --------------------------------------------------------------------------- #
class CorpCurveSource(Protocol):
    """등급×만기 회사채 수익률 surface 제공자 인터페이스."""

    def fetch(self, start: str, end: str, grades: list[str],
              maturities: list[float]) -> pd.DataFrame: ...


class FreeSISCorpCurve:
    """KOFIA FreeSIS 등급별·만기별 회사채 수익률 어댑터(스텁).

    FreeSIS 는 JS/세션 렌더링이라 단순 GET 불가 — 세션 로그인 + POST 통계조회가 필요하다.
    구현 시 freesis.kofia.or.kr 채권 '최종호가수익률(등급별)' 통계표를 사용.
    """

    def fetch(self, start, end, grades, maturities):  # pragma: no cover - 미구현
        raise NotImplementedError(
            "FreeSIS 어댑터 미구현: 세션 로그인·통계조회 POST 필요(라이선스 약관 확인). "
            "현재는 build_corp_surface(모델 형상)로 대체하세요."
        )


class PykrxCorpCurve:
    """pykrx 회사채 수익률 어댑터(스텁). KRX 로그인(KRX_ID/KRX_PW) 필요."""

    def fetch(self, start, end, grades, maturities):  # pragma: no cover - 미구현
        raise NotImplementedError(
            "pykrx 어댑터 미구현: KRX 로그인 자격(KRX_ID/KRX_PW) 필요, 또한 만기축 제한적. "
            "현재는 build_corp_surface(모델 형상)로 대체하세요."
        )
