"""채권 수익률 패널 로더.

전략(연구 결과 반영): 무료로 합법 활용 가능한 1차 시장 데이터는
  - pykrx  : KRX/Naver 스크래핑 (bond.get_otc_treasury_yields) — 비공식 API, 저작권 제공처 귀속
  - KOFIA FreeSIS / 한국은행 ECOS : 최종호가수익률·신용등급별 수익률 (별도 어댑터 TODO)
네트워크/라이선스 게이트 때문에, 실데이터 미가용 시 합성 패널로 폴백해
파이프라인·테스트가 오프라인에서도 end-to-end 로 동작하도록 한다.

반환 규약(공통 패널 스키마):
  pandas.DataFrame, index=DatetimeIndex(영업일), columns=만기/등급 라벨(str), 값=수익률(%, 연율).
  국고채 컬럼: "KTB_1Y", "KTB_3Y", ...   회사채 컬럼: "CORP_AA-_3Y" 형태.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KTB_COL = "KTB_{m:g}Y"
CORP_COL = "CORP_{grade}_{m:g}Y"


def _ktb_label(m: float) -> str:
    return KTB_COL.format(m=m)


def _corp_label(grade: str, m: float) -> str:
    return CORP_COL.format(grade=grade, m=m)


def synthetic_yield_panel(
    start: str = "2015-01-01",
    end: str = "2024-12-31",
    maturities: list[float] | None = None,
    grades: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Nelson-Siegel 잠재요인(level/slope/curvature)을 확률보행시켜 만든 합성 수익률 패널.

    실데이터와 동일 스키마를 따르므로 모델링·백테스트·테스트의 안정적 대체재로 쓴다.
    회사채는 국고채 + 등급별 신용스프레드(평균회귀 + 노이즈)로 생성.
    """
    # 주의: `or` 를 쓰면 빈 리스트([])가 기본값으로 치환되므로 None 검사로 분기
    maturities = maturities if maturities is not None else [1, 3, 5, 10, 20, 30]
    grades = grades if grades is not None else ["AA-", "BBB-"]
    rng = np.random.default_rng(seed)

    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    tau = np.asarray(maturities, dtype=float)

    # Nelson-Siegel decay (lambda) 고정 — loading 행렬 구성
    lam = 0.0609 * 12 / 12  # 월 기준 표준값 근사
    load_slope = (1 - np.exp(-lam * tau)) / (lam * tau)
    load_curve = load_slope - np.exp(-lam * tau)

    # 잠재요인 확률보행 (level 4%대, slope 음수=우상향, curvature 소폭)
    def rw(x0: float, vol: float) -> np.ndarray:
        steps = rng.normal(0, vol, size=n)
        return x0 + np.cumsum(steps)

    level = np.clip(rw(0.035, 0.0006), 0.005, 0.08)
    slope = rw(-0.010, 0.0005)
    curve = rw(0.005, 0.0008)

    ktb = (
        level[:, None]
        + slope[:, None] * load_slope[None, :]
        + curve[:, None] * load_curve[None, :]
    )
    ktb = np.clip(ktb, 0.001, None) * 100.0  # %로 변환

    cols: dict[str, np.ndarray] = {_ktb_label(m): ktb[:, i] for i, m in enumerate(maturities)}

    # 회사채: 등급별 신용스프레드(bp) 평균회귀
    grade_base_bp = {"AAA": 30, "AA-": 65, "A-": 130, "BBB-": 320, "BB+": 600}
    for grade in grades:
        base = grade_base_bp.get(grade, 150)
        spread = np.empty(n)
        spread[0] = base
        for t in range(1, n):
            spread[t] = spread[t - 1] + 0.02 * (base - spread[t - 1]) + rng.normal(0, base * 0.02)
        spread = np.clip(spread, 5, None)
        for i, m in enumerate(maturities):
            if m <= 10:  # 회사채는 통상 단·중기 위주
                cols[_corp_label(grade, m)] = ktb[:, i] + spread / 100.0

    return pd.DataFrame(cols, index=dates).round(4)


def fetch_otc_yield_panel(
    start: str,
    end: str,
    maturities: list[float] | None = None,
) -> pd.DataFrame:
    """pykrx 로 국고채 OTC 수익률 수집. pykrx 미설치/네트워크 실패 시 RuntimeError.

    호출 측에서 try/except 로 합성 폴백을 선택하도록 의도적으로 raise 한다.
    """
    try:
        from pykrx import bond  # type: ignore
    except ImportError as e:  # pragma: no cover - 환경 의존
        raise RuntimeError(
            "pykrx 미설치. `pip install pykrx` 후 사용하거나 use_synthetic=True 로 합성 패널 사용."
        ) from e

    maturities = maturities if maturities is not None else [1, 3, 5, 10, 20, 30]
    s = start.replace("-", "")
    e = end.replace("-", "")
    try:  # pragma: no cover - 네트워크/인증 의존
        raw = bond.get_otc_treasury_yields(s, e)
    except Exception as e2:  # KRX 로그인 실패·sqlite NotSupportedError 등 광범위 래핑
        raise RuntimeError(f"pykrx 수익률 조회 실패(네트워크/KRX 인증): {e2}") from e2
    # pykrx 컬럼명(예: '국고채 1년')을 표준 스키마로 매핑
    rename = {f"국고채 {int(m)}년": _ktb_label(m) for m in maturities}
    out = raw.rename(columns=rename)
    keep = [c for c in rename.values() if c in out.columns]
    return out[keep].astype(float)


def load_yield_panel(
    start: str = "2015-01-01",
    end: str = "2024-12-31",
    maturities: list[float] | None = None,
    grades: list[str] | None = None,
    use_synthetic: bool = True,
    cache_path: str | Path | None = None,
    seed: int = 42,
    ecos_config=None,
) -> pd.DataFrame:
    """패널 로딩 단일 진입점. 캐시 → 실데이터(ECOS→pykrx) → 합성 순으로 폴백.

    use_synthetic=False 면 실데이터를 시도한다. 우선순위는 한국은행 공식 ECOS(인증키 보유 시)
    → pykrx 스크래핑 → 합성. ecos_config 미지정 시 load_config().ecos 를 사용.
    """
    if cache_path and Path(cache_path).exists():
        return pd.read_parquet(cache_path)

    if not use_synthetic:
        if ecos_config is None:
            from bond_risk.config import load_config

            ecos_config = load_config().ecos

        # 1) ECOS (공식 한국 채권 데이터, 인증키 필요)
        if getattr(ecos_config, "has_key", False):
            try:
                from bond_risk.data.ecos import fetch_ecos_yield_panel

                panel = fetch_ecos_yield_panel(ecos_config, start, end, maturities, grades)
                if cache_path:
                    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                    panel.to_parquet(cache_path)
                return panel
            except Exception:  # noqa: BLE001 - 네트워크/한도/오류 시 다음 소스로 폴백
                pass

        # 2) pykrx (비공식 스크래핑)
        try:
            panel = fetch_otc_yield_panel(start, end, maturities)
            if cache_path:
                Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                panel.to_parquet(cache_path)
            return panel
        except RuntimeError:
            pass  # 합성으로 폴백

    return synthetic_yield_panel(start, end, maturities, grades, seed=seed)
