"""패널 파생 피처 — 신용스프레드, 기간구조(term-structure) 피처.

연구 근거: 한국 회사채 발행금리/스프레드 예측의 핵심 변수로
신용등급·신용스프레드·장단기금리차(term spread)·기준금리·GDP 가 보고됨
(An & Lim 2023, 재무관리연구). 여기서는 가격 패널만으로 산출 가능한
신용스프레드·term spread·curvature 를 구성한다(거시변수는 외부 결합 TODO).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_KTB_RE = re.compile(r"^KTB_(\d+(?:\.\d+)?)Y$")
_CORP_RE = re.compile(r"^CORP_(.+)_(\d+(?:\.\d+)?)Y$")


def _ktb_cols(panel: pd.DataFrame) -> dict[float, str]:
    out = {}
    for c in panel.columns:
        m = _KTB_RE.match(c)
        if m:
            out[float(m.group(1))] = c
    return out


def credit_spread(panel: pd.DataFrame) -> pd.DataFrame:
    """회사채 컬럼별 신용스프레드(bp) = 회사채수익률 - 동일만기 국고채수익률.

    동일 만기 국고채가 없으면 만기축 선형보간으로 매칭한다.
    """
    ktb = _ktb_cols(panel)
    if not ktb:
        raise ValueError("국고채(KTB_*) 컬럼이 없어 스프레드를 계산할 수 없습니다.")
    ktb_mats = np.array(sorted(ktb))
    out = {}
    for c in panel.columns:
        m = _CORP_RE.match(c)
        if not m:
            continue
        grade, mat = m.group(1), float(m.group(2))
        if mat in ktb:
            base = panel[ktb[mat]]
        else:  # 만기 보간
            lo = ktb_mats[ktb_mats <= mat].max(initial=ktb_mats.min())
            hi = ktb_mats[ktb_mats >= mat].min(initial=ktb_mats.max())
            if lo == hi:
                base = panel[ktb[lo]]
            else:
                w = (mat - lo) / (hi - lo)
                base = panel[ktb[lo]] * (1 - w) + panel[ktb[hi]] * w
        out[f"SPREAD_{grade}_{mat:g}Y_bp"] = (panel[c] - base) * 100.0
    return pd.DataFrame(out, index=panel.index)


def term_structure_features(panel: pd.DataFrame) -> pd.DataFrame:
    """국고채 수익률곡선에서 level/slope/curvature 대용(proxy) 피처 산출.

    level     = 장기물 수익률
    slope     = 장기 - 단기 (장단기금리차, term spread)
    curvature = 2*중기 - 단기 - 장기
    """
    ktb = _ktb_cols(panel)
    mats = sorted(ktb)
    if len(mats) < 3:
        raise ValueError("term-structure 피처에는 최소 3개 만기가 필요합니다.")
    short, long = mats[0], mats[-1]
    mid = mats[len(mats) // 2]
    s, m, lng = panel[ktb[short]], panel[ktb[mid]], panel[ktb[long]]
    return pd.DataFrame(
        {
            "level": lng,
            "slope": lng - s,        # term spread
            "curvature": 2 * m - s - lng,
            "short_rate": s,
        },
        index=panel.index,
    )
