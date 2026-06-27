"""한국은행 ECOS Open API 어댑터 — 한국 채권/금리 직접 데이터.

검증된 통계표: 817Y002 '시장금리(일별)'(cycle=D, 단위 연%). 국고채 만기별·회사채 3년
등급별·CD·콜금리를 제공한다. 본 모듈은 ECOS 응답을 프로젝트 표준 패널 스키마
(KTB_{m}Y / CORP_{grade}_3Y / CD_91D / CALL_ON, 값=수익률 %) 로 변환한다.

엔드포인트:
  StatisticSearch/{KEY}/{json}/{kr}/{start}/{end}/{stat}/{cycle}/{from}/{to}/{item}
  StatisticItemList/{KEY}/{json}/{kr}/{start}/{end}/{stat}        # 항목코드 탐색

키 발급: https://ecos.bok.or.kr/api (회원가입 시 자동). 일일 호출 한도 존재.
키는 EcosConfig(환경변수 ECOS_API_KEY 우선) 로 주입한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

MARKET_RATE_STAT = "817Y002"  # 시장금리(일별)

# 검증된 ITEM_CODE (2026-06 ECOS StatisticItemList 조회 결과). 표준라벨 -> ITEM_CODE
KTB_ITEM_CODES: dict[float, str] = {
    1: "010190000",
    2: "010195000",
    3: "010200000",
    5: "010200001",
    10: "010210000",
    20: "010220000",
    30: "010230000",
    50: "010240000",
}
CORP_ITEM_CODES: dict[str, str] = {
    "AA-": "010300000",   # 회사채(3년, AA-)
    "BBB-": "010320000",  # 회사채(3년, BBB-)
}
CD_ITEM_CODE = "010502000"   # CD(91일)
CALL_ITEM_CODE = "010101000"  # 콜금리(1일, 전체거래)

# 거시변수(DLNS-X용) — 2026-06 ECOS 조회로 검증한 (통계표, 항목, 주기, 단위)
MACRO_SERIES: dict[str, dict] = {
    "base_rate": {"stat": "722Y001", "item": "0101000", "cycle": "D"},   # 한국은행 기준금리
    "cpi": {"stat": "901Y009", "item": "0", "cycle": "M"},               # 소비자물가지수(2020=100)
    "m2": {"stat": "161Y005", "item": "BBHS00", "cycle": "M"},           # M2(평잔,계절조정,십억원)
}

_PAGE = 100000  # 단일 호출 최대 행수(일별 10년 ≈ 2.6k 이므로 사실상 1콜)


class EcosError(RuntimeError):
    """ECOS API 오류(인증 실패·한도초과·요청오류 등)."""


def _fmt_period(date_str: str, cycle: str) -> str:
    """주기에 맞는 ECOS 조회 날짜 포맷. D→YYYYMMDD, M→YYYYMM, Q→YYYYQn, A→YYYY."""
    ts = pd.Timestamp(date_str)
    if cycle == "D":
        return ts.strftime("%Y%m%d")
    if cycle == "M":
        return ts.strftime("%Y%m")
    if cycle == "Q":
        return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"
    return ts.strftime("%Y")  # A


def _parse_time(t: str) -> pd.Timestamp:
    """ECOS TIME 문자열(YYYYMMDD/YYYYMM/YYYY) → Timestamp."""
    if len(t) == 8:
        return pd.to_datetime(t, format="%Y%m%d")
    if len(t) == 6:
        return pd.to_datetime(t, format="%Y%m")
    return pd.to_datetime(t, format="%Y")


@dataclass
class EcosClient:
    """ECOS Open API 클라이언트. session 주입으로 테스트 시 네트워크 모킹 가능."""

    api_key: str
    base_url: str = "https://ecos.bok.or.kr/api"
    lang: str = "kr"
    timeout: int = 30
    session: object | None = None  # requests.Session 호환(.get(url, timeout=))

    def _session(self):
        if self.session is not None:
            return self.session
        import requests  # 지연 임포트(테스트 모킹 시 불필요)

        self.session = requests.Session()
        return self.session

    def _get(self, *parts: str) -> dict:
        url = "/".join([self.base_url, *[str(p) for p in parts]])
        resp = self._session().get(url, timeout=self.timeout)
        try:
            data = resp.json()
        except Exception as e:  # noqa: BLE001
            raise EcosError(f"ECOS 응답 JSON 파싱 실패: {url[:80]}...") from e
        if isinstance(data, dict) and "RESULT" in data:
            res = data["RESULT"]
            raise EcosError(f"ECOS 오류 [{res.get('CODE')}] {res.get('MESSAGE')}")
        return data

    # --------------------------------------------------------------------- #
    def list_items(self, stat_code: str = MARKET_RATE_STAT) -> pd.DataFrame:
        """통계표의 항목코드 목록(ITEM_CODE/ITEM_NAME/단위/기간) 조회 — 코드 탐색용."""
        data = self._get("StatisticItemList", self.api_key, "json", self.lang, 1, 1000, stat_code)
        rows = data.get("StatisticItemList", {}).get("row", [])
        return pd.DataFrame(rows)

    def fetch_series(
        self, item_code: str, start: str, end: str, stat_code: str = MARKET_RATE_STAT,
        cycle: str = "D",
    ) -> pd.Series:
        """단일 항목 시계열 → pd.Series(index=date, name=item_code, 값=float %).

        데이터 없음(INFO-200)은 빈 시리즈로 반환(치명적 오류 아님).
        """
        s, e = _fmt_period(start, cycle), _fmt_period(end, cycle)
        out: list[tuple[pd.Timestamp, float]] = []
        page_start = 1
        while True:
            page_end = page_start + _PAGE - 1
            try:
                data = self._get(
                    "StatisticSearch", self.api_key, "json", self.lang,
                    page_start, page_end, stat_code, cycle, s, e, item_code,
                )
            except EcosError as err:
                if "INFO-200" in str(err):  # 해당 데이터 없음
                    break
                raise
            block = data.get("StatisticSearch", {})
            rows = block.get("row", [])
            for r in rows:
                v = r.get("DATA_VALUE")
                if v not in (None, "", "-"):
                    out.append((_parse_time(r["TIME"]), float(v)))
            total = int(block.get("list_total_count", len(rows)))
            if page_start + len(rows) > total or not rows:
                break
            page_start += _PAGE
        if not out:
            return pd.Series(dtype=float, name=item_code)
        idx, vals = zip(*out, strict=True)
        return pd.Series(vals, index=pd.DatetimeIndex(idx), name=item_code).sort_index()

    def fetch_panel(self, label_to_item: dict[str, str], start: str, end: str,
                    stat_code: str = MARKET_RATE_STAT, cycle: str = "D") -> pd.DataFrame:
        """{표준라벨: ITEM_CODE} 매핑으로 다항목 패널(DataFrame) 조립."""
        cols = {}
        for label, item in label_to_item.items():
            ser = self.fetch_series(item, start, end, stat_code, cycle)
            if not ser.empty:
                cols[label] = ser
        if not cols:
            raise EcosError("ECOS 에서 요청한 항목의 데이터를 한 건도 받지 못했습니다.")
        return pd.DataFrame(cols).sort_index()


def fetch_ecos_yield_panel(
    ecos_config,
    start: str,
    end: str,
    maturities: list[float] | None = None,
    grades: list[str] | None = None,
    include_cd_call: bool = True,
    session: object | None = None,
) -> pd.DataFrame:
    """EcosConfig 로 표준 수익률 패널(KTB_{m}Y / CORP_{grade}_3Y / CD_91D / CALL_ON) 생성.

    주의: ECOS 회사채는 3년 등급물만 제공(만기별 회사채 곡선은 FreeSIS/pykrx 보완 필요).
    """
    if not getattr(ecos_config, "has_key", False):
        raise EcosError("ECOS 인증키가 없습니다(.env 의 ECOS_API_KEY 또는 config.yaml ecos.api_key).")

    maturities = maturities if maturities is not None else [1, 3, 5, 10, 20, 30]
    grades = grades if grades is not None else ["AA-", "BBB-"]

    label_to_item: dict[str, str] = {}
    for m in maturities:
        code = KTB_ITEM_CODES.get(m)
        if code:  # ECOS 미제공 만기는 건너뜀
            label_to_item[f"KTB_{m:g}Y"] = code
    for g in grades:
        code = CORP_ITEM_CODES.get(g)
        if code:
            label_to_item[f"CORP_{g}_3Y"] = code
    if include_cd_call:
        label_to_item["CD_91D"] = CD_ITEM_CODE
        label_to_item["CALL_ON"] = CALL_ITEM_CODE

    client = EcosClient(api_key=ecos_config.api_key,
                        base_url=getattr(ecos_config, "base_url", "https://ecos.bok.or.kr/api"),
                        session=session)
    return client.fetch_panel(label_to_item, start, end)


def fetch_macro_features(
    ecos_config,
    start: str,
    end: str,
    bdays_index: pd.DatetimeIndex | None = None,
    lag_months: int = 1,
    session: object | None = None,
) -> pd.DataFrame:
    """DLNS-X 거시 피처(일별, 정상화 친화): base_rate(수준), cpi_yoy(%), m2_yoy(%).

    월별 CPI/M2 는 YoY 증가율(%)로 변환(정상성↑·경제적 의미), 발표지연 회피 위해 lag_months
    만큼 시프트 후 일별로 forward-fill. 기준금리는 일별 그대로. 모두 [start,end] 영업일에 정렬.

    Parameters
    ----------
    bdays_index : 정렬 대상 일별 인덱스(수익률 패널 index). None이면 bdate_range(start,end).
    lag_months  : 월별 지표 발표지연 보정(룩어헤드 방지). CPI/M2 는 통상 익월 발표.
    """
    if not getattr(ecos_config, "has_key", False):
        raise EcosError("ECOS 인증키가 없습니다(.env 의 ECOS_API_KEY).")

    client = EcosClient(api_key=ecos_config.api_key,
                        base_url=getattr(ecos_config, "base_url", "https://ecos.bok.or.kr/api"),
                        session=session)
    idx = bdays_index if bdays_index is not None else pd.bdate_range(start, end)

    # 월별은 YoY 계산 위해 충분히 이른 시점부터 fetch
    m_start = (pd.Timestamp(start) - pd.DateOffset(months=14)).strftime("%Y-%m-%d")

    base = client.fetch_series(MACRO_SERIES["base_rate"]["item"], start, end,
                               MACRO_SERIES["base_rate"]["stat"], "D")
    cpi = client.fetch_series(MACRO_SERIES["cpi"]["item"], m_start, end,
                              MACRO_SERIES["cpi"]["stat"], "M")
    m2 = client.fetch_series(MACRO_SERIES["m2"]["item"], m_start, end,
                             MACRO_SERIES["m2"]["stat"], "M")

    cpi_yoy = cpi.pct_change(12).mul(100).rename("cpi_yoy")
    m2_yoy = m2.pct_change(12).mul(100).rename("m2_yoy")
    # 발표지연 보정: 월 지표를 lag_months 만큼 미래로 시프트
    if lag_months:
        cpi_yoy.index = cpi_yoy.index + pd.DateOffset(months=lag_months)
        m2_yoy.index = m2_yoy.index + pd.DateOffset(months=lag_months)

    out = pd.DataFrame(index=idx)
    out["base_rate"] = base.reindex(idx, method="ffill")
    out["cpi_yoy"] = cpi_yoy.reindex(idx, method="ffill")
    out["m2_yoy"] = m2_yoy.reindex(idx, method="ffill")
    return out.dropna()
