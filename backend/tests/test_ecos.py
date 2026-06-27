"""ECOS 어댑터 테스트 — 가짜 session 주입(네트워크 없이 검증)."""
import pandas as pd
import pytest

from bond_risk.config import EcosConfig
from bond_risk.data.ecos import (
    KTB_ITEM_CODES,
    EcosClient,
    EcosError,
    _fmt_period,
    fetch_ecos_yield_panel,
)


def test_fmt_period_by_cycle():
    assert _fmt_period("2024-01-15", "D") == "20240115"
    assert _fmt_period("2024-01-15", "M") == "202401"   # 월별은 YYYYMM (ERROR-101 회피)
    assert _fmt_period("2024-05-15", "Q") == "2024Q2"
    assert _fmt_period("2024-05-15", "A") == "2024"


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def _search_payload(item_code, items):
    """items: list[(TIME, value)] → StatisticSearch 응답 모사."""
    rows = [
        {"STAT_CODE": "817Y002", "ITEM_CODE1": item_code, "ITEM_NAME1": "x",
         "UNIT_NAME": "연%", "TIME": t, "DATA_VALUE": v}
        for t, v in items
    ]
    return {"StatisticSearch": {"list_total_count": len(rows), "row": rows}}


class FakeSession:
    """URL 의 item_code(마지막 경로)로 분기해 캔드 응답 반환."""

    def __init__(self, table, error_code=None):
        self.table = table          # {item_code: [(TIME, value), ...]}
        self.error_code = error_code
        self.calls = []

    def get(self, url, timeout=None):
        self.calls.append(url)
        if self.error_code:
            return _Resp({"RESULT": {"CODE": self.error_code, "MESSAGE": "err"}})
        item = url.rstrip("/").split("/")[-1]
        data = self.table.get(item)
        if data is None:  # 데이터 없음 → INFO-200
            return _Resp({"RESULT": {"CODE": "INFO-200", "MESSAGE": "no data"}})
        return _Resp(_search_payload(item, data))


def test_fetch_series_parses_dates_and_values():
    code = KTB_ITEM_CODES[3]
    sess = FakeSession({code: [("20240102", "3.24"), ("20240103", "3.278")]})
    client = EcosClient(api_key="k", session=sess)
    ser = client.fetch_series(code, "2024-01-02", "2024-01-03")
    assert list(ser.values) == [3.24, 3.278]
    assert ser.index[0] == pd.Timestamp("2024-01-02")


def test_fetch_series_empty_on_info200():
    sess = FakeSession({})  # 어떤 코드도 데이터 없음
    client = EcosClient(api_key="k", session=sess)
    ser = client.fetch_series("999", "2024-01-01", "2024-01-31")
    assert ser.empty


def test_bad_key_raises():
    sess = FakeSession({}, error_code="INFO-100")
    client = EcosClient(api_key="bad", session=sess)
    with pytest.raises(EcosError):
        client.fetch_series(KTB_ITEM_CODES[3], "2024-01-01", "2024-01-31")


def test_fetch_ecos_yield_panel_schema():
    table = {
        KTB_ITEM_CODES[3]: [("20240102", "3.24"), ("20240103", "3.27")],
        KTB_ITEM_CODES[10]: [("20240102", "3.30"), ("20240103", "3.33")],
        "010300000": [("20240102", "3.90"), ("20240103", "3.93")],  # 회사채 AA- 3년
        "010320000": [("20240102", "9.50"), ("20240103", "9.55")],  # 회사채 BBB- 3년
        "010502000": [("20240102", "3.60"), ("20240103", "3.62")],  # CD
        "010101000": [("20240102", "3.50"), ("20240103", "3.51")],  # 콜
    }
    sess = FakeSession(table)
    cfg = EcosConfig(api_key="realkey")
    panel = fetch_ecos_yield_panel(
        cfg, "2024-01-02", "2024-01-03", maturities=[3, 10], grades=["AA-", "BBB-"],
        session=sess,
    )
    assert {"KTB_3Y", "KTB_10Y", "CORP_AA-_3Y", "CORP_BBB-_3Y", "CD_91D", "CALL_ON"}.issubset(
        panel.columns
    )
    assert len(panel) == 2
    assert panel.loc["2024-01-02", "KTB_3Y"] == 3.24


def test_fetch_panel_skips_unavailable_maturities():
    # ECOS 미제공 만기(7년)는 조용히 건너뛴다
    sess = FakeSession({KTB_ITEM_CODES[3]: [("20240102", "3.24")]})
    cfg = EcosConfig(api_key="realkey")
    panel = fetch_ecos_yield_panel(
        cfg, "2024-01-02", "2024-01-02", maturities=[3, 7], grades=[],
        include_cd_call=False, session=sess,
    )
    assert "KTB_3Y" in panel.columns and "KTB_7Y" not in panel.columns


def test_no_key_raises():
    cfg = EcosConfig(api_key="")
    with pytest.raises(EcosError):
        fetch_ecos_yield_panel(cfg, "2024-01-01", "2024-01-31")
