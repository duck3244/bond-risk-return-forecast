"""Streamlit 대시보드 — 수익률곡선·신용 surface·스프레드 예측·위험배분 시각화.

run: streamlit run app/dashboard.py   (PYTHONPATH=src 또는 editable 설치)
app.service 를 in-process 로 호출(별도 API 서버 불필요). 동일 분석은 FastAPI(app.api)로도 제공.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app import service

st.set_page_config(page_title="채권 위험조정수익 대시보드", layout="wide")


@st.cache_data(show_spinner=False)
def _yield_curve(start, end, source):
    return service.yield_curve(start, end, source)


@st.cache_data(show_spinner=False)
def _series(label, start, end, source):
    return service.series_history(label, start, end, source)


@st.cache_data(show_spinner=False)
def _surface(slope_k, start, end, source):
    return service.credit_surface(slope_k, start, end, source)


@st.cache_data(show_spinner=True)
def _forecast(horizon, kind, start, end, source):
    return service.spread_forecast(horizon, kind, start, end, source)


@st.cache_data(show_spinner=True)
def _portfolio(universe, alpha, start, end, source, slope_k):
    return service.portfolio(universe, alpha, start, end, source, slope_k)


@st.cache_data(show_spinner=True)
def _credit_risk(lgd, start, end, source, slope_k):
    return service.credit_risk(lgd=lgd, start=start, end=end, source=source, slope_k=slope_k)


# ----------------------------- 사이드바 ----------------------------- #
st.title("🇰🇷 한국 채권 위험조정수익 대시보드")
status = service.data_status()

with st.sidebar:
    st.header("설정")
    src_label = st.radio(
        "데이터 소스", ["합성(오프라인)", "ECOS 실데이터"],
        index=0, help="ECOS 실데이터는 .env 의 ECOS_API_KEY 필요",
    )
    source = "ecos" if src_label.startswith("ECOS") else "synthetic"
    if source == "ecos" and not status["ecos_has_key"]:
        st.warning("ECOS 키 없음 → 합성으로 폴백됩니다(.env 의 ECOS_API_KEY 설정).")
    start = st.text_input("시작일", status["default_start"])
    end = st.text_input("종료일", status["default_end"])
    slope_k = st.slider("신용곡선 기울기(slope_k)", 0.0, 1.5, 0.5, 0.1)
    horizon = st.select_slider("예측 horizon(일)", [5, 10, 20, 60], value=20)
    kind = st.selectbox("스프레드 ML 모델", ["ridge", "gbr"])
    st.caption("⚠️ 회사채 3년=실측, 그 외 만기 형상=모델(앵커 실측).")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📈 수익률곡선", "🏦 신용 surface", "🔮 스프레드 예측", "⚖️ 위험배분", "🛡️ 신용위험(PD/LGD)"]
)

# ----------------------------- 수익률곡선 ----------------------------- #
with tab1:
    yc = _yield_curve(start, end, source)
    st.subheader(f"국고채 수익률곡선 — {yc['date']}")
    fig = go.Figure()
    fig.add_scatter(x=yc["maturities"], y=yc["observed"], mode="markers+lines",
                    name="관측", marker={"size": 9})
    fig.add_scatter(x=yc["fitted_maturities"], y=yc["fitted"], mode="lines",
                    name="Nelson-Siegel 적합", line={"dash": "dash"})
    fig.update_layout(xaxis_title="만기(년)", yaxis_title="수익률(%)", height=420)
    st.plotly_chart(fig, use_container_width=True)
    b = yc["ns_betas"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Level(장기)", f"{b['level']:.3f}")
    c2.metric("Slope(기울기)", f"{b['slope']:.3f}")
    c3.metric("Curvature(곡률)", f"{b['curvature']:.3f}")

    st.markdown("##### 만기별 수익률 추이")
    pick = st.multiselect("만기 선택", [f"KTB_{int(m)}Y" for m in yc["maturities"]],
                          default=["KTB_3Y", "KTB_10Y"])
    if pick:
        fig2 = go.Figure()
        for lab in pick:
            h = _series(lab, start, end, source)
            fig2.add_scatter(x=pd.to_datetime(h["dates"]), y=h["values"], name=lab)
        fig2.update_layout(yaxis_title="수익률(%)", height=360)
        st.plotly_chart(fig2, use_container_width=True)

# ----------------------------- 신용 surface ----------------------------- #
with tab2:
    surf = _surface(slope_k, start, end, source)
    st.subheader(f"등급×만기 신용스프레드(bp) — {surf['date']}")
    mats = [f"{int(m)}Y" for m in surf["maturities"]]
    zmat = [surf["spreads_bp"][g]["latest"] for g in surf["grades"]]
    heat = go.Figure(go.Heatmap(z=zmat, x=mats, y=surf["grades"],
                                colorscale="YlOrRd", text=zmat,
                                texttemplate="%{text:.0f}"))
    heat.update_layout(xaxis_title="만기", yaxis_title="등급", height=300)
    st.plotly_chart(heat, use_container_width=True)
    st.markdown("##### 신용스프레드 기간구조(최신)")
    fig3 = go.Figure()
    for g in surf["grades"]:
        fig3.add_scatter(x=surf["maturities"], y=surf["spreads_bp"][g]["latest"],
                         mode="markers+lines", name=g)
    fig3.update_layout(xaxis_title="만기(년)", yaxis_title="스프레드(bp)", height=360)
    st.plotly_chart(fig3, use_container_width=True)

# ----------------------------- 스프레드 예측 ----------------------------- #
with tab3:
    st.subheader(f"신용스프레드 {horizon}일 예측 성과 — RW/AR(1) vs {kind.upper()}")
    fc = _forecast(horizon, kind, start, end, source)
    for grade, r in fc["grades"].items():
        st.markdown(f"**{grade}**  (test n={r['n_test']})")
        rows = []
        for name, m in r["models"].items():
            rows.append({"모델": name, "RMSE(bp)": round(m["rmse_bp"], 2),
                         "방향정확도": "-" if m["dir_acc"] is None else round(m["dir_acc"], 3)})
        df = pd.DataFrame(rows).sort_values("RMSE(bp)")
        st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption("방향정확도>0.5 또는 ML RMSE<RW 면 예측 실익. RW는 Δ=0이라 방향신호 없음.")

# ----------------------------- 위험배분 ----------------------------- #
with tab4:
    st.subheader("위험조정 포트폴리오 배분")
    universe = st.radio("유니버스", ["ktb", "corp"], horizontal=True,
                        format_func=lambda x: "국고채 만기축" if x == "ktb" else "회사채 등급×만기 래더")
    pf = _portfolio(universe, 0.05, start, end, source, slope_k)
    metric_rows = []
    for name, a in pf["allocations"].items():
        m = a["metrics"]
        metric_rows.append({
            "배분": name, "Sharpe": round(m["sharpe"], 3) if m["sharpe"] else None,
            "Sortino": round(m["sortino"], 3) if m["sortino"] else None,
            "CVaR5%": round(m["CVaR_5pct"], 5), "MaxDD": round(m["max_drawdown"], 4),
            "연수익": round(m["ann_return"], 4),
        })
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    st.markdown("##### 배분별 자산 비중")
    wdf = pd.DataFrame({name: a["weights"] for name, a in pf["allocations"].items()},
                       index=[c.replace("KTB_", "").replace("CORP_", "") for c in pf["assets"]])
    fig4 = px.bar(wdf, barmode="group", height=400,
                  labels={"value": "비중", "index": "자산", "variable": "배분"})
    st.plotly_chart(fig4, use_container_width=True)
    st.caption("CVaR-RiskParity = 꼬리위험(CVaR) 균등배분. 신용 래더에서 최고 Sharpe+최저 꼬리위험.")

# ----------------------------- 신용위험(PD/LGD) ----------------------------- #
with tab5:
    st.subheader("신용위험 — PD/LGD & 스프레드 분해")
    lgd = st.slider("LGD (1-회수율)", 0.1, 1.0, 0.6, 0.05,
                    help="선순위 무담보 표준 0.6(회수율 40%)")
    cr = _credit_risk(lgd, start, end, source, slope_k)
    st.caption(f"기준일 {cr['date']}  ·  ⚠️ 등급 PD=글로벌 proxy(한국 보정 아님), "
               "시장 PD=위험중립(실세계 PD 과대) — 격차가 위험프리미엄")
    for g in cr["grades"]:
        items = cr["items"].get(g, [])
        if not items:
            continue
        st.markdown(f"**{g}**")
        df = pd.DataFrame(items)
        show = df.assign(
            만기=df["maturity"].map(lambda x: f"{int(x)}Y"),
            스프레드bp=df["spread_bp"].round(1),
            시장PD위험중립=(df["pd_market_rn"] * 100).round(2).astype(str) + "%",
            등급PD=(df["pd_rating"] * 100).round(2).astype(str) + "%",
            EL성분bp=df["el_spread_bp"].round(1),
            위험프리미엄bp=df["risk_premium_bp"].round(1),
        )[["만기", "스프레드bp", "시장PD위험중립", "등급PD", "EL성분bp", "위험프리미엄bp"]]
        st.dataframe(show, use_container_width=True, hide_index=True)
        # 스프레드 분해 막대(EL vs 위험프리미엄)
        fig5 = go.Figure()
        mlabels = [f"{int(m)}Y" for m in df["maturity"]]
        fig5.add_bar(x=mlabels, y=df["el_spread_bp"], name="기대손실(EL)")
        fig5.add_bar(x=mlabels, y=df["risk_premium_bp"], name="위험프리미엄")
        fig5.update_layout(barmode="stack", yaxis_title="스프레드(bp)", height=320,
                           title=f"{g} 스프레드 분해")
        st.plotly_chart(fig5, use_container_width=True)
    st.caption("credit triangle: PD_위험중립 = 1-exp(-(spread/LGD)·T). EL성분 = 등급PD×LGD. "
               "한국 발행사별 실측 PD는 KIS/NICE 독점 → 등급 proxy 사용.")
