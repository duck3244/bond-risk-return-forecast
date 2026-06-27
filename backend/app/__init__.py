"""M6-B 대시보드 — FastAPI(REST) + Streamlit(시각화) 공유 서비스 레이어.

app.service : 분석 함수(패널 로딩·수익률곡선·신용 surface·스프레드 예측·위험배분)
app.api     : service 를 JSON REST 로 노출(FastAPI)
app.dashboard: service 를 직접 호출해 시각화(Streamlit)
"""
