"""FastAPI REST — app.service 를 JSON 으로 노출.

run: uvicorn app.api:app --reload --port 8000   (PYTHONPATH=src 또는 editable 설치)
docs: http://localhost:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query

from app import service

app = FastAPI(
    title="bond-risk-return-forecast API",
    description="한국 채권 위험조정수익 분석·예측 대시보드 API",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **service.data_status()}


@app.get("/yield-curve")
def yield_curve(start: str = service.DEFAULT_START, end: str = service.DEFAULT_END,
                source: str = Query("synthetic", pattern="^(synthetic|ecos)$")) -> dict:
    return service.yield_curve(start, end, source)


@app.get("/series/{label}")
def series(label: str, start: str = service.DEFAULT_START, end: str = service.DEFAULT_END,
           source: str = Query("synthetic", pattern="^(synthetic|ecos)$")) -> dict:
    try:
        return service.series_history(label, start, end, source)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/credit-surface")
def credit_surface(slope_k: float = 0.5, start: str = service.DEFAULT_START,
                   end: str = service.DEFAULT_END,
                   source: str = Query("synthetic", pattern="^(synthetic|ecos)$")) -> dict:
    return service.credit_surface(slope_k, start, end, source)


@app.get("/spread-forecast")
def spread_forecast(horizon: int = Query(20, ge=1, le=120),
                    kind: str = Query("ridge", pattern="^(ridge|gbr)$"),
                    start: str = service.DEFAULT_START, end: str = service.DEFAULT_END,
                    source: str = Query("synthetic", pattern="^(synthetic|ecos)$")) -> dict:
    return service.spread_forecast(horizon, kind, start, end, source)


@app.get("/credit-risk")
def credit_risk(lgd: float = Query(0.6, gt=0, le=1), slope_k: float = 0.5,
                start: str = service.DEFAULT_START, end: str = service.DEFAULT_END,
                source: str = Query("synthetic", pattern="^(synthetic|ecos)$")) -> dict:
    return service.credit_risk(lgd=lgd, start=start, end=end, source=source, slope_k=slope_k)


@app.get("/portfolio")
def portfolio(universe: str = Query("ktb", pattern="^(ktb|corp)$"),
              alpha: float = Query(0.05, gt=0, lt=0.5),
              start: str = service.DEFAULT_START, end: str = service.DEFAULT_END,
              source: str = Query("synthetic", pattern="^(synthetic|ecos)$")) -> dict:
    return service.portfolio(universe, alpha, start, end, source)
