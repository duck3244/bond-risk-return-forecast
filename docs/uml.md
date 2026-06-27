# UML — 시스템 구조도

> `backend/src/bond_risk` + `backend/app` + `frontend` 의 실제 코드(2026-06 기준)에서 추출한 UML.
> 모든 다이어그램은 Mermaid(렌더 가능). 보완 문서: [architecture.md](architecture.md)(설계 결정·실험 결과).

---

## 1. 패키지 의존도 (Component)

레이어: **data → (curve · models) → experiments → (risk · backtest) → app → frontend**.
화살표 = "import/사용".

```mermaid
flowchart TD
    subgraph FE["frontend (Vue 3 + Vite 5)"]
        FAPI["src/api.ts (fetch /api/*)"]
        FEAT["features/*.vue (5탭)"]
    end

    subgraph APP["backend/app"]
        API["api.py (FastAPI REST)"]
        DASH["dashboard.py (Streamlit 5탭)"]
        SVC["service.py (공유 분석 레이어)"]
    end

    subgraph CORE["backend/src/bond_risk"]
        CFG["config.py"]
        subgraph DATA["data/"]
            LOAD["loaders.py"]
            ECOS["ecos.py"]
            PANEL["panel.py"]
            CORP["corp_curve.py"]
        end
        subgraph CURVE["curve/"]
            NS["nelson_siegel.py"]
            BMK["benchmarks.py"]
        end
        subgraph MODELS["models/"]
            DL["dl_curve.py"]
            SPR["spread.py"]
        end
        subgraph EXP["experiments/"]
            CEVAL["curve_eval.py"]
            SEVAL["spread_eval.py"]
            SSTRAT["spread_strategy.py"]
        end
        subgraph RISK["risk/"]
            MET["metrics.py"]
            PORT["portfolio.py"]
            CRED["credit.py"]
        end
        subgraph BT["backtest/"]
            ENG["engine.py"]
        end
    end

    FEAT --> FAPI
    FAPI -->|"HTTP /api"| API
    API --> SVC
    DASH --> SVC

    SVC --> LOAD
    SVC --> PANEL
    SVC --> CORP
    SVC --> NS
    SVC --> SEVAL
    SVC --> MET
    SVC --> PORT
    SVC --> CRED
    SVC --> ENG
    SVC --> CFG

    LOAD --> ECOS
    PANEL --> LOAD
    CORP --> PANEL
    CORP --> NS
    CEVAL --> NS
    CEVAL --> BMK
    CEVAL --> DL
    SEVAL --> SPR
    SEVAL --> PANEL
    SSTRAT --> SEVAL
    SSTRAT --> ENG
    ENG --> MET
    PORT --> MET
    ECOS --> CFG
```

---

## 2. 곡선 예측기 인터페이스 (공정 비교 강제)

모든 곡선 예측기는 **동일 `fit / forecast` 시그니처**를 따라 같은 워크포워드 분할에서
apples-to-apples 비교된다(핵심 설계 결정). `walk_forward_curve_eval` 이 이 인터페이스로 4모형을 호출한다.

```mermaid
classDiagram
    class CurveForecaster {
        <<interface 덕타이핑>>
        +fit(panel, maturities) self
        +forecast(h, maturities) ndarray
    }

    class RandomWalkForecaster {
        -_last ndarray
        +fit(panel) self
        +forecast(h) ndarray
    }
    class AR1Forecaster {
        -_phi ndarray
        -_c ndarray
        -_last ndarray
        +fit(panel) self
        +forecast(h) ndarray
    }
    class DynamicNelsonSiegel {
        +lam float
        +maturities ndarray
        +betas_ DataFrame
        +ar_coef_ ndarray
        +fit(panel, maturities) self
        +forecast_betas(h) ndarray
        +forecast(h, maturities) ndarray
        +fitted_curve(date_idx) ndarray
    }
    class DLNSForecaster {
        +backbone str
        +lookback int
        +hidden int
        +epochs int
        +lam float
        +n_exog int
        +fit(panel, maturities, exog) self
        +forecast_betas(h) ndarray
        +predict_h_from_betas(window, h, exog) ndarray
        +forecast(h, maturities) ndarray
    }

    CurveForecaster <|.. RandomWalkForecaster
    CurveForecaster <|.. AR1Forecaster
    CurveForecaster <|.. DynamicNelsonSiegel
    CurveForecaster <|.. DLNSForecaster

    class walk_forward_curve_eval {
        <<function>>
        +eval(panel, maturities, horizon) dict
    }
    walk_forward_curve_eval ..> CurveForecaster : 4모형 동일분할 비교

    note for DLNSForecaster "NS 요인 차분(Δ) 학습(비정상성 대응). exog 지정 시 거시결합 DLNS-X. torch 선택 의존."
```

> NS 자유함수 `ns_loadings` · `ns_yield` · `fit_nelson_siegel` 는 `DynamicNelsonSiegel`·`DLNSForecaster`·`corp_curve` 가 공유.

---

## 3. 신용스프레드 예측 · 평가 · 전략

`SpreadForecaster`(스프레드 '변화 Δ' 예측) → `walk_forward_spread_eval`(RMSE + 방향성 정확도,
RW/AR(1) 베이스라인 동반) → `backtest_spread_timing`(방향예측을 매매신호로 전환해 위험조정 성과 검증).

```mermaid
classDiagram
    class SpreadForecaster {
        +kind str
        +model Pipeline_or_GBR
        +fit(X, y) self
        +predict(X) ndarray
    }
    class build_spread_dataset {
        <<function>>
        +run(panel, spread_col, horizon) tuple
    }
    class walk_forward_spread_eval {
        <<function>>
        +run(panel, horizon, kinds) dict
    }
    class backtest_spread_timing {
        <<function>>
        +run(panel, spread_col, horizon, mode) dict
    }

    walk_forward_spread_eval ..> SpreadForecaster
    walk_forward_spread_eval ..> build_spread_dataset
    backtest_spread_timing ..> walk_forward_spread_eval
    backtest_spread_timing ..> evaluate_strategy

    note for walk_forward_spread_eval "RW = Δ̂ 0 (방향신호 없음 → NaN). AR(1) = 평균회귀 베이스라인."
```

---

## 4. 데이터 레이어

`load_yield_panel` 단일 진입점이 **ECOS → pykrx → 합성** 순으로 폴백. `corp_curve` 는
실 3년 앵커에 스프레드 형상을 모델링하고, `CorpCurveSource` 프로토콜로 실 다만기 소스를 교체 가능.

```mermaid
classDiagram
    class load_yield_panel {
        <<function>>
        +run(start, end, maturities, grades, use_synthetic, ecos_config) DataFrame
    }
    class synthetic_yield_panel {
        <<function>>
        +run(start, end, maturities, grades, seed) DataFrame
    }
    class fetch_otc_yield_panel {
        <<function pykrx>>
        +run(start, end) DataFrame
    }
    class EcosClient {
        +api_key str
        +base_url str
        +session object
        +fetch_series(stat, item, start, end) Series
        +fetch_panel(label_to_item, start, end) DataFrame
        +list_items(stat_code) DataFrame
    }
    class fetch_ecos_yield_panel {
        <<function>>
        +run(start, end, maturities, grades, cfg) DataFrame
    }
    class fetch_macro_features {
        <<function 기준금리·CPI·M2>>
        +run(start, end, cfg) DataFrame
    }
    class panel {
        <<module>>
        +credit_spread(panel) DataFrame
        +term_structure_features(panel) DataFrame
    }
    class CorpCurveSource {
        <<Protocol>>
        +fetch(start, end, grades, maturities) DataFrame
    }
    class FreeSISCorpCurve {
        +fetch() 스텁
    }
    class PykrxCorpCurve {
        +fetch() 스텁
    }
    class build_corp_surface {
        <<function>>
        +run(panel, grades, maturities, slope_k) DataFrame
    }

    CorpCurveSource <|.. FreeSISCorpCurve
    CorpCurveSource <|.. PykrxCorpCurve

    load_yield_panel ..> EcosClient : 1순위
    load_yield_panel ..> fetch_otc_yield_panel : 2순위
    load_yield_panel ..> synthetic_yield_panel : 폴백
    fetch_ecos_yield_panel ..> EcosClient
    build_corp_surface ..> panel
    EcosClient ..> EcosConfig
```

---

## 5. 위험 · 포트폴리오 · 신용위험

성과지표(`metrics`)를 토대로 배분(`portfolio`)·백테스트(`backtest`)·신용분해(`credit`)가 구성된다.

```mermaid
classDiagram
    class metrics {
        <<module>>
        +sharpe_ratio(returns, rf, periods) float
        +sortino_ratio(returns, rf, periods) float
        +information_ratio(returns, benchmark) float
        +value_at_risk(returns, alpha) float
        +conditional_var(returns, alpha) float
        +max_drawdown(returns) float
        +calmar_ratio(returns, periods) float
        +modified_duration(...) float
        +convexity(...) float
    }
    class portfolio {
        <<module>>
        +mean_variance_weights(mu, cov) ndarray
        +risk_parity_weights(cov) ndarray
        +cvar_risk_parity_weights(returns, alpha) ndarray
    }
    class engine {
        <<module backtest>>
        +bond_total_return(yields, durations) DataFrame
        +evaluate_strategy(returns, benchmark) dict
    }
    class credit {
        <<module>>
        +rating_pd(rating, horizon_years) float
        +spread_implied_pd(spread_bp, lgd, T) float
        +decompose_spread(spread_bp, rating, lgd) dict
        +credit_metrics(spread_bp, rating, lgd) dict
        +expected_loss(pd, lgd) float
        +unexpected_loss(pd, lgd, exposure) float
    }

    engine ..> metrics
    portfolio ..> metrics : CVaR 기여

    note for credit "PD 두 proxy. ① 등급 PD(실세계 글로벌 테이블) ② 스프레드 역산 PD(위험중립). spread = EL성분 + 위험프리미엄."
```

---

## 6. 설정 (Config)

`load_config()` 가 `configs/config.yaml` + `.env`(ECOS 키) 를 dataclass 트리로 합친다.

```mermaid
classDiagram
    class Config {
        +seed int
        +data DataConfig
        +risk RiskConfig
        +ecos EcosConfig
    }
    class DataConfig {
        +treasury_maturities list
        +corporate_grades list
        +start str
        +end str
        +use_synthetic bool
        +cache_dir str
    }
    class RiskConfig {
        +rf_annual float
        +periods_per_year int
        +var_alpha float
    }
    class EcosConfig {
        +api_key str
        +base_url str
        +market_rate_stat str
        +has_key() bool
    }
    Config *-- DataConfig
    Config *-- RiskConfig
    Config *-- EcosConfig
```

---

## 7. 애플리케이션 레이어

`service.py` 가 분석 함수의 단일 출처(JSON 친화 dict 반환). `api.py`(REST)와 `dashboard.py`(Streamlit)가
이를 공유하고, 프론트엔드는 REST 만 소비한다. `source=synthetic|ecos` 로 오프라인/실데이터 전환.

```mermaid
flowchart LR
    subgraph FE[frontend]
        V["features/*.vue"]
        A["api.ts"]
        V --> A
    end
    A -->|"GET /api/*"| API
    subgraph BACKAPP["backend/app"]
        API["api.py (REST 7 엔드포인트)"]
        DASH["dashboard.py (Streamlit 5탭)"]
        SVC["service.py (분석 함수)"]
    end
    API --> SVC
    DASH --> SVC
    SVC -->|"(start,end,source) 캐시"| CORE["bond_risk.*"]
```

REST 엔드포인트(전부 GET): `/health` · `/yield-curve` · `/series/{label}` · `/credit-surface` ·
`/spread-forecast` · `/credit-risk` · `/portfolio`.

---

## 8. 시퀀스 — 대시보드 요청 흐름

예: `GET /spread-forecast?horizon=20&kind=ridge&source=ecos`.

```mermaid
sequenceDiagram
    participant U as Vue (SpreadForecast.vue)
    participant API as FastAPI (api.py)
    participant S as service.py
    participant L as load_yield_panel
    participant P as panel.credit_spread
    participant E as walk_forward_spread_eval
    participant M as SpreadForecaster

    U->>API: GET /api/spread-forecast (proxy→:8000)
    API->>S: spread_forecast(horizon, kind, source)
    S->>L: get_panel(start, end, source) [캐시 미스 시]
    alt source=ecos & 키 존재
        L->>L: EcosClient.fetch_panel
    else
        L->>L: synthetic_yield_panel (폴백)
    end
    L-->>S: 수익률 패널 DataFrame
    S->>P: credit_spread(panel)
    P-->>S: SPREAD_*_bp 컬럼
    S->>E: walk_forward_spread_eval(panel, horizon, kinds)
    E->>M: fit(X,y) / predict(X) (등급·모델별)
    M-->>E: Δ̂ → RMSE + 방향성 정확도
    E-->>S: dict (등급·모델별)
    S-->>API: JSON dict (RW/AR/ML 비교)
    API-->>U: 200 JSON → ECharts 표/차트
```

---

## 9. 시퀀스 — 데이터 로딩 폴백

`load_yield_panel(use_synthetic=False)` 의 폴백(캐시 → ECOS → pykrx → 합성).

```mermaid
sequenceDiagram
    participant C as caller (service/scripts)
    participant L as load_yield_panel
    participant Cache as parquet 캐시
    participant Ecos as EcosClient
    participant Pykrx as pykrx
    participant Syn as synthetic_yield_panel

    C->>L: load_yield_panel(start, end, use_synthetic=False)
    L->>Cache: cache_path 존재?
    alt 캐시 히트
        Cache-->>C: DataFrame
    else 실데이터 시도
        L->>Ecos: fetch_ecos_yield_panel (키 있으면)
        alt ECOS 성공
            Ecos-->>C: 공식 패널
        else ECOS 실패/무키
            L->>Pykrx: fetch_otc_yield_panel
            alt pykrx 성공
                Pykrx-->>C: 스크래핑 패널
            else 전부 실패
                L->>Syn: synthetic_yield_panel(seed)
                Syn-->>C: 합성 패널 (테스트·오프라인 보장)
            end
        end
    end
```

---

> 갱신 규칙: 모듈/클래스/엔드포인트 추가 시 본 파일의 해당 다이어그램과
> [architecture.md](architecture.md) 모듈 트리를 함께 갱신한다.
