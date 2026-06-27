# 아키텍처

> 시각적 구조도(패키지 의존도·클래스·시퀀스 다이어그램)는 [uml.md](uml.md) 참조.

## 모듈 구조

```
backend/
├─ src/bond_risk/
│  ├─ config.py              # configs/config.yaml → dataclass
│  ├─ data/
│  │  ├─ ecos.py             # 한국은행 ECOS Open API 어댑터(EcosClient, fetch_ecos_yield_panel) — 실데이터 검증완료
│  │  ├─ loaders.py          # load_yield_panel 단일 진입점: ECOS→pykrx→합성 폴백
│  │  ├─ panel.py            # credit_spread(), term_structure_features()
│  │  └─ corp_curve.py       # build_corp_surface(실 3년 앵커+스프레드 형상 모델) + CorpCurveSource 어댑터(FreeSIS/pykrx 스텁)
│  ├─ curve/
│  │  ├─ nelson_siegel.py    # ns_yield/fit_nelson_siegel, DynamicNelsonSiegel(2단계 DNS)
│  │  └─ benchmarks.py       # RandomWalkForecaster, AR1Forecaster
│  ├─ models/
│  │  ├─ dl_curve.py         # DLNSForecaster(LSTM/GRU/MLP) — NS 요인 '차분'을 학습(비정상성 대응), 거시결합 DLNS-X
│  │  └─ spread.py           # 신용스프레드 예측기(Ridge/GBR) — 스프레드 '변화(Δ)'를 피처 기반 학습
│  ├─ experiments/
│  │  ├─ curve_eval.py       # walk_forward_curve_eval — DLNS/DNS/AR(1)/RW 동일분할 h스텝 RMSE
│  │  ├─ spread_eval.py      # 신용스프레드 h스텝 비교(Ridge/GBR vs AR(1)/RW) — RMSE + 방향성 정확도
│  │  └─ spread_strategy.py  # 신용 타이밍 전략 백테스트 — 방향예측을 매매신호로(long/flat·short)
│  ├─ risk/
│  │  ├─ metrics.py          # Sharpe/Sortino/IR·VaR/CVaR·MaxDD·Calmar·duration/convexity
│  │  ├─ portfolio.py        # mean_variance / risk_parity(ERC) / cvar_risk_parity
│  │  └─ credit.py           # PD/LGD — 등급 PD(실세계 proxy) + 스프레드 역산 PD(위험중립) + 스프레드 EL/위험프리미엄 분해
│  └─ backtest/
│     └─ engine.py           # bond_total_return(듀레이션 근사), evaluate_strategy
├─ app/                      # service.py(공유 분석 레이어) · api.py(FastAPI REST) · dashboard.py(Streamlit 5탭)
├─ scripts/                  # m1_build_panel · m2_curve_benchmark · m3_dl_vs_benchmarks · m4_risk_portfolio · m5a~m5d
├─ tests/                    # 82 tests (metrics·curve·data·portfolio·models·spread·strategy·credit·corp_curve·ecos·api·config)
└─ configs/config.yaml

frontend/                    # Vue 3 + Vite 5 + Tailwind 3 SPA(REST 소비) — docs/TECH_REVIEW.md 참조
```

## 공통 데이터 규약

수익률 패널: `pandas.DataFrame`, index=`DatetimeIndex`(영업일), 값=수익률(%, 연율).
- 국고채 컬럼: `KTB_{만기}Y` (예: `KTB_3Y`)
- 회사채 컬럼: `CORP_{등급}_{만기}Y` (예: `CORP_AA-_3Y`)
- 스프레드(파생): `SPREAD_{등급}_{만기}Y_bp` (bp)

## 예측기 인터페이스 (공정 비교 강제)

모든 곡선 예측기는 동일 시그니처를 따른다 → 같은 워크포워드 분할에서 apples-to-apples 비교:
```python
model.fit(panel[, maturities]).forecast(h) -> np.ndarray  # shape=(n_maturities,)
```
대상: `RandomWalkForecaster`, `AR1Forecaster`, `DynamicNelsonSiegel`, (M3) `DLNSForecaster`.

## 핵심 설계 결정

1. **합성 폴백 우선**: 데이터가 네트워크/라이선스 게이트이므로 `use_synthetic` 분기 + 자동 폴백.
   → 테스트·CI가 오프라인에서 항상 통과.
2. **위험지표 양수 보고 관례**: VaR/CVaR/MaxDD는 손실을 양수로 반환(CVaR ≥ VaR 불변식 테스트).
3. **포트폴리오 최적화 스케일 불변화**: 위험기여를 분수(fraction)로 정규화 → 분산 절대크기(~1e-4)에
   무관하게 SLSQP 수렴.
4. **공정 비교 인터페이스 고정**: 모든 곡선 예측기(RW/AR1/DNS/DLNS/DLNS-X)가 동일 시그니처를 따라
   같은 워크포워드 분할에서 apples-to-apples 비교(M3~M5-A 구현). torch 는 선택 의존(DL 미설치 시 벤치마크만).
5. **예측 vs 위험엔진 분리**: 곡선·스프레드 '예측'(curve/models/experiments)과 위험지표·배분·백테스트
   (risk/backtest)를 분리. 예측→포지션→위험지표 연결(M5-C)이 end-to-end 작동하도록 service 레이어(`app/`)가 양쪽을 조합.

## M3 결과 (실 ECOS 국고채 2015~2024, 1스텝 예측)

| 모형 | RMSE(전체) | 비고 |
|---|---|---|
| **RandomWalk** | **0.0524** | 최우수(naive) |
| AR(1) | 0.0526 | |
| DNS | 0.0631 | |
| DLNS(LSTM) | 0.0638 | DNS와 동급 |

741개 test 표본. **1일 horizon 에서는 단순 벤치마크(RW/AR)가 DL/DNS를 능가** — 47년 미국국채
연구의 'naive/ARIMA > ML' 결과를 한국 KTB 실데이터로 재현. DLNS는 DNS와 동급(요인 차분 학습으로
정상화). 핵심 교훈: **DL을 쓸 거면 다중일·다요인 horizon, 또는 거시변수 결합(M5)에서 가치 입증 필요**.

> 구현 주의: DLNS는 요인 '수준'이 아닌 '차분(증분)'을 예측한다. 수준을 직접 예측하면 금리 추세로
> test 요인이 train 분포를 벗어나 RMSE가 폭증(검증 중 1.06 → 0.064로 수정). RW = '증분 0' 에 해당.

## M5-A 결과 (DLNS-X 거시결합 + 다중 horizon, 실 ECOS 국고채 2015~2024)

거시변수(기준금리·CPI YoY·M2 YoY) 결합 DLNS-X 를 horizon 1/5/20/60일에서 비교. RMSE(전체):

| 모형 | h=1 | h=5 | h=20 | h=60 |
|---|---|---|---|---|
| **RandomWalk** | **0.0524** | **0.1222** | **0.2709** | **0.4656** |
| AR(1) | 0.0526 | 0.1244 | 0.2836 | 0.5229 |
| DNS | 0.0631 | 0.1323 | 0.3076 | 0.6049 |
| DLNS | 0.0638 | 0.1323 | 0.2867 | 0.5385 |
| DLNS-X | 0.0631 | 0.1315 | 0.3034 | 0.6494 |

**모든 horizon 에서 RandomWalk 우승.** 거시결합(DLNS-X)은 단기엔 DNS와 동급, h=60에선 오히려
최악(0.649) — 거시를 horizon 동안 고정(hold)하는 가정의 한계 + 과적합. DLNS(무거시)가 장기엔
DLNS-X보다 나음(h=60: 0.539 vs 0.649). **결론: KTB 수준(level) 점예측에서 거시결합·DL은
RW를 못 이긴다**(시장 효율성·near-random-walk). 이는 47년 미국국채 연구와 일관된 유효한 음성 결과.

> 시사점: DL/거시의 가치는 (수준 점예측이 아니라) ① 방향성·변동성/위험 예측, ② 신용스프레드
> (예측가능성↑), ③ 월별 저빈도·장기 데이터, ④ 곡선 '형태' 변화에서 찾아야 한다.

## M5-B 결과 (신용스프레드 예측, 실 ECOS AA-/BBB- 3년, 735 test)

회사채 3년 등급별 신용스프레드(bp)를 Ridge/GBR vs AR(1)/RW로 예측. **RMSE(bp)와 방향성 정확도**:

| h | 등급 | 최우수(RMSE) | RW 대비 | ML 방향정확도 |
|---|---|---|---|---|
| 5 | AA- | **ridge 3.33** | RW 4.20 → **-21%** | gbr 0.699 |
| 5 | BBB- | AR(1) 3.39 | RW 3.39 (동급) | ridge 0.671 |
| 20 | AA- | **ridge 12.37** | RW 14.51 → **-15%** | gbr 0.677 |
| 20 | BBB- | AR(1) 11.18 | RW 11.23 | ridge **0.726** |
| 60 | AA- | **gbr 29.22** | RW 30.53 → -4% | gbr **0.796** |
| 60 | BBB- | AR(1) 24.91 | RW 25.31 | ridge 0.665 |

**핵심: 수익률곡선 수준(M3/M5-A)과 정반대로, 신용스프레드는 ML이 실익을 낸다.**
① AA- 는 모든 horizon 에서 ML(ridge/gbr)이 RW보다 RMSE 낮음(최대 -21%). ② **방향성 정확도가
전 등급·전 horizon 에서 0.6~0.8** (확대/축소 적중 — 위험조정 트레이딩의 핵심 신호). RW는 Δ=0이라
방향 신호 없음. ③ AR(1)도 스프레드 평균회귀로 강한 베이스라인(특히 BBB- RMSE). 결론: **DL/ML의
가치는 수익률 수준이 아니라 신용스프레드(예측가능성↑·방향성)에 있다** — M5-B 가설 입증.

## M5-C 결과 (위험엔진 통합, 실 ECOS)

**① M4(CVaR-RP) 실데이터 재검증** — 국고채 만기축 배분(2015~2024, n=2468):

| 배분 | Sharpe | CVaR5% | MaxDD | AnnRet |
|---|---|---|---|---|
| EqualWeight | -0.040 | 0.00972 | 0.2834 | 0.0225 |
| RiskParity(ERC) | -0.484 | 0.00174 | 0.0466 | 0.0193 |
| **CVaR-RiskParity** | -0.510 | **0.00166** | **0.0439** | 0.0192 |

2015~2024 금리상승기라 KTB 총수익의 위험조정성과는 음(-)이지만, **CVaR-RP가 설계대로 최저
꼬리위험(CVaR)·최저 MaxDD 달성**(EqualWeight 대비 MaxDD 0.28→0.04). 위험제어 목적엔 유효.

**② 신용 타이밍 전략**(M5-B 방향예측 → 매매신호, GBR h=20, long/flat) — 신용 초과수익 기준:

| 등급 | 전략 Sharpe | 매수보유 Sharpe | IR | 판정 |
|---|---|---|---|---|
| AA- | -3.36 | -3.56 | **+1.93** | ✅ 전략 우위(MaxDD 0.026→0.003) |
| BBB- | 7.17 | 10.54 | -5.29 | ❌ 매수보유 우위(강한 캐리) |

**AA-: 스프레드 타이밍이 위험조정수익 개선**(양(+) IR, MaxDD·CVaR 대폭 축소) — M5-B의 AA- 예측력이
실제 수익으로 연결됨. **BBB-: 매수보유 우위**(BBB- 캐리가 강해 항상보유가 유리, 타이밍은 좋은 구간을
놓침). ⚠️ 절대 Sharpe 크기는 '캐리 지배(carry-dominated) 초과수익 proxy'의 산물로 과대 — 부도/유동성
미반영. 결론: **예측→포지션→위험지표 연결이 end-to-end 작동**하며, 예측력이 강한 AA-에서 실익 확인.

## M5-D 결과 (회사채 등급×만기 surface + 신용 래더 위험배분, 실 ECOS)

**데이터 제약**: 등급×만기 회사채 원자료의 무인증 접근 경로 없음(pykrx=KRX 로그인 필수,
FreeSIS=JS/세션 게이트, ECOS=3년 등급물만). → `build_corp_surface`: 실 ECOS 앵커(KTB 곡선 +
실 3년 스프레드)에 스프레드 기간구조 `shape(m)=(m/3)^k` 모델로 만기 확장. **3년=실측, 그 외
형상=모델**. `CorpCurveSource` 프로토콜 + `FreeSISCorpCurve`/`PykrxCorpCurve` 스텁(자격 확보 시 교체).

생성 surface(slope_k=0.5) 신용스프레드(bp, 최근 60일 평균) — 우상향 IG 신용곡선:

| 등급 | 1Y | 2Y | 3Y(실측) | 5Y | 10Y |
|---|---|---|---|---|---|
| AA- | 34.5 | 48.8 | **59.7** | 77.1 | 109.1 |
| BBB- | 370 | 524 | **641** | 828 | 1171 |

**신용 래더(등급×만기 10개) 위험조정 배분**:

| 배분 | Sharpe | CVaR5% | MaxDD | AnnRet |
|---|---|---|---|---|
| EqualWeight | 1.43 | 0.00335 | 0.0869 | 0.0606 |
| RiskParity(ERC) | 2.51 | 0.00112 | 0.0195 | 0.0472 |
| **CVaR-RiskParity** | **3.20** | **0.00094** | **0.0135** | 0.0495 |

**CVaR-RP가 최고 Sharpe + 최저 꼬리위험(CVaR)·MaxDD 동시 달성** — 연구(Pacific-Basin Finance J.
2025)의 'CVaR-RP가 Sharpe·Calmar 개선'을 신용 래더에서 재현. M5-C의 KTB(금리상승기 음 Sharpe)와
대비되게, 신용 캐리가 있는 래더에선 위험엔진이 뚜렷한 가치. ⚠️ 비3년 만기는 3년 앵커×형상이라
일부 기계적 공선성 — 실 다만기 데이터(FreeSIS/pykrx 어댑터)로 교체 시 독립적 동학 확보.

## M6-B 대시보드 (FastAPI + Streamlit)

`app/` 에 공유 서비스 레이어 기반 대시보드:
- `app/service.py` — 분석 함수(패널 캐시·수익률곡선·신용 surface·스프레드 예측·위험배분), JSON 친화 dict 반환.
- `app/api.py` — FastAPI REST(`/yield-curve`·`/credit-surface`·`/spread-forecast`·`/credit-risk`·`/portfolio`·`/series/{label}`·`/health`).
- `app/dashboard.py` — Streamlit 5탭(수익률곡선·신용 surface·스프레드 예측·위험배분·신용위험 PD/LGD), plotly 차트, service in-process 호출.

```bash
PYTHONPATH=src uvicorn app.api:app --port 8000   # REST (→ /docs)
PYTHONPATH=src streamlit run app/dashboard.py     # 대시보드
```

`source=synthetic|ecos` 파라미터로 오프라인/실데이터 전환. 라이브 검증: FastAPI 전 엔드포인트 200,
Streamlit 헤드리스 부팅 OK(`/_stcore/health=ok`). 테스트: `tests/test_api.py`(TestClient 8종).

## M6-C 결과 (PD/LGD 신용등급 proxy)

`risk/credit.py` — 한국 부도 라벨 부재(연구 결과) → PD 를 두 proxy 로 추정:
- **등급 PD(실세계 proxy)**: `RATING_PD_1Y` 공표 글로벌 회사채 평균 부도율 테이블, `rating_pd(r,T)` 누적.
- **스프레드 역산 PD(위험중립, credit triangle)**: `spread_implied_pd` = 1-exp(-(spread/LGD)·T).
- **스프레드 분해**: `decompose_spread` → 기대손실(EL) 성분 + 위험프리미엄. `credit_metrics` 종합.
- LGD 기본 0.6(회수율 40%), `unexpected_loss`(베르누이 변동성).

대시보드 5번째 탭(🛡️ 신용위험) + API `/credit-risk`. 실 ECOS(2024-12-31) 결과:

| 등급/만기 | 스프레드bp | 시장PD(위험중립) | 등급PD(실세계) | EL성분bp | 위험프리미엄bp |
|---|---|---|---|---|---|
| AA- 3Y | 68.8 | 3.38% | 0.15% | 3.0 | 65.8 |
| AA- 10Y | 125.6 | 18.9% | 0.50% | 3.0 | 122.6 |
| BBB- 3Y | 645.8 | 27.6% | 2.68% | 54.0 | 591.8 |
| BBB- 10Y | 1179 | 86.0% | 8.64% | 54.0 | 1125 |

**EL 성분이 스프레드의 극히 일부 → 대부분이 위험프리미엄**('신용스프레드 퍼즐' 재현). 시장 PD(위험중립)
》 등급 PD(실세계) — 격차가 위험·유동성 프리미엄. ⚠️ 등급 PD=글로벌 proxy(한국 보정 아님), 한국
발행사별 실측 PD 는 KIS/NICE 독점.

## 다음 단계

- **실 다만기·부도 데이터**: FreeSIS 세션 어댑터, KIS/NICE PD(자격·라이선스 확보 시) → proxy 실측화.
- **배포**: Docker 패키징, 스프레드 방향예측 신호의 대시보드 실시간 결합.
