# bond-risk-return-forecast

> 한국 채권(국고채·회사채) **위험 대비 수익률(risk-adjusted return)** 분석·예측 MVP
> — Dynamic Nelson-Siegel 수익률곡선 + CVaR 리스크패리티 + 위험조정 백테스트

![대시보드 데모 — Vue 3 프론트엔드(수익률곡선·신용 surface·스프레드 예측·위험배분·신용위험)](demo.png)

채권 트레이딩에서 **"안정성 대비 수익률"** 을 정량화·예측하는 파이프라인의 스캐폴딩입니다.
2회의 딥리서치(글로벌 방법론 + 한국 1차 데이터·라이선스 조사)를 근거로 설계했습니다
(`docs/research_summary.md`).

## 핵심 설계 원칙

1. **단순 벤치마크 우선** — 47년 미국국채 비교연구에서 ARIMA·naive가 ML/DL을 전반적으로
   능가했다. RandomWalk·AR(1)·DNS를 1급 벤치마크로 두고 DL은 *반드시* 같은 분할에서 비교한다.
2. **데이터는 네트워크/라이선스 게이트** — 무료 1차 데이터(pykrx/FreeSIS/ECOS)는 스크래핑·
   인증·약관 종속. 따라서 **오프라인 합성 패널 폴백**으로 파이프라인·테스트가 항상 동작한다.
3. **위험지표를 1급 산출물로** — 수익률뿐 아니라 Sharpe/Sortino/IR·VaR/CVaR·duration/convexity·
   MaxDD를 함께 산출. CVaR 리스크패리티로 꼬리위험을 균등배분한다.

## 로드맵 (M1~M5)

| 단계 | 내용 | 상태 |
|---|---|---|
| **M1** data | **ECOS Open API 어댑터(실데이터 검증완료)** + pykrx + 합성 폴백, 신용스프레드·기간구조 피처 | ✅ 구현·검증 |
| **M2** curve | Nelson-Siegel / DNS + RandomWalk·AR(1) 벤치마크(워크포워드 RMSE) | ✅ 구현·검증 |
| **M3** DL | DLNS(LSTM/GRU/MLP) 수익률곡선 + **한국 KTB 실데이터 직접 비교** 하니스 | ✅ 구현·검증 |
| **M4** risk | Sharpe/Sortino/IR·VaR/CVaR·duration/convexity + CVaR 리스크패리티 포트폴리오 | ✅ 구현·검증 |
| **M5-A** DLNS-X | 거시(기준금리·CPI·M2) 결합 + 다중 horizon(1/5/20/60) 비교 | ✅ 구현·검증(RW 우위 확인) |
| **M5-B** spread | 회사채 신용스프레드 예측(Ridge/GBR vs RW/AR) — RMSE + 방향성 정확도 | ✅ 구현·검증(ML 실익 확인) |
| **M5-C** risk | M4(CVaR-RP) 실 ECOS 재검증 + 스프레드 방향예측 매매신호 백테스트 | ✅ 구현·검증 |
| **M5-D** surface | 회사채 등급×만기 surface(실 3년 앵커+모델 형상) + 신용 래더 CVaR-RP | ✅ 구현·검증 |
| **M6-B** app | FastAPI(REST) + Streamlit 대시보드 — 곡선·신용 surface·스프레드 예측·위험배분 | ✅ 구현·검증 |
| **M6-C** credit | PD/LGD 신용등급 proxy(credit triangle + 등급 PD 테이블) — 스프레드 EL/위험프리미엄 분해 | ✅ 구현·검증 |
| **M6-A** | 실 다만기·부도 데이터 어댑터(FreeSIS, KIS/NICE) | 🔲 예정 |

## 빠른 시작

```bash
conda activate py311_pt                 # 기존 환경 재사용(신규 env 생성 금지)
cd backend
pip install -r requirements.txt         # core만이면 pandas/numpy/scipy/scikit-learn/pyyaml

export PYTHONPATH=src
python scripts/m1_build_panel.py            # 패널·스프레드·기간구조 피처
python scripts/m2_curve_benchmark.py        # DNS vs RW vs AR(1) 예측 RMSE
python scripts/m3_dl_vs_benchmarks.py --real # DLNS vs DNS/RW/AR(1) (실 ECOS, torch 필요)
python scripts/m5a_dlnsx_horizons.py --real  # DLNS-X 거시결합 다중 horizon
python scripts/m5b_spread_prediction.py --real # 신용스프레드 예측(Ridge/GBR vs RW/AR)
python scripts/m4_risk_portfolio.py --real  # 배분별 위험조정 성과(실 ECOS)
python scripts/m5c_spread_strategy_backtest.py --real  # 스프레드 방향예측 매매 백테스트
python scripts/m5d_corp_surface.py --real   # 회사채 등급×만기 surface + 신용 래더

# 대시보드 (M6-B/C) — 5탭: 곡선·신용 surface·스프레드 예측·위험배분·신용위험(PD/LGD)
PYTHONPATH=src uvicorn app.api:app --port 8000     # FastAPI REST (→ /docs)
PYTHONPATH=src streamlit run app/dashboard.py      # Streamlit 대시보드

pytest -q                                   # 82 tests
```

실데이터 시도: `python scripts/m1_build_panel.py --real` (pykrx/KRX 인증 필요, 실패 시 자동 합성 폴백)

## 문서

- `docs/research_summary.md` — 딥리서치 결과(글로벌 방법론 + 한국 데이터·라이선스)
- `docs/datasets.md` — 데이터 소스·라이선스·접근 경로(KOFIA/KRX/ECOS/채권평가사)
- `docs/architecture.md` — 모듈 구조·설계 결정·실험 결과(M3~M6)
- `docs/uml.md` — UML 구조도(패키지 의존도·클래스·시퀀스, Mermaid)

검증 환경: **conda `py311_pt`** (Python 3.11). 신규 환경 생성 없이 기존 환경 재사용.
