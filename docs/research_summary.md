# 딥리서치 요약 — 한국 채권 위험조정수익 분석·예측

2회의 딥리서치(각 27/19 소스 → 적대적 검증)를 종합한 설계 근거. 상세 출처는 하단.

## 1. 글로벌 방법론 (수익률곡선·가격 예측)

| 모델/연구 | 데이터 | 결과 | 지표 |
|---|---|---|---|
| DLNS / DLNS-X (Jo·Ahn·Kim·Jang 2025) | 미국 국채 | DNS를 모든 horizon에서 능가, CPI·M2 추가가 중장기 예측력↑ | RMSE |
| DL-NS (Lee 2023) | 미국 국채 | decay 유연화, 1/3/6/12M OOS RMSE < DNS | RMSE |
| LSTM-LagLasso (IJFE) | 유로 10Y | LSTM이 MLP 대비 MSE 14~25%↓, 안정적 우월 | MSE |
| 47년 비교연구 (Singh 등) | 미국국채 6만기 | **ARIMA·naive가 ML/DL 전반 능가**, ML 중 TimeGPT·LGBM·RNN 최선 | 정확도 |

→ **교훈**: ML/DL 우위는 데이터·horizon 의존적. 단순 벤치마크(RW/AR/ARIMA/DNS)를 반드시 동반.

## 2. 위험-수익 트레이드오프 기법

| 연구 | 기법 | 위험지표 |
|---|---|---|
| CVaR 리스크패리티 + 2단계 ML (Pacific-Basin Finance J. 2025) | 꼬리위험 균등배분 + ML 예측·동적리밸런싱 → Sharpe·Calmar↑·MDD↓ | **CVaR/VaR, Sharpe, Calmar, MDD** |
| Survival-based duration (Berd·Mashal·Wang) | PD 반영 듀레이션/컨벡시티(부실채 일관 측정) | survival duration, PD |
| CFA L3 / 실무 | 채권 포트폴리오 위험-수익 측정 체계 | Sharpe/Sortino/IR, duration/convexity, spread |

## 3. 신용위험·부도·스프레드 예측 ML

- **한국 직접**: An & Lim(2023, 재무관리연구) — 회사채 발행금리, LASSO/Ridge/ElasticNet > OLS,
  핵심변수=신용등급·신용스프레드·장단기금리차·기준금리·GDP.
- Park·Auh·Song·Eom(2024, APJFS) — 한국 회사채 부도, 언더샘플링+RF 우월, **위기기 성능 저하**.
- Noh & Han(2025, 공저 NICE P&I) — 상장사 부도, SMOTE/ADASYN, XGBoost 우월.
- 이현상·오세환(2020) — KISVALUE 2,191개사, stateful LSTM이 KIS 10등급 신용평점 예측에서
  비시계열 베이스라인의 약 2배(0.3902 vs ~0.22).
- arXiv 2509.19042(중국) — 비재무지표(거버넌스·공시) 추가가 OOS 성능 2배+.

## 4. 오픈소스·벤치마크

- **OSBAP** (openbondassetpricing.com) — 341 예측변수 채권 ML 패널 + TRACE 파이프라인. **미국 전용**.
- **tomasrubin/yield-curve-forecasting** — DNS(1·2단계)·VAR·AR·RW·static NS 구현.
- PyBondLab, werleycordeiro/DNSS-Kalman 등. → **한국 대응 공개 패널·벤치마크는 부재**.

## 5. 한국 시장·데이터 (2차 리서치)

- **채권평가사 방법론(KAP 공식)**: 국고채=Fama-Bliss Strip & Bootstrapping, 회사채=Adjusted
  Jarrow-Lando-Turnbull(전이행렬 없이 잔존만기별 스프레드 추정). **API·가격·라이선스 비공개**(직접 문의).
- **무료 1차 데이터**: KOFIA FreeSIS(최종호가수익률·신용등급별 수익률·발행/만기통계), KRX
  정보데이터시스템(2025.12 개편 후 로그인 필요), 한국은행 ECOS Open API, `pykrx`(KRX/Naver 스크래핑).
- **부도 라벨**: 무료 공개·API 부재. 2024 논문조차 수작업 수집. KIS-Value/NICE P&I/한국신용평가
  유료 구독 종속.
- **한국 white space**: ① DLNS/Transformer를 KTB·회사채에 직접 적용·벤치마크 비교한 공개 연구 부재,
  ② Sharpe/VaR/CVaR/PD/LGD 통합 end-to-end 한국 채권 파이프라인 공개 사례 미확인.

## 본 프로젝트의 포지셔닝

위 white space를 겨냥: **(a)** 무료 데이터로 DNS 베이스라인 + 위험조정 백테스트 MVP를 먼저 완성,
**(b)** M3에서 DL을 한국 데이터로 단순 벤치마크와 공정 비교, **(c)** PD/LGD는 초기엔 신용등급·
스프레드 proxy로 우회(부도 라벨 유료 종속 회피).

## 한계

- 글로벌 핵심 연구 다수가 미발표 preprint(SSRN/arXiv) 자기보고. 한국 직접 검증은 3건 한정.
- "한국 통합 파이프라인/부도 데이터셋 부재"는 부정적 증거 기반 → "공개 형태로 미확인"으로 해석.

### 주요 출처
- DLNS: ssrn.com/abstract=5228495, 4447541 · LSTM: doi 10.1002/ijfe.3116 · 47년비교: arxiv 2605.09842
- CVaR-RP: sciencedirect S0927538X25001945 · survival duration: arxiv 0912.4614
- 한국 회사채 부도: doi 10.1111/ajfs.12470 · 발행금리: kci ART003008911 · DNS 국고채: kci ART002525312
- LSTM 신용평점: koreascience JAKO202011263061584 · 부도데이터 서베이: arxiv 2411.01928
- OSBAP: openbondassetpricing.com · tomasrubin/yield-curve-forecasting · KAP: koreaap.com
- 데이터: freesis.kofia.or.kr · data.krx.co.kr · ecos.bok.or.kr · github.com/sharebook-kr/pykrx
