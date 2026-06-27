# 데이터 소스·라이선스·접근 경로

> ⚠️ 핵심 리스크: 무료 1차 데이터는 **오픈 라이선스가 아니라** 제공처 이용약관/스크래핑 종속.
> 상업화 전 약관 검토 필수.

## 무료/저비용 (시장 수익률·스프레드 시계열)

| 소스 | 제공 데이터 | 접근 | 라이선스/주의 |
|---|---|---|---|
| **KOFIA FreeSIS** (freesis.kofia.or.kr) | 최종호가수익률, 신용등급별 회사채 수익률, 발행/만기통계, 대차거래 | 웹/조회 | 무료 조회 |
| **KRX 정보데이터시스템** (data.krx.co.kr) | 채권 전종목시세·개별종목·거래실적 | 웹 | 무료, **2025.12 개편 후 로그인 필요**, 일부 JS 렌더링(세션/POST) |
| **한국은행 ECOS** (ecos.bok.or.kr/api) | 시장금리(일별, 817Y002): 국고채 1/2/3/5/10/20/30/50Y, 회사채 3Y AA-/BBB-, CD 91D, 콜금리 | **Open API**(키 자동발급), 개인 연구 OK | ✅ **어댑터 구현·실데이터 검증완료** (`data/ecos.py`) |
| **pykrx** (github.com/sharebook-kr/pykrx) | `bond.get_otc_treasury_yields()` 국고채 1/3/5/10/20/30Y·회사채 AA-/BBB-·CD | pip | **KRX/Naver 스크래핑**, 데이터 저작권 제공처 귀속, 상업용시 약관 준수 |

> 본 프로젝트의 실데이터 우선순위(`load_yield_panel(use_synthetic=False)`): **ECOS(공식, 인증키)** → pykrx(스크래핑) → 합성 폴백.

### ECOS 어댑터 사용 (구현됨)
```bash
# 1) 키 발급: ecos.bok.or.kr/api 회원가입 → 인증키 자동발급
# 2) backend/.env 에 입력:  ECOS_API_KEY=발급키   (cp .env.example .env)
```
```python
from bond_risk.config import load_config
from bond_risk.data import load_yield_panel
cfg = load_config()
panel = load_yield_panel("2024-01-01", "2024-01-31", maturities=[1,3,5,10,20,30],
                         grades=["AA-","BBB-"], use_synthetic=False, ecos_config=cfg.ecos)
```
검증된 항목코드는 `data/ecos.py`(`KTB_ITEM_CODES`/`CORP_ITEM_CODES` 등)에 고정. 통계표=817Y002,
일별, 단위 연%. ⚠️ ECOS 회사채는 **3년 등급물만** 제공 → 만기별 회사채 곡선은 FreeSIS/pykrx 보완.

## 유료/비공개 (평가단가·부도 라벨)

| 소스 | 데이터 | 비고 |
|---|---|---|
| 한국자산평가(KAP)·KIS채권평가·NICE P&I | 종목별 평가단가(mark-to-market), 수익률곡선 | API·가격·라이선스 **비공개** → 직접 문의 |
| KIS-Value / NICE P&I / 한국신용평가 | 기업 신용등급·부도 라벨 | 유료 구독, 부도/등급 데이터 ~99% 점유 |

### 채권평가사 방법론 (KAP 공식, 참고용)
- **국고채(무위험)**: 공정시가 거래 선별 → Fama-Bliss Strip & Bootstrapping → Yield Curve
- **회사채(위험)**: 전이행렬 없이 잔존만기별 스프레드 변화 추정 — Adjusted Jarrow-Lando-Turnbull

## PD/LGD 데이터 전략 (부도 라벨 유료 종속 회피)

1. **MVP(권장)**: 신용등급·신용스프레드를 PD proxy로 사용(공개 데이터로 산출 가능).
2. **확장**: 공개 부도 데이터셋(미국 American, 폴란드, 대만, 중국 SMEsD/HAT — arXiv 2411.01928)으로
   방법론 검증 후 한국 라벨 확보 시 전이. **한국 부도 데이터셋은 공개 미포함**.

## 합성 패널 (오프라인 폴백)

`synthetic_yield_panel()` — Nelson-Siegel 잠재요인(level/slope/curvature)을 확률보행시켜 실데이터와
동일 스키마(KTB_*Y / CORP_<grade>_*Y) 생성. 회사채는 국고채 + 등급별 신용스프레드(평균회귀).
실데이터·라이선스 미확보 상태에서도 파이프라인·테스트가 end-to-end 동작하도록 하는 안정적 대체재.

## 권장 피처셋 (한국판 패널 구축 시)

연구(An & Lim 2023) 기반 핵심 예측변수:
- **금리/기간구조**: 국고채 수익률곡선, 장단기금리차(term spread), level/slope/curvature
- **신용**: 신용등급, 신용스프레드(등급별·만기별), 등급전이
- **거시**: 기준금리, GDP 성장률, CPI, M2 (ECOS 결합 — TODO)
- **비재무(확장)**: 거버넌스·정보공시 지표(arXiv 2509.19042에서 OOS 2배+ 기여)
