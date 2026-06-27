"""bond_risk — 한국 채권 위험조정수익(risk-adjusted return) 분석·예측 MVP.

축(roadmap):
  M1 data    : pykrx/FreeSIS 어댑터 + 오프라인 합성 패널(수익률곡선·신용스프레드)
  M2 curve   : Nelson-Siegel / Dynamic Nelson-Siegel + RW·AR(1) 벤치마크
  M3 (확장)  : 딥러닝 수익률곡선(DLNS/LSTM) — 한국 직접 비교 (스텁)
  M4 risk    : Sharpe/Sortino/IR·VaR/CVaR·duration/convexity + CVaR 리스크패리티
  M5 backtest: 매수보유 vs 전략 백테스트·위험조정 성과 리포트
"""

__version__ = "0.1.0"
