"""M3 딥러닝 수익률곡선 확장(DLNS: LSTM/GRU/MLP) — 구현 완료.

연구 결과: DLNS/LSTM 은 미국·유럽 데이터에서 DNS 를 능가하나 '한국 KTB 직접 비교'는
공개 증거가 부재 — 이 프로젝트의 핵심 기여 포인트. 본 모듈이 그 직접 비교를 제공한다
(bond_risk.experiments.curve_eval). torch 는 선택 의존성(미설치 시 관련 테스트 skip).

실 ECOS 국고채(2015~2024) 1스텝 예측 결과: RW≈AR(1) < DNS≈DLNS
→ 1일 horizon 에서는 단순 벤치마크(RW/AR)가 우월. 연구의 'naive>ML' 결과를 한국에서 재현.
"""
from bond_risk.models.dl_curve import DLNSForecaster

__all__ = ["DLNSForecaster"]
