"""DLNS — 딥러닝 Nelson-Siegel 수익률곡선 예측기 (M3).

설계: 2단계 DLNS. (1) 날짜별 NS 요인(level/slope/curvature)을 적합(DNS와 동일),
(2) 요인 동학을 AR(1) 대신 신경 시퀀스 모델(LSTM/GRU/MLP)로 학습 → 미래 요인 예측 →
NS 로딩으로 곡선 복원. NS 구조(3요인·해석가능·저차원)를 유지하면서 비선형 동학을 수용한다.

연구 교훈(필수): DL 우위는 데이터·horizon 의존적이며 단순 벤치마크(RW/AR/DNS)가 이기는
경우가 많다. 따라서 동일 분할에서 RandomWalk/AR(1)/DNS와 공정 비교해야 한다
(bond_risk.experiments.curve_eval). torch 는 선택 의존성.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bond_risk.curve.nelson_siegel import DEFAULT_LAMBDA, ns_loadings

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - torch 미설치 환경
    torch = None
    nn = None


def _require_torch() -> None:
    if torch is None:
        raise ImportError(
            "DLNSForecaster 에는 torch 가 필요합니다. `pip install torch` 후 사용하세요."
        )


if nn is not None:

    class _SeqNet(nn.Module):
        """시퀀스(lookback, n_in) → 다음 요인차분(n_out) 예측 인코더.

        n_in = 3(요인차분) + n_exog(거시), n_out = 3. DLNS-X 는 n_exog>0.
        """

        def __init__(self, backbone: str, hidden: int, lookback: int, n_in: int, n_out: int = 3):
            super().__init__()
            self.backbone = backbone
            if backbone in ("lstm", "gru"):
                rnn = nn.LSTM if backbone == "lstm" else nn.GRU
                self.encoder = rnn(n_in, hidden, batch_first=True)
                self.head = nn.Linear(hidden, n_out)
            elif backbone == "mlp":
                self.encoder = None
                self.head = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(lookback * n_in, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, n_out),
                )
            else:
                raise ValueError(f"지원하지 않는 backbone: {backbone}")

        def forward(self, x):  # x: (B, lookback, 3)
            if self.encoder is None:
                return self.head(x)
            out, _ = self.encoder(x)
            return self.head(out[:, -1, :])  # 마지막 시점 표현


class DLNSForecaster:
    """딥러닝 Nelson-Siegel 예측기 — DNS/RW/AR(1)과 동일한 fit/forecast 인터페이스.

    Parameters
    ----------
    backbone : {"lstm","gru","mlp"}
    lookback : 입력 시퀀스 길이(영업일)
    hidden   : 은닉 차원
    epochs   : 학습 에폭
    lr       : 학습률
    lam      : NS decay(고정)
    device   : "cpu" | "cuda"
    """

    def __init__(
        self,
        backbone: str = "lstm",
        lookback: int = 60,
        hidden: int = 32,
        epochs: int = 200,
        lr: float = 1e-3,
        lam: float = DEFAULT_LAMBDA,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.backbone = backbone
        self.lookback = lookback
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.lam = lam
        self.seed = seed
        self.device = device
        self.maturities: np.ndarray | None = None
        self.model = None
        self._mu = None       # 요인차분 표준화 평균/표준편차
        self._sd = None
        self._betas: np.ndarray | None = None  # 전체 시계열 요인(in-sample)
        # DLNS-X 거시 외생변수
        self.n_exog = 0
        self._exog_mu = None
        self._exog_sd = None
        self._exog_aligned: np.ndarray | None = None  # (T, k) panel.index 정렬 거시

    # ------------------------------------------------------------------ #
    def _factors(self, panel: pd.DataFrame) -> np.ndarray:
        loads = ns_loadings(self.maturities, self.lam)
        pinv = np.linalg.pinv(loads)
        return (pinv @ panel.values.T).T  # (T, 3)

    def _standardize(self, betas: np.ndarray) -> np.ndarray:
        return (betas - self._mu) / self._sd

    def _destandardize(self, z: np.ndarray) -> np.ndarray:
        return z * self._sd + self._mu

    def _std_exog(self, e: np.ndarray) -> np.ndarray:
        return (e - self._exog_mu) / self._exog_sd

    def _align_exog(self, panel: pd.DataFrame, exog: pd.DataFrame) -> np.ndarray:
        """거시 DataFrame 을 panel.index 에 정렬(ffill/bfill) → (T, k) 배열."""
        aligned = exog.reindex(panel.index).ffill().bfill()
        return aligned.values.astype(float)

    def fit(self, panel: pd.DataFrame, maturities: np.ndarray,
            exog: pd.DataFrame | None = None) -> DLNSForecaster:
        _require_torch()
        self.maturities = np.asarray(maturities, float)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        betas = self._factors(panel)
        self._betas = betas
        # 비정상성 대응: 요인 '수준'이 아닌 '차분(증분)'을 학습/예측한다.
        # (금리 추세로 test 요인이 train 분포 밖에 놓이는 문제 회피. RW는 증분=0 에 해당.)
        d = np.diff(betas, axis=0)            # (T-1, 3)
        self._mu = d.mean(axis=0)            # 차분 표준화 통계(train)
        self._sd = d.std(axis=0) + 1e-8
        zd = self._standardize(d)
        feat = zd                            # 기본 입력 = 요인차분

        # DLNS-X: 거시 외생변수 결합(정상화 친화 피처를 차분 시점에 정렬해 concat)
        if exog is not None:
            exog_arr = self._align_exog(panel, exog)        # (T, k)
            self._exog_aligned = exog_arr
            self.n_exog = exog_arr.shape[1]
            exog_d = exog_arr[1:]                            # 차분 시점(dates[1:])에 정렬
            self._exog_mu = exog_d.mean(axis=0)
            self._exog_sd = exog_d.std(axis=0) + 1e-8
            feat = np.concatenate([zd, self._std_exog(exog_d)], axis=1)  # (T-1, 3+k)

        if len(feat) <= self.lookback + 1:
            raise ValueError(
                f"학습 데이터가 lookback({self.lookback})보다 짧습니다(len={len(betas)})."
            )
        # 시퀀스: (N, lookback, 3+k) → (N, 3) 다음 요인차분
        X = np.stack([feat[i : i + self.lookback] for i in range(len(feat) - self.lookback)])
        y = zd[self.lookback :]
        Xt = torch.tensor(X, dtype=torch.float32, device=self.device)
        yt = torch.tensor(y, dtype=torch.float32, device=self.device)

        self.model = _SeqNet(self.backbone, self.hidden, self.lookback, 3 + self.n_exog).to(
            self.device
        )
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        self.model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            pred = self.model(Xt)
            loss = loss_fn(pred, yt)
            loss.backward()
            opt.step()
        self.model.eval()
        return self

    # ------------------------------------------------------------------ #
    def _predict_next_feat(self, feat_window: np.ndarray) -> np.ndarray:
        """표준화 입력 윈도우(lookback, 3+k) → 다음 표준화 요인차분(3,)."""
        with torch.no_grad():
            xt = torch.tensor(feat_window[None], dtype=torch.float32, device=self.device)
            return self.model(xt).cpu().numpy()[0]

    def _make_feat(self, beta_window: np.ndarray, exog_window: np.ndarray | None) -> np.ndarray:
        """수준 윈도우(L+1,3) + 거시 윈도우(L,k) → 표준화 입력(L, 3+k)."""
        d = np.diff(np.asarray(beta_window, float), axis=0)   # (L, 3)
        zd = self._standardize(d)
        if self.n_exog == 0:
            return zd
        if exog_window is None:
            raise ValueError("DLNS-X 모델에는 exog_window 가 필요합니다.")
        return np.concatenate([zd, self._std_exog(np.asarray(exog_window, float))], axis=1)

    def predict_from_betas(self, beta_window: np.ndarray,
                           exog_window: np.ndarray | None = None) -> np.ndarray:
        """요인 수준 윈도우(lookback+1, 3)[+거시(lookback,k)] → 1스텝 앞 요인 수준(3,)."""
        if self.model is None:
            raise RuntimeError("fit() 먼저 호출하세요.")
        lw = np.asarray(beta_window, float)
        feat = self._make_feat(lw, exog_window)
        zd_next = self._predict_next_feat(feat)
        return lw[-1] + self._destandardize(zd_next)  # 마지막 수준 + 예측 증분

    def forecast_betas(self, h: int = 1) -> np.ndarray:
        """in-sample 마지막 윈도우에서 h스텝 재귀 예측한 요인 수준(3,).

        DLNS-X 는 거시를 마지막 관측값으로 고정(hold)해 미래 거시 미가용 문제를 회피.
        """
        if self.model is None or self._betas is None:
            raise RuntimeError("fit() 먼저 호출하세요.")
        L = self.lookback
        levels = list(self._betas[-(L + 1) :])
        exog_win = None
        if self.n_exog:
            exog_win = self._exog_aligned[-L:].copy()  # (L,k), 마지막값 고정
        beta = None
        for _ in range(h):
            beta = self.predict_from_betas(np.array(levels[-(L + 1) :]), exog_win)
            levels.append(beta)
        return beta

    def predict_h_from_betas(self, beta_window: np.ndarray, h: int = 1,
                             exog_window: np.ndarray | None = None) -> np.ndarray:
        """수준 윈도우(L+1,3)[+거시(L,k)]에서 h스텝 재귀 예측한 요인 수준(3,). 평가용.

        거시(exog_window)는 horizon 동안 고정(hold). 미래 거시 미가용을 회피하는 표준 가정.
        """
        L = self.lookback
        levels = list(np.asarray(beta_window, float))
        beta = None
        for _ in range(h):
            beta = self.predict_from_betas(np.array(levels[-(L + 1) :]), exog_window)
            levels.append(beta)
        return beta

    def forecast(self, h: int = 1, maturities: np.ndarray | None = None) -> np.ndarray:
        """h스텝 앞 만기별 수익률 예측(DNS/RW/AR1과 동일 시그니처)."""
        mats = self.maturities if maturities is None else np.asarray(maturities, float)
        beta = self.forecast_betas(h)
        return ns_loadings(mats, self.lam) @ beta
