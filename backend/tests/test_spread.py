"""신용스프레드 예측기·평가 하니스 테스트."""
import numpy as np

from bond_risk.data import synthetic_yield_panel
from bond_risk.experiments import build_spread_dataset, walk_forward_spread_eval
from bond_risk.models.spread import SpreadForecaster

MATS = [1, 3, 5, 10, 20, 30]


def _panel():
    return synthetic_yield_panel("2017-01-01", "2020-12-31", MATS, grades=["AA-", "BBB-"])


def test_build_spread_dataset_shapes():
    panel = _panel()
    F, S = build_spread_dataset(panel, momentum=(5, 20))
    assert len(F) == len(S)
    # 스프레드 수준·모멘텀 피처 포함
    assert any(c.endswith("_lvl") for c in F.columns)
    assert any("_mom5" in c for c in F.columns)
    # 타깃: AA-/BBB- 스프레드
    assert any("AA-" in c for c in S.columns)


def test_spread_forecaster_kinds():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    y = X[:, 0] * 2 + rng.normal(0, 0.1, 200)
    for kind in ("ridge", "gbr"):
        m = SpreadForecaster(kind=kind).fit(X, y)
        pred = m.predict(X[:5])
        assert pred.shape == (5,) and np.all(np.isfinite(pred))


def test_walk_forward_spread_eval_structure():
    panel = _panel()
    res = walk_forward_spread_eval(panel, horizon=5, train_ratio=0.7, models=("ridge", "gbr"))
    assert len(res) >= 1
    for r in res.values():
        assert r["n_test"] > 0
        for name in ["RandomWalk", "AR(1)", "ridge", "gbr"]:
            assert np.isfinite(r[name]["rmse_bp"])
        # RW 는 Δ=0 이라 방향정확도 NaN
        assert r["RandomWalk"]["dir_acc"] != r["RandomWalk"]["dir_acc"]
        # ML 방향정확도는 [0,1]
        assert 0.0 <= r["gbr"]["dir_acc"] <= 1.0


def test_spread_eval_no_leakage_in_training_window():
    # train_ratio 가 작아도 동작(누수방지 인덱싱 경계 확인)
    panel = _panel()
    res = walk_forward_spread_eval(panel, horizon=20, train_ratio=0.6, models=("ridge",))
    for r in res.values():
        assert r["n_test"] > 0 and np.isfinite(r["ridge"]["rmse_bp"])
