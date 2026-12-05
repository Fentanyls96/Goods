import numpy as np
import pandas as pd
import pytest

from quant.backtest import apply_buffer, run, static_mix
from quant.data import Universe
from quant.strategy import Params, Targets, risk_weights, target_weights


def make_prices(n_days: int = 900, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    cols = ["A", "B", "C", "D"]
    drift = np.array([0.0006, 0.0002, -0.0003, 0.0004])
    vols = np.array([0.012, 0.004, 0.015, 0.02])
    rets = rng.normal(drift, vols, size=(n_days, 4))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=cols)


UNIVERSE = Universe(
    name="test",
    description="",
    asset_class={"A": "equity", "B": "bond", "C": "equity", "D": "commodity"},
    risk_weight={"A": 1 / 6, "C": 1 / 6, "B": 1 / 3, "D": 1 / 3},
    class_weight={"equity": 1 / 3, "bond": 1 / 3, "commodity": 1 / 3},
)


def test_targets_do_not_use_future_prices():
    """把某天之后的价格全部改掉，这天及之前的目标仓位不能变。"""
    prices = make_prices()
    cut = 700
    tampered = prices.copy()
    tampered.iloc[cut + 1 :] = tampered.iloc[cut + 1 :] * 3.0

    a = target_weights(prices, UNIVERSE, Params())
    b = target_weights(tampered, UNIVERSE, Params())
    pd.testing.assert_frame_equal(a.weight.iloc[: cut + 1], b.weight.iloc[: cut + 1])
    pd.testing.assert_frame_equal(a.band.iloc[: cut + 1], b.band.iloc[: cut + 1])
    # 确认篡改确实改到了后面的结果，否则这个测试什么也没测
    assert not a.weight.iloc[cut + 1 :].equals(b.weight.iloc[cut + 1 :])


def test_backtest_trades_one_day_after_signal():
    """t 日成交后的仓位等于 t-1 日算出的目标（不设缓冲带时）。"""
    prices = make_prices()
    targets = target_weights(prices, UNIVERSE, Params(buffer=0.0))
    result = run(prices, targets, cost_bps=0.0)
    expected = targets.weight.shift(1).fillna(0.0)
    np.testing.assert_allclose(
        result.weights.to_numpy(), expected.to_numpy(), atol=1e-12
    )


def test_backtest_returns_do_not_use_future_prices():
    """改掉 k 日之后的价格，k 日及之前的收益不能变。"""
    prices = make_prices()
    cut = 650
    tampered = prices.copy()
    tampered.iloc[cut + 1 :] = tampered.iloc[cut + 1 :] * 0.5
    a = run(prices, target_weights(prices, UNIVERSE, Params()), cost_bps=5.0)
    b = run(tampered, target_weights(tampered, UNIVERSE, Params()), cost_bps=5.0)
    pd.testing.assert_series_equal(a.returns.iloc[: cut + 1], b.returns.iloc[: cut + 1])


def test_cost_is_charged_on_traded_notional():
    idx = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"A": [100.0, 100.0, 110.0, 110.0, 110.0]}, index=idx)
    weight = pd.DataFrame({"A": [1.0] * 5}, index=idx)
    targets = Targets(weight=weight, band=weight * 0.0, forecast=weight * 10.0)
    result = run(prices, targets, cost_bps=10.0)
    # 第 0 天没有目标（延迟一天），第 1 天从 0 买到 100%，成本 10 个基点
    assert result.turnover.iloc[0] == 0.0
    assert result.turnover.iloc[1] == pytest.approx(1.0)
    assert result.returns.iloc[1] == pytest.approx(-0.001)
    # 第 2 天满仓吃到 10% 涨幅，仓位仍是 100%，不再交易
    assert result.returns.iloc[2] == pytest.approx(0.10)
    assert result.turnover.iloc[2:].sum() == pytest.approx(0.0)
    # 同一条仓位路径下，毛收益不含成本
    assert result.gross_returns.iloc[1] == pytest.approx(0.0)


def test_buffer_holds_inside_band_and_trades_to_edge_outside():
    current = np.array([0.10, 0.10, 0.30])
    target = np.array([0.11, 0.20, 0.20])
    band = np.array([0.02, 0.02, 0.02])
    out = apply_buffer(current, target, band)
    np.testing.assert_allclose(out, [0.10, 0.18, 0.22])


def test_risk_weights_renormalize_over_available_assets():
    idx = pd.bdate_range("2020-01-01", periods=2)
    available = pd.DataFrame(
        {"A": [True, True], "B": [True, False], "C": [True, False], "D": [True, True]},
        index=idx,
    )
    rw = risk_weights(available, UNIVERSE)
    np.testing.assert_allclose(rw.sum(axis=1).to_numpy(), [1.0, 1.0])
    # 全部可交易：三类各 1/3，股票类两只平分
    np.testing.assert_allclose(rw.iloc[0].to_numpy(), [1 / 6, 1 / 3, 1 / 6, 1 / 3])
    # 债券类没有可交易标的：剩下两类各 1/2，股票类只剩 A
    np.testing.assert_allclose(rw.iloc[1].to_numpy(), [0.5, 0.0, 0.0, 0.5])


def test_long_only_and_gross_cap():
    prices = make_prices()
    targets = target_weights(prices, UNIVERSE, Params(max_gross=1.0))
    assert (targets.weight >= 0).all().all()
    assert targets.weight.sum(axis=1).max() <= 1.0 + 1e-12


def test_static_mix_single_asset_matches_asset_return():
    prices = make_prices()[["A"]]
    out = static_mix(prices, {"A": 1.0}, prices.index[0])
    expected = prices["A"].pct_change().fillna(0.0)
    np.testing.assert_allclose(out.to_numpy(), expected.to_numpy(), atol=1e-12)
