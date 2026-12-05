import numpy as np
import pandas as pd
import pytest

from quant.backtest import run
from quant.rotation import (
    HOLD_BAND,
    RotationParams,
    add_cash_interest,
    rotation_targets,
    signal_dates,
)
from quant.strategy import Targets


def make_prices(n_days: int = 900, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    cols = ["A", "B", "C", "D", "E"]
    drift = np.array([0.0006, 0.0002, -0.0003, 0.0004, 0.0001])
    vols = np.array([0.012, 0.004, 0.015, 0.02, 0.009])
    rets = rng.normal(drift, vols, size=(n_days, 5))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=cols)


def tamper(prices: pd.DataFrame, cut: int) -> pd.DataFrame:
    """cut 之后每只标的乘不同的倍数，这样后面的排名和均线过滤都会变。"""
    out = prices.copy()
    out.iloc[cut + 1 :] = out.iloc[cut + 1 :] * np.array([3.0, 0.4, 2.0, 0.3, 1.5])
    return out


PARAMS = RotationParams(top_n=2)


def test_rotation_targets_do_not_use_future_prices():
    """把某天之后的价格全部改掉，这天及之前的目标仓位不能变。"""
    prices = make_prices()
    cut = 700
    a = rotation_targets(prices, PARAMS)
    b = rotation_targets(tamper(prices, cut), PARAMS)
    pd.testing.assert_frame_equal(a.weight.iloc[: cut + 1], b.weight.iloc[: cut + 1])
    pd.testing.assert_frame_equal(a.band.iloc[: cut + 1], b.band.iloc[: cut + 1])
    pd.testing.assert_frame_equal(
        a.forecast.iloc[: cut + 1], b.forecast.iloc[: cut + 1]
    )
    # 确认篡改确实改到了后面的结果，否则这个测试什么也没测
    assert not a.weight.iloc[cut + 1 :].equals(b.weight.iloc[cut + 1 :])


def test_rotation_returns_do_not_use_future_prices():
    """改掉 k 日之后的价格，k 日及之前的收益和仓位不能变。"""
    prices = make_prices()
    cut = 650
    tampered = tamper(prices, cut)
    a = run(prices, rotation_targets(prices, PARAMS), cost_bps=5.0)
    b = run(tampered, rotation_targets(tampered, PARAMS), cost_bps=5.0)
    pd.testing.assert_series_equal(a.returns.iloc[: cut + 1], b.returns.iloc[: cut + 1])
    pd.testing.assert_frame_equal(a.weights.iloc[: cut + 1], b.weights.iloc[: cut + 1])
    assert not a.returns.iloc[cut + 1 :].equals(b.returns.iloc[cut + 1 :])


def test_signal_dates_are_month_ends_and_skip_unfinished_month():
    idx = pd.bdate_range("2020-01-01", "2020-03-17")
    dates = signal_dates(idx)
    assert list(dates) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")]
    # 提前 2 个交易日
    shifted = signal_dates(idx, offset_days=2)
    assert list(shifted) == [pd.Timestamp("2020-01-29"), pd.Timestamp("2020-02-26")]


def test_trades_only_on_the_day_after_a_signal_date():
    prices = make_prices()
    targets = rotation_targets(prices, PARAMS)
    result = run(prices, targets, cost_bps=0.0)
    trade_days = result.turnover[result.turnover > 1e-12].index
    allowed = prices.index[prices.index.get_indexer(signal_dates(prices.index)) + 1]
    assert len(trade_days) > 0
    assert set(trade_days) <= set(allowed)
    # 非信号日的缓冲带足够宽，不会触发交易
    non_signal = targets.band.index.difference(signal_dates(prices.index))
    assert (targets.band.loc[non_signal] == HOLD_BAND).all().all()


def test_picks_strongest_and_applies_trend_filter():
    """A 一直涨，B、D 一直跌，C 先涨后跌（动量仍排前二，但跌破 10 个月均线）。"""
    idx = pd.bdate_range("2018-01-01", periods=500)
    t = np.arange(500)
    a = 100 * 1.002**t
    b = 100 * 0.999**t
    c = np.where(t < 430, 100 * 1.004**t, 100 * 1.004**430 * 0.993 ** (t - 430))
    d = 100 * 0.9995**t
    prices = pd.DataFrame({"A": a, "B": b, "C": c, "D": d}, index=idx)
    targets = rotation_targets(prices, RotationParams(top_n=2))
    dates = signal_dates(idx)

    early = targets.weight.loc[dates[14]]  # 历史够 12 个月之后、C 大跌之前
    assert early["A"] == pytest.approx(0.5)
    assert early["C"] == pytest.approx(0.5)
    assert early["B"] == 0.0 and early["D"] == 0.0

    last = targets.weight.loc[dates[-1]]
    # C 的 12 个月收益仍然很高，所以还在前二，但已跌破均线：这一份留作现金，不递补给第三名
    assert targets.forecast.loc[dates[-1]].rank(ascending=False)["C"] <= 2
    assert last["C"] == 0.0
    assert last["A"] == pytest.approx(0.5)
    assert last.sum() == pytest.approx(0.5)


def test_no_position_before_twelve_months_of_history():
    prices = make_prices()
    targets = rotation_targets(prices, PARAMS)
    dates = signal_dates(prices.index)
    assert targets.weight.loc[: dates[11]].sum().sum() == 0.0
    assert targets.weight.loc[dates[12] :].sum().sum() > 0.0


def test_start_day_builds_position_from_latest_signal():
    prices = make_prices()
    dates = signal_dates(prices.index)
    start = prices.index[prices.index.get_loc(dates[20]) + 8]  # 月中开始
    targets = rotation_targets(prices, PARAMS, start=start)
    result = run(prices, targets, cost_bps=0.0, start=start)
    np.testing.assert_allclose(
        result.weights.iloc[0].to_numpy(), targets.weight.loc[dates[20]].to_numpy()
    )


def test_cash_interest_only_on_idle_cash():
    idx = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.DataFrame({"A": [100.0] * 4}, index=idx)
    weight = pd.DataFrame({"A": [0.25] * 4}, index=idx)
    targets = Targets(weight=weight, band=weight * 0.0, forecast=weight)
    result = run(prices, targets, cost_bps=0.0)
    rf = pd.Series(0.0004, index=idx)
    out = add_cash_interest(result, rf)
    # 第 0 天全是现金；第 1 天收盘才买到 25%，所以第 1 天仍按全现金计息；之后 75% 现金
    np.testing.assert_allclose(out.to_numpy(), [0.0004, 0.0004, 0.0003, 0.0003])
