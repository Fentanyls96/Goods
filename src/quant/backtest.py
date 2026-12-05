"""日频回测。

时间线（防止用到未来数据）：
- t-1 日收盘后算出目标仓位（只用 t-1 日及之前的价格）。
- t 日收盘成交，成交价按 t 日收盘价，另扣成本。
- t+1 日起按新仓位吃涨跌。

成本：按成交金额的固定比例（基点）扣，含佣金和滑点。现金不计利息。

最小成交金额（min_trade，美元）：券商的佣金有每笔最低收费，单子太小不划算
（见 reports/碎单结论.md）。要调的金额不到 min_trade 就不调。
“要不要调”在 t-1 日收盘后按那天的仓位和净值定，和目标仓位是同一个时刻，
t 日收盘照做；这样和模拟账户头一天定单、第二天成交是一个节奏，对账才对得上。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.strategy import Targets


@dataclass(frozen=True)
class Result:
    returns: pd.Series  # 扣成本后的日收益
    gross_returns: pd.Series  # 没扣成本的日收益（同一条仓位路径）
    weights: pd.DataFrame  # 每天收盘成交后的仓位
    turnover: pd.Series  # 每天成交金额占净值的比例（单边）
    cost: pd.Series  # 每天成本占净值的比例


def apply_buffer(
    current: np.ndarray, target: np.ndarray, band: np.ndarray
) -> np.ndarray:
    """现有仓位落在 [目标-带宽, 目标+带宽] 内不动；在外面就交易到最近的边界。"""
    return np.clip(current, target - band, target + band)


def run(
    prices: pd.DataFrame,
    targets: Targets,
    cost_bps: float,
    start: pd.Timestamp | None = None,
    lag: int = 1,
    min_trade: float = 0.0,
    capital: float = 0.0,
) -> Result:
    """min_trade 大于 0 时要给 capital（起始金额，美元），用来把仓位比例换算成金额。"""
    asset_ret = prices.pct_change(fill_method=None).fillna(0.0)
    # 延迟成交：t 日成交用的是 t-lag 日算出来的目标。lag 至少为 1，否则就用到了当天收盘价。
    if lag < 1:
        raise ValueError("lag 必须 >= 1")
    exec_target = targets.weight.shift(lag).fillna(0.0)
    exec_band = targets.band.shift(lag).fillna(0.0)
    if start is not None:
        asset_ret = asset_ret.loc[start:]
        exec_target = exec_target.loc[start:]
        exec_band = exec_band.loc[start:]

    r = asset_ret.to_numpy()
    tgt = exec_target.to_numpy()
    band = exec_band.to_numpy()
    n_days, n_assets = r.shape
    rate = cost_bps / 1e4
    floor = min_trade > 0
    if floor and capital <= 0:
        raise ValueError("用最小成交金额时要给起始金额 capital")

    w = np.zeros(n_assets)
    weights = np.zeros((n_days, n_assets))
    gross = np.zeros(n_days)
    net = np.zeros(n_days)
    turnover = np.zeros(n_days)
    cost = np.zeros(n_days)
    nav = capital
    # 哪些标的明天可以调：要调的金额够 min_trade 的。第一天按空仓起步算。
    allowed = np.ones(n_assets, dtype=bool)
    if floor and n_days:
        allowed = np.abs(apply_buffer(w, tgt[0], band[0]) - w) * nav >= min_trade

    for i in range(n_days):
        # 1) 持有昨天收盘后的仓位，吃今天的涨跌
        day = float(w @ r[i])
        gross[i] = day
        # 仓位随价格漂移
        w = w * (1.0 + r[i]) / (1.0 + day)
        # 2) 今天收盘按昨天算好的目标调仓
        new_w = apply_buffer(w, tgt[i], band[i])
        if floor:
            new_w = np.where(allowed, new_w, w)
        traded = float(np.abs(new_w - w).sum())
        turnover[i] = traded
        cost[i] = traded * rate
        net[i] = (1.0 + day) * (1.0 - cost[i]) - 1.0
        w = new_w
        weights[i] = w
        if floor and i + 1 < n_days:
            # 今天收盘后定明天调哪些：用今天的仓位、今天的净值、明天要用的目标
            nav *= 1.0 + net[i]
            gap = np.abs(apply_buffer(w, tgt[i + 1], band[i + 1]) - w)
            allowed = gap * nav >= min_trade

    idx = asset_ret.index
    return Result(
        returns=pd.Series(net, index=idx, name="net"),
        gross_returns=pd.Series(gross, index=idx, name="gross"),
        weights=pd.DataFrame(weights, index=idx, columns=prices.columns),
        turnover=pd.Series(turnover, index=idx, name="turnover"),
        cost=pd.Series(cost, index=idx, name="cost"),
    )


def static_mix(
    prices: pd.DataFrame, weights: dict[str, float], start: pd.Timestamp
) -> pd.Series:
    """对照组：固定比例持有，每月最后一个交易日调回原比例，不扣成本。"""
    ret = prices[list(weights)].pct_change(fill_method=None).fillna(0.0).loc[start:]
    target = np.array([weights[t] for t in ret.columns])
    w = target.copy()
    out = np.zeros(len(ret))
    months = ret.index.to_period("M")
    r = ret.to_numpy()
    for i in range(len(ret)):
        day = float(w @ r[i])
        out[i] = day
        w = w * (1.0 + r[i]) / (1.0 + day)
        if i + 1 == len(ret) or months[i + 1] != months[i]:
            w = target.copy()
    return pd.Series(out, index=ret.index)
