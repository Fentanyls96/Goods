"""月度横截面动量轮动：每月持有近期表现最强的几只，跌破长期均线的那份换成现金。

规则照 Faber《A Quantitative Approach to Tactical Asset Allocation》2013 年更新版里的
“GTAA Aggressive”，参数全部用原文公开的值，没有在我们的数据上调过：
- 每月最后一个交易日，按 1、3、6、12 个月总收益的平均值给标的排名。
- 取前 N 名（原文是 13 只里取前 6，另报了取前 3），每只占 1/N。
- 入选的标的只有在月末价格高于自己的 10 个月均线时才持有，否则那一份放现金。
- 一个月只看一次，月中的涨跌不管。

本文件里 t 日的输出只用到 t 日及之前的价格。延迟一天成交在 backtest.py 里做。
“某天是不是当月最后一个交易日”用的是交易日历，不是价格；日历是事先公布的。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from quant.backtest import Result
from quant.strategy import Targets

# 非调仓日的缓冲带。带宽远大于任何仓位，apply_buffer 就原样返回现有仓位，等于不交易。
HOLD_BAND = 10.0


@dataclass(frozen=True)
class RotationParams:
    top_n: int = 3  # 持有前几名。原文报了 6 和 3
    lookbacks: tuple[int, ...] = (1, 3, 6, 12)  # 动量回看期，单位：月
    sma_months: int = 10  # 趋势过滤用的均线长度，单位：月
    # 信号日比月末提前几个交易日。0 = 原文的月末。只在稳健性检查里改，看结果是否依赖调仓日。
    offset_days: int = 0
    exec_lag: int = 1  # 出信号后隔几个交易日成交
    # True 时空着的现金按 13 周国债利率计息（原文的口径）；False 是本项目沿用的口径，现金不计息
    cash_interest: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def signal_dates(index: pd.DatetimeIndex, offset_days: int = 0) -> pd.DatetimeIndex:
    """每月的信号日：当月最后一个交易日，再往前挪 offset_days 个交易日。

    最后一个月如果还没走完（后面没有下个月的日期），不算。
    """
    months = index.to_period("M")
    pos = np.flatnonzero(months[1:] != months[:-1]) - offset_days
    return index[pos[pos >= 0]]


def momentum_score(monthly: pd.DataFrame, lookbacks: tuple[int, ...]) -> pd.DataFrame:
    """几个回看期总收益的简单平均。任何一个回看期缺数据就是空值。"""
    parts = [monthly / monthly.shift(k) - 1.0 for k in lookbacks]
    return sum(parts) / len(parts)


def rotation_targets(
    prices: pd.DataFrame,
    params: RotationParams,
    start: pd.Timestamp | None = None,
) -> Targets:
    """目标仓位。prices 用含分红的复权价，和原文的“总收益序列”一致。

    只在信号日调仓，其余日子仓位随价格漂移。给了 start 的话，回测第一天按最近一次
    信号建仓，不用等到下个月末。
    """
    dates = signal_dates(prices.index, params.offset_days)
    monthly = prices.loc[dates]

    score = momentum_score(monthly, params.lookbacks)
    sma = monthly.rolling(params.sma_months, min_periods=params.sma_months).mean()
    above = monthly > sma

    # 名次 1 是最强。分数为空（历史不够）的标的没有名次，不会入选。
    rank = score.rank(axis=1, ascending=False, method="first")
    picked = rank <= params.top_n
    monthly_weight = (picked & above).astype(float) / params.top_n

    weight = monthly_weight.reindex(prices.index).ffill().fillna(0.0)
    band = pd.DataFrame(HOLD_BAND, index=prices.index, columns=prices.columns)
    band.loc[dates] = 0.0
    if start is not None:
        first = prices.index.get_loc(start) - params.exec_lag
        if first >= 0:
            band.iloc[first] = 0.0
    forecast = score.reindex(prices.index).ffill()
    return Targets(weight=weight, band=band, forecast=forecast)


def add_cash_interest(result: Result, rf: pd.Series) -> pd.Series:
    """空着的现金按无风险利率计息后的日收益。昨天收盘后的现金比例吃今天的利息。"""
    cash = (1.0 - result.weights.sum(axis=1)).shift(1).fillna(1.0)
    return result.returns + cash * rf.reindex(result.returns.index).fillna(0.0)
