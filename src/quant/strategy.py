"""信号和目标仓位。

做法照 Rob Carver《Systematic Trading》的框架，参数全部用书里公开的值，没有在我们的数据上调过：
- 趋势信号：三组指数均线交叉（EWMAC 16/64、32/128、64/256），除以价格波动后乘固定系数，
  让信号的平均绝对值在 10 左右，上限 20。
- 只做多：信号小于 0 时空仓。
- 仓位：风险预算 × 目标波动率 / 该标的自身波动率 × 信号/10。
- 缓冲带：目标仓位和现有仓位差得不多就不动，减少换手。

本文件里任何一行在 t 日的输出只用到 t 日及之前的价格。延迟一天成交在 backtest.py 里做。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from quant.data import Universe

# Carver《Systematic Trading》附录 B 给的系数。
EWMAC_SCALARS: dict[tuple[int, int], float] = {
    (16, 64): 3.75,
    (32, 128): 2.65,
    (64, 256): 1.87,
}
ANNUAL_DAYS = 256  # Carver 的年化口径


@dataclass(frozen=True)
class Params:
    target_vol: float = 0.10  # 组合目标年化波动率
    idm: float = 1.5  # 分散化乘数：标的之间不完全相关，各自按预算算出来的仓位合起来波动偏低，乘它补回来
    max_gross: float = 1.0  # 总仓位上限，1.0 即不加杠杆
    buffer: float = 0.10  # 缓冲带宽度，占“信号为 10 时的仓位”的比例
    vol_span: int = 35  # 波动率的指数加权窗口（天）
    forecast_cap: float = 20.0
    long_only: bool = True
    # False 时信号恒为 10，只按波动率定仓，用来对照趋势信号有没有贡献
    use_trend: bool = True
    # 用哪几组均线。默认三组都用；稳健性检查时会单独用其中一组。
    speeds: tuple[tuple[int, int], ...] = ((16, 64), (32, 128), (64, 256))
    # 出信号后隔几个交易日成交。1 = 第二天收盘成交。
    exec_lag: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


def daily_vol(prices: pd.DataFrame, span: int) -> pd.DataFrame:
    """日收益率的指数加权标准差。"""
    returns = prices.pct_change(fill_method=None)
    return returns.ewm(span=span, min_periods=span).std()


def trend_forecast(
    prices: pd.DataFrame,
    vol: pd.DataFrame,
    cap: float,
    speeds: tuple[tuple[int, int], ...] = tuple(EWMAC_SCALARS),
) -> pd.DataFrame:
    """几组 EWMAC 的平均，范围 [-cap, cap]。

    历史不足 256 天（最慢那组的窗口）时为空值；不管用哪几组都按 256 天算，
    这样换均线组合时每只标的开始交易的日子不变，结果可比。
    """
    price_vol = prices * vol  # 以价格为单位的日波动
    parts = []
    for fast, slow in speeds:
        scalar = EWMAC_SCALARS[(fast, slow)]
        raw = (
            prices.ewm(span=fast, min_periods=fast).mean()
            - prices.ewm(span=slow, min_periods=slow).mean()
        )
        parts.append((raw / price_vol * scalar).clip(-cap, cap))
    combined = sum(parts) / len(parts)
    slowest = max(slow for _, slow in EWMAC_SCALARS)
    enough_history = (
        prices.notna().rolling(slowest, min_periods=slowest).sum() >= slowest
    )
    return combined.where(enough_history)


def risk_weights(available: pd.DataFrame, universe: Universe) -> pd.DataFrame:
    """按日算风险预算：只在当天可交易的标的之间分。

    类别权重在有可交易标的的类别之间按原比例重新归一，类别内部平分。
    """
    out = pd.DataFrame(0.0, index=available.index, columns=available.columns)
    classes = sorted(set(universe.asset_class.values()))
    members = {
        c: [t for t in available.columns if universe.asset_class[t] == c]
        for c in classes
    }
    n_in_class = pd.DataFrame({c: available[members[c]].sum(axis=1) for c in classes})
    class_w = pd.DataFrame(
        {c: universe.class_weight[c] * (n_in_class[c] > 0) for c in classes}
    )
    total = class_w.sum(axis=1).replace(0.0, np.nan)
    class_w = class_w.div(total, axis=0).fillna(0.0)
    for c in classes:
        per_asset = (class_w[c] / n_in_class[c].replace(0, np.nan)).fillna(0.0)
        for t in members[c]:
            out[t] = per_asset * available[t]
    return out


@dataclass(frozen=True)
class Targets:
    weight: pd.DataFrame  # 目标仓位（占净值比例），t 行只用到 t 日及之前的数据
    band: pd.DataFrame  # 缓冲带半宽
    forecast: pd.DataFrame


def target_weights(prices: pd.DataFrame, universe: Universe, params: Params) -> Targets:
    vol = daily_vol(prices, params.vol_span)
    ann_vol = vol * np.sqrt(ANNUAL_DAYS)

    forecast = trend_forecast(prices, vol, params.forecast_cap, params.speeds)
    available = forecast.notna() & ann_vol.notna() & (ann_vol > 0)
    if not params.use_trend:
        forecast = forecast.where(forecast.isna(), 10.0)
    if params.long_only:
        forecast = forecast.clip(lower=0.0)

    rw = risk_weights(available, universe)
    # 信号为 10 时的仓位
    unit = (rw * params.idm * params.target_vol / ann_vol).where(available, 0.0)
    weight = unit * (forecast.fillna(0.0) / 10.0)

    # 总仓位超过上限时等比例缩小
    gross = weight.abs().sum(axis=1)
    scale = (params.max_gross / gross).clip(upper=1.0).fillna(1.0)
    weight = weight.mul(scale, axis=0)
    band = unit.mul(scale, axis=0) * params.buffer
    return Targets(weight=weight, band=band, forecast=forecast)
