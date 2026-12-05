"""业绩指标。输入都是日收益序列。"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def equity(returns: pd.Series) -> pd.Series:
    return (1.0 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    eq = equity(returns)
    return eq / eq.cummax() - 1.0


def yearly(returns: pd.Series) -> pd.Series:
    out = (1.0 + returns).groupby(returns.index.year).prod() - 1.0
    out.index.name = "year"
    return out


def summarize(returns: pd.Series, rf: pd.Series) -> dict[str, float]:
    """rf 是无风险日收益，和 returns 同索引。夏普按超额收益算。"""
    n = len(returns)
    years = n / TRADING_DAYS
    eq = equity(returns)
    excess = returns - rf.reindex(returns.index).fillna(0.0)
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    dd = drawdown(returns)
    underwater = (dd < 0).astype(int)
    # 最长连续水下天数
    longest = (
        int(underwater.groupby((underwater == 0).cumsum()).sum().max()) if n else 0
    )
    by_year = yearly(returns)
    cagr = eq.iloc[-1] ** (1.0 / years) - 1.0
    max_dd = float(dd.min())
    return {
        "cagr": float(cagr),
        "vol": float(vol),
        "sharpe": float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS))
        if excess.std() > 0
        else float("nan"),
        "max_drawdown": max_dd,
        "calmar": float(cagr / abs(max_dd)) if max_dd < 0 else float("nan"),
        "longest_underwater_days": longest,
        "worst_year": float(by_year.min()),
        "best_year": float(by_year.max()),
        "positive_years": float((by_year > 0).mean()),
    }
