"""风险和盈亏归因。只读：读模拟账户和本地日线数据，不联网，不改任何东西。

两张报告的内容照 Rob Carver 的 pysystemtrade 每天出的风险报告和盈亏报告来定
（pysystemtrade 的 docs/production.md，“Risk report”和“P&L report”两节）：
- 风险：整个组合的预期年化波动；每只标的的波动、仓位、占净值的风险；按类别汇总；相关系数。
- 盈亏：总盈亏；每只标的、每个类别的盈亏；按标的加起来和净值变动对不上的部分（残差）单列，
  残差不为零说明记账或数据有问题。

在这之上加了三样他的报告里没有、但只做多的小账户用得上的：
- 把今天的持仓放回过去每一天，看最差的一天、最差的一个月（历史模拟）。
- 账户自己的回撤，和回测里到过的最深回撤比。
- 三条线（预期波动、回撤、有没有用到保证金），过线了体检会标出来。线是我们自己定的，不是书里的。

预期波动的算法：每只标的的波动率用策略定仓位时用的同一个数（35 天指数加权），
相关系数用最近 CORR_DAYS 个交易日的日收益。组合波动 = sqrt(w' Σ w)。
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

from quant.paper import Market
from quant.strategy import ANNUAL_DAYS, Params

CORR_DAYS = 125  # 相关系数看最近多少个交易日（约半年）
MONTH_DAYS = 21  # “最差的一个月”按 21 个交易日算
WEEK_DAYS = 5
VOL_LIMIT = 1.5  # 预期波动超过目标的这么多倍就标出来
MIN_SIM_DAYS = 250  # 历史模拟至少要这么多天才出结果
EPS = 1e-12

# 历史上的几段大跌。2008：雷曼倒闭前一个交易日到标普 500 的低点；
# 2020、2022：标普 500 的收盘高点到收盘低点。
SCENARIOS = (
    ("2008 金融危机", "2008-09-12", "2009-03-09"),
    ("2020 疫情", "2020-02-19", "2020-03-23"),
    ("2022 股债一起跌", "2022-01-03", "2022-10-12"),
)

CLASS_NAMES = {
    "equity": "股票",
    "bond": "债券",
    "commodity": "商品",
    "real_estate": "房地产",
    "crypto": "加密货币",
}


def _num(x: float, digits: int = 6) -> float | None:
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else round(x, digits)


def fmt_pct(x: float, digits: int = 2) -> str:
    """百分数。四舍五入后是 0 的不带负号，免得出现“-0.00%”。"""
    text = f"{x * 100:.{digits}f}"
    return (text.lstrip("-") if float(text) == 0 else text) + "%"


def _cls(market: Market, ticker: str) -> str:
    c = market.universe.asset_class[ticker]
    return CLASS_NAMES.get(c, c)


# ---------- 风险 ----------


def weights(state: dict, market: Market, pending: bool = False) -> pd.Series:
    """每只标的占净值的比例，按账户记到的那天的收盘价。pending=True 时把清单上的单也算进去。"""
    day = pd.Timestamp(state["asof"])
    close = market.close.loc[day]
    out = {}
    for t in market.universe.tickers:
        held = state["shares"][t] + (state["pending"].get(t, 0) if pending else 0)
        out[t] = held * float(close[t]) / state["nav"]
    return pd.Series(out, dtype=float)


def correlation(
    market: Market, day: pd.Timestamp, days: int = CORR_DAYS
) -> pd.DataFrame:
    """最近 days 个交易日日收益的相关系数。历史不够的标的那一行一列是空值。"""
    returns = market.adj.loc[:day].pct_change(fill_method=None).tail(days)
    return returns.corr(min_periods=max(20, days // 2))


def covariance(market: Market, day: pd.Timestamp) -> pd.DataFrame:
    """年化协方差。算不出相关系数的按不相关处理，算不出波动率的按 0 处理。"""
    vol = market.ann_vol.loc[day].fillna(0.0)
    corr = correlation(market, day).fillna(0.0)
    for t in corr.columns:
        corr.loc[t, t] = 1.0
    return corr.mul(vol, axis=0).mul(vol, axis=1)


def book(w: pd.Series, cov: pd.DataFrame, target_vol: float) -> dict:
    """一组仓位的总仓位、预期年化波动，和每只标的占了组合风险的多少。"""
    wv = w.reindex(cov.index).fillna(0.0).to_numpy()
    sigma = cov.to_numpy() @ wv
    variance = float(wv @ sigma)
    vol = math.sqrt(max(variance, 0.0))
    share = wv * sigma / variance if variance > EPS else np.zeros_like(wv)
    return {
        "gross": float(np.abs(wv).sum()),
        "vol": vol,
        "vol_ratio": vol / target_vol,
        "share": pd.Series(share, index=cov.index),
    }


def simulate(w: pd.Series, market: Market, day: pd.Timestamp) -> pd.Series | None:
    """把这组仓位放回过去每一天（每天调回这个比例，现金不计息），得到一串日收益。

    只用持有的标的都有数据的那些天。没有持仓时返回 None。
    """
    held = [t for t in w.index if abs(w[t]) > EPS]
    if not held:
        return None
    returns = market.adj.loc[:day, held].pct_change(fill_method=None).dropna()
    return returns.mul(w[held], axis=1).sum(axis=1)


def sim_summary(sim: pd.Series | None) -> dict | None:
    if sim is None or len(sim) < MIN_SIM_DAYS:
        return None
    month = (1.0 + sim).rolling(MONTH_DAYS).apply(np.prod, raw=True) - 1.0
    worst_day = sim.idxmin()
    worst_month = month.idxmin()
    return {
        "start": str(sim.index[0].date()),
        "days": len(sim),
        "vol": _num(sim.std() * math.sqrt(ANNUAL_DAYS)),
        "worst_day": {"date": str(worst_day.date()), "ret": _num(sim.min())},
        "q01": _num(sim.quantile(0.01)),
        "q05": _num(sim.quantile(0.05)),
        "worst_month": {
            "end": str(worst_month.date()),
            "ret": _num(month.min()),
        },
    }


def scenarios(w: pd.Series, market: Market, day: pd.Timestamp) -> list[dict]:
    """今天的持仓放在历史上几段大跌里会怎样。那时候还没上市的标的列出来，那一段不算。"""
    held = [t for t in w.index if abs(w[t]) > EPS]
    out = []
    for name, start, end in SCENARIOS:
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        row: dict = {
            "name": name,
            "start": start,
            "end": end,
            "ret": None,
            "missing": [],
        }
        if held and b <= day:
            first = {t: market.adj[t].first_valid_index() for t in held}
            row["missing"] = [t for t in held if first[t] is None or first[t] >= a]
            if not row["missing"]:
                returns = market.adj[held].pct_change(fill_method=None).loc[a:b]
                path = returns.fillna(0.0).mul(w[held], axis=1).sum(axis=1)
                row["ret"] = _num((1.0 + path).prod() - 1.0)
        out.append(row)
    return out


def drawdown(state: dict, backtest_worst: float | None) -> dict:
    nav = pd.Series({h["date"]: h["nav"] for h in state["history"]}, dtype=float)
    peak = nav.cummax()
    dd = nav / peak - 1.0
    return {
        "now": _num(dd.iloc[-1]),
        "worst": _num(dd.min()),
        "worst_date": str(dd.idxmin()),
        "peak_nav": _num(peak.iloc[-1], 2),
        "peak_date": str(nav.idxmax()),
        "backtest_worst": None if backtest_worst is None else _num(backtest_worst),
    }


def flags(now: dict, dd: dict, cash: float, target_vol: float) -> list[dict]:
    """三条线。level 是 ok 或 warn。"""
    out = []
    limit = VOL_LIMIT * target_vol
    over = now["vol"] > limit
    out.append(
        {
            "key": "vol",
            "level": "warn" if over else "ok",
            "title": "预期波动" + ("过线" if over else "在线内"),
            "detail": f"现在年化 {fmt_pct(now['vol'], 1)}，目标 {fmt_pct(target_vol, 0)}，"
            f"线是目标的 {VOL_LIMIT:g} 倍（{fmt_pct(limit, 0)}）",
        }
    )
    worst = dd["backtest_worst"]
    if worst is None:
        out.append(
            {
                "key": "drawdown",
                "level": "ok",
                "title": "回撤",
                "detail": f"现在 {fmt_pct(dd['now'])}。没有回测可比",
            }
        )
    else:
        deep = dd["now"] < worst
        out.append(
            {
                "key": "drawdown",
                "level": "warn" if deep else "ok",
                "title": "回撤"
                + ("比回测里最深的还深" if deep else "在回测到过的范围内"),
                "detail": f"现在 {fmt_pct(dd['now'])}，回测里最深到过 {fmt_pct(worst, 1)}",
            }
        )
    borrowed = cash < 0
    out.append(
        {
            "key": "margin",
            "level": "warn" if borrowed else "ok",
            "title": "用到了保证金" if borrowed else "没有用保证金",
            "detail": f"总仓位 {fmt_pct(now['gross'], 1)}，现金 {cash:,.0f} 美元",
        }
    )
    return out


def risk_report(
    state: dict,
    market: Market,
    backtest_worst: float | None = None,
    params: Params | None = None,
) -> dict:
    params = params or Params()
    day = pd.Timestamp(state["asof"])
    tickers = market.universe.tickers
    cov = covariance(market, day).loc[tickers, tickers]
    corr = correlation(market, day).loc[tickers, tickers]
    vol = market.ann_vol.loc[day]

    w_now = weights(state, market)
    w_after = weights(state, market, pending=True)
    w_target = market.targets.weight.loc[day, tickers].fillna(0.0)
    has_orders = any(state["pending"].values())
    now = book(w_now, cov, params.target_vol)
    after = book(w_after, cov, params.target_vol)
    target = book(w_target, cov, params.target_vol)

    rows = []
    by_class: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for t in tickers:
        cls = _cls(market, t)
        row = {
            "ticker": t,
            "cls": cls,
            "shares": state["shares"][t],
            "w": _num(w_now[t]),
            "w_after": _num(w_after[t]),
            "w_target": _num(w_target[t]),
            "vol": _num(vol[t], 4),
            "alone": _num(abs(w_now[t]) * (vol[t] if vol[t] == vol[t] else 0.0)),
            "share": _num(now["share"][t]),
            "share_after": _num(after["share"][t]),
        }
        rows.append(row)
        for key, src in (("w", w_now), ("w_after", w_after), ("w_target", w_target)):
            by_class[cls][key] += float(src[t])
        by_class[cls]["share"] += float(now["share"][t])
        by_class[cls]["share_after"] += float(after["share"][t])

    sim = simulate(w_now, market, day)
    dd = drawdown(state, backtest_worst)

    def brief(b: dict) -> dict:
        return {k: _num(b[k]) for k in ("gross", "vol", "vol_ratio")}

    return {
        "asof": state["asof"],
        "target_vol": params.target_vol,
        "vol_limit": VOL_LIMIT,
        "vol_span": params.vol_span,
        "corr_days": CORR_DAYS,
        "has_orders": has_orders,
        "now": brief(now),
        "after": brief(after),
        "target": brief(target),
        # 一天的正常波动（一个标准差），美元
        "daily_move": _num(state["nav"] * now["vol"] / math.sqrt(ANNUAL_DAYS), 2),
        "rows": rows,
        "classes": [
            {"cls": c, **{k: _num(v) for k, v in vals.items()}}
            for c, vals in by_class.items()
        ],
        "corr": {
            "tickers": list(tickers),
            "matrix": [[_num(corr.loc[a, b], 3) for b in tickers] for a in tickers],
        },
        "sim": sim_summary(sim),
        "scenarios": scenarios(w_now, market, day),
        "drawdown": dd,
        "flags": flags(now, dd, state["cash"], params.target_vol),
        "summary": f"预期年化波动 {fmt_pct(now['vol'], 1)}，回撤 {fmt_pct(dd['now'])}",
    }


# ---------- 盈亏归因 ----------

PARTS = ("price", "dividends", "cost")


def attribution(state: dict, market: Market) -> dict:
    """把净值的每一分变动记到标的头上。

    每个交易日 d：某只标的的价格盈亏 = 前一天收盘后持有的份数 ×（d 日收盘价 − 前一天收盘价）。
    当天的成交按收盘价成交，所以当天不产生价格盈亏，只扣成本。
    净值变动 = 价格盈亏 + 分红 − 成本。三项按标的加起来，和净值实际变动的差就是残差。
    """
    hist = state["history"]
    tickers = market.universe.tickers
    dates = [h["date"] for h in hist]
    shares = dict.fromkeys(tickers, 0)
    basis = dict.fromkeys(
        tickers, 0.0
    )  # 现有持仓的买入成本（平均成本法，不含交易成本）
    realized = dict.fromkeys(tickers, 0.0)
    daily = {t: {p: [0.0] * len(hist) for p in PARTS} for t in tickers}
    traded = 0.0
    n_fills = 0

    for i in range(1, len(hist)):
        d, prev = pd.Timestamp(dates[i]), pd.Timestamp(dates[i - 1])
        move = market.close.loc[d] - market.close.loc[prev]
        for t in tickers:
            if shares[t]:
                daily[t]["price"][i] = shares[t] * float(move[t])
        for t, amount in hist[i]["dividends"].items():
            daily[t]["dividends"][i] = float(amount)
        for f in hist[i]["fills"]:
            t, qty, price = f["ticker"], f["shares"], f["price"]
            daily[t]["cost"][i] -= f["cost"]
            traded += abs(f["amount"])
            n_fills += 1
            if qty > 0:
                basis[t] += qty * price
            elif shares[t] > 0:
                avg = basis[t] / shares[t]
                realized[t] += (price - avg) * -qty
                basis[t] -= avg * -qty
            shares[t] += qty

    n = len(hist)
    month = dates[-1][:7]
    windows = [
        ("day", f"最近一天（{dates[-1][5:]}）", max(n - 1, 1)),
        ("week", f"近 {WEEK_DAYS} 个交易日", max(n - WEEK_DAYS, 1)),
        ("month", "本月", next(i for i, d in enumerate(dates) if d[:7] == month) or 1),
        ("all", f"起始以来（{dates[0]}）", 1),
    ]

    def total(t: str, first: int, parts: tuple[str, ...] = PARTS) -> float:
        return sum(sum(daily[t][p][first:]) for p in parts)

    last_close = market.close.loc[pd.Timestamp(dates[-1])]
    rows = []
    by_class: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for t in tickers:
        cls = _cls(market, t)
        by = {key: total(t, first) for key, _, first in windows}
        for key, value in by.items():
            by_class[cls][key] += value
        touched = shares[t] or any(any(daily[t][p]) for p in PARTS)
        if not touched:
            continue
        held = shares[t]
        rows.append(
            {
                "ticker": t,
                "cls": cls,
                "shares": held,
                "avg_cost": _num(basis[t] / held, 4) if held else None,
                "close": _num(last_close[t], 4),
                "unrealized": _num(held * float(last_close[t]) - basis[t], 2),
                "realized": _num(realized[t], 2),
                "price": _num(total(t, 1, ("price",)), 2),
                "dividends": _num(total(t, 1, ("dividends",)), 2),
                "cost": _num(total(t, 1, ("cost",)), 2),
                "by": {k: _num(v, 2) for k, v in by.items()},
            }
        )

    out_windows = []
    for key, label, first in windows:
        base = hist[first - 1]["nav"]
        parts = {p: sum(sum(daily[t][p][first:]) for t in tickers) for p in PARTS}
        change = hist[-1]["nav"] - base
        out_windows.append(
            {
                "key": key,
                "label": label,
                "base": _num(base, 2),
                "change": _num(change, 2),
                **{p: _num(v, 2) for p, v in parts.items()},
                "residual": _num(change - sum(parts.values()), 4),
            }
        )

    navs = [h["nav"] for h in hist]
    classes = list(by_class)
    return {
        "days": n - 1,
        "windows": out_windows,
        "rows": rows,
        "idle": len(tickers) - len(rows),
        "classes": [
            {"cls": c, "by": {k: _num(v, 2) for k, v in by_class[c].items()}}
            for c in classes
        ],
        "daily": {
            "dates": dates[1:],
            "total": [_num(navs[i] - navs[i - 1], 2) for i in range(1, n)],
            "classes": {
                c: [
                    _num(
                        sum(
                            sum(daily[t][p][i] for p in PARTS)
                            for t in tickers
                            if _cls(market, t) == c
                        ),
                        2,
                    )
                    for i in range(1, n)
                ]
                for c in classes
            },
        },
        "costs": {
            "total": _num(sum(h["cost"] for h in hist), 2),
            "traded": _num(traded, 2),
            "fills": n_fills,
            "turnover": _num(traded / (sum(navs) / n)),
            "bps": state["cost_bps"],
        },
        # 重放成交得到的份数要和账户里记的一样，不一样说明成交记录不全
        "shares_ok": all(shares[t] == state["shares"][t] for t in tickers),
    }
