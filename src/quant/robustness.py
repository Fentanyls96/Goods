"""稳健性检查：基线的结论换个条件还成不成立。

查五件事：
1. 换设定：单用一组均线、换波动率窗口、换缓冲带、晚一天成交、成本再翻倍、去掉一类资产。
2. 分段：把 19 年切成三段，每段单独看。
3. 持有三年：任意一天买入持有三年，亏钱的比例和最差结果。
4. 运气：夏普的误差范围；用分块重抽样看“趋势让回撤变小”是不是偶然。
5. 数据：拿纳斯达克官网的收盘价核对 Yahoo 的收盘价。

每换一种设定跑一次都记进 trials.jsonl。
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd

from quant import stats
from quant.backtest import run, static_mix
from quant.data import (
    DATA_DIR,
    Universe,
    load_prices,
    load_risk_free,
    load_universe,
)
from quant.report import REPORTS, log_trial, pct, start_date, table
from quant.strategy import Params, target_weights

COST = 5.0
PERIODS = [("2007-05", "2012-12"), ("2013-01", "2019-12"), ("2020-01", "2026-11")]


def drop_class(universe: Universe, cls: str) -> Universe:
    """去掉一类资产，剩下的类别按原比例重新分预算。"""
    keep = {t: c for t, c in universe.asset_class.items() if c != cls}
    class_weight = {c: w for c, w in universe.class_weight.items() if c != cls}
    total = sum(class_weight.values())
    class_weight = {c: w / total for c, w in class_weight.items()}
    count = {c: sum(1 for v in keep.values() if v == c) for c in class_weight}
    risk_weight = {t: class_weight[c] / count[c] for t, c in keep.items()}
    return Universe(
        f"{universe.name}-去掉{cls}",
        universe.description,
        keep,
        risk_weight,
        class_weight,
    )


def one(
    prices: pd.DataFrame,
    universe: Universe,
    params: Params,
    cost: float,
    start: pd.Timestamp,
    rf: pd.Series,
    label: str,
):
    tickers = universe.tickers
    targets = target_weights(prices[tickers], universe, params)
    result = run(prices[tickers], targets, cost, start, lag=params.exec_lag)
    metrics = stats.summarize(result.returns, rf)
    log_trial(universe, label, params, cost, result.returns, metrics)
    years = len(result.returns) / stats.TRADING_DAYS
    metrics["annual_turnover"] = float(result.turnover.sum() / years)
    return result, metrics


def row(name: str, m: dict[str, float]) -> list[str]:
    return [
        name,
        pct(m["cagr"]),
        pct(m["vol"]),
        f"{m['sharpe']:.2f}",
        pct(m["max_drawdown"]),
        pct(m["worst_year"]),
        f"{m['annual_turnover']:.1f}" if "annual_turnover" in m else "",
    ]


HEADER = ["", "年化收益", "年化波动", "夏普", "最大回撤", "最差年份", "年换手"]


def sharpe_of(x: np.ndarray) -> float:
    return float(x.mean() / x.std(ddof=1) * np.sqrt(stats.TRADING_DAYS))


def max_dd_of(x: np.ndarray) -> float:
    eq = np.cumprod(1.0 + x)
    return float((eq / np.maximum.accumulate(eq) - 1.0).min())


def block_bootstrap(
    a: pd.Series, b: pd.Series, rf: pd.Series, n: int = 2000, block: int = 63
) -> dict[str, float]:
    """成对的循环分块重抽样：a、b 两条日收益用同一组日期块重排。

    块长 63 个交易日（约一个季度），保留短期内的涨跌连续性。随机种子固定，结果可复现。
    """
    rng = np.random.default_rng(20261123)
    ra, rb = a.to_numpy(), b.to_numpy()
    f = rf.reindex(a.index).fillna(0.0).to_numpy()
    size = len(ra)
    n_blocks = int(np.ceil(size / block))
    d_sharpe = np.empty(n)
    a_sharpe = np.empty(n)
    dd_smaller = 0
    dd_ratio = np.empty(n)
    for i in range(n):
        starts = rng.integers(0, size, n_blocks)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % size).ravel()[:size]
        xa, xb, xf = ra[idx], rb[idx], f[idx]
        sa, sb = sharpe_of(xa - xf), sharpe_of(xb - xf)
        a_sharpe[i] = sa
        d_sharpe[i] = sa - sb
        da, db = max_dd_of(xa), max_dd_of(xb)
        dd_smaller += da > db  # 回撤是负数，大的那个更浅
        dd_ratio[i] = da / db
    return {
        "sharpe_lo": float(np.quantile(a_sharpe, 0.025)),
        "sharpe_hi": float(np.quantile(a_sharpe, 0.975)),
        "diff_lo": float(np.quantile(d_sharpe, 0.025)),
        "diff_hi": float(np.quantile(d_sharpe, 0.975)),
        "p_sharpe_higher": float((d_sharpe > 0).mean()),
        "p_dd_smaller": dd_smaller / n,
        "dd_ratio_median": float(np.median(dd_ratio)),
    }


def nasdaq_closes(ticker: str) -> pd.Series:
    """纳斯达克官网的历史收盘价（未复权，约最近十年）。"""
    url = (
        f"https://api.nasdaq.com/api/quote/{ticker}/historical"
        "?assetclass=etf&fromdate=2007-01-01&todate=2030-01-01&limit=9999"
    )
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        rows = json.loads(resp.read())["data"]["tradesTable"]["rows"]
    s = pd.Series(
        {
            pd.Timestamp(datetime.strptime(r["date"], "%m/%d/%Y")): float(
                r["close"].replace("$", "").replace(",", "")
            )
            for r in rows
        }
    )
    return s.sort_index()


def crosscheck(tickers: list[str]) -> list[list[str]]:
    out = []
    for t in tickers:
        try:
            other = nasdaq_closes(t)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:  # 网络或接口变了，照实写进报告
            out.append([t, "没拿到", "", "", "", str(exc)[:40]])
            continue
        ours = pd.read_parquet(DATA_DIR / f"{t}.parquet")["close"]
        both = pd.concat([ours, other], axis=1, keys=["yahoo", "nasdaq"]).dropna()
        rel = (both["yahoo"] / both["nasdaq"] - 1.0).abs()
        bad = rel[rel > 0.001]
        out.append(
            [
                t,
                str(len(both)),
                f"{both.index[0].date()}",
                str(len(bad)),
                f"{rel.max() * 100:.3f}%",
                f"{bad.index[0].date()} 起" if len(bad) else "",
            ]
        )
        time.sleep(0.4)
    return out


def build() -> None:
    base_universe = load_universe("baseline")
    prices = load_prices(base_universe.tickers)
    rf = load_risk_free(prices.index)
    base = Params()
    start = start_date(prices, base_universe, base)
    vol_only = replace(base, use_trend=False)

    def go(label, params=base, universe=base_universe, cost=COST):
        return one(prices, universe, params, cost, start, rf, label)

    base_res, base_m = go("趋势+波动率定仓")
    vo_res, vo_m = go("只按波动率定仓", vol_only)

    # 1) 换设定
    settings: list[tuple[str, dict[str, float]]] = [("基线", base_m)]
    for sp in base.speeds:
        _, m = go("趋势+波动率定仓", replace(base, speeds=(sp,)))
        settings.append((f"只用均线 {sp[0]}/{sp[1]}", m))
    for span in (25, 50):
        _, m = go("趋势+波动率定仓", replace(base, vol_span=span))
        settings.append((f"波动率窗口 {span} 天（基线 35）", m))
    for buf in (0.0, 0.2):
        _, m = go("趋势+波动率定仓", replace(base, buffer=buf))
        settings.append((f"缓冲带 {buf:.0%}（基线 10%）", m))
    _, m = go("趋势+波动率定仓", replace(base, exec_lag=2))
    settings.append(("再晚一天成交", m))
    _, m = go("趋势+波动率定仓", cost=20.0)
    settings.append(("成本单边 20 基点（基线 5）", m))

    # 诊断：允许做空。不是要改基线，是看“只做多”让我们少了什么。没算融券费。
    _, short_m = go("趋势+波动率定仓（可做空）", replace(base, long_only=False))
    short_res, _ = go("趋势+波动率定仓（可做空）", replace(base, long_only=False))

    # 去掉一类资产：趋势和只按波动率定仓各跑一次，看回撤的差别还在不在
    drop_rows = [
        ["全部四类"]
        + [pct(base_m["cagr"]), f"{base_m['sharpe']:.2f}", pct(base_m["max_drawdown"])]
        + [pct(vo_m["cagr"]), f"{vo_m['sharpe']:.2f}", pct(vo_m["max_drawdown"])]
    ]
    for cls in sorted(set(base_universe.asset_class.values())):
        u = drop_class(base_universe, cls)
        _, mt = go("趋势+波动率定仓", universe=u)
        _, mv = go("只按波动率定仓", vol_only, universe=u)
        drop_rows.append(
            [f"去掉 {cls}"]
            + [pct(mt["cagr"]), f"{mt['sharpe']:.2f}", pct(mt["max_drawdown"])]
            + [pct(mv["cagr"]), f"{mv['sharpe']:.2f}", pct(mv["max_drawdown"])]
        )

    # 2) 分段
    bench = {
        "60/40（SPY/IEF）": static_mix(prices, {"SPY": 0.6, "IEF": 0.4}, start),
        "只拿 SPY": static_mix(prices, {"SPY": 1.0}, start),
    }
    series = {
        "趋势策略": base_res.returns,
        "只按波动率定仓": vo_res.returns,
        **bench,
    }
    period_rows = []
    for a, b in PERIODS:
        for name, s in series.items():
            m = stats.summarize(s.loc[a:b], rf)
            period_rows.append(
                [
                    f"{a} 到 {b}",
                    name,
                    pct(m["cagr"]),
                    f"{m['sharpe']:.2f}",
                    pct(m["max_drawdown"]),
                ]
            )

    # 3) 持有三年
    window = 3 * stats.TRADING_DAYS
    hold_rows = []
    for name, s in series.items():
        roll = (1.0 + s).rolling(window).apply(np.prod, raw=True).dropna() - 1.0
        hold_rows.append(
            [
                name,
                f"{(roll < 0).mean() * 100:.1f}%",
                pct(float(roll.min())),
                pct(float(roll.median())),
            ]
        )

    # 4) 运气
    years = len(base_res.returns) / stats.TRADING_DAYS
    sr = base_m["sharpe"]
    se = float(np.sqrt((1.0 + 0.5 * sr * sr) / years))
    boot = block_bootstrap(base_res.returns, vo_res.returns, rf)

    # 5) 数据
    check_rows = crosscheck(base_universe.tickers)

    n_trials = sum(1 for _ in (REPORTS.parent / "trials.jsonl").open(encoding="utf-8"))
    lines = [
        "# 稳健性检查",
        "",
        (
            f"基线：13 只 ETF，{start.date()} 到 {base_res.returns.index[-1].date()}，单边 5 基点。"
            f"生成于 {datetime.now().strftime('%Y-%m-%d %H:%M')}。台账里现在一共 {n_trials} 条试验。"
        ),
        "",
        "## 1. 换设定",
        "",
        "每行只改一处，其余和基线相同。",
        "",
        table([row(n, m) for n, m in settings], HEADER),
        "",
        "去掉一类资产，趋势策略和“只按波动率定仓”各跑一次：",
        "",
        table(
            drop_rows,
            [
                "",
                "趋势 年化",
                "趋势 夏普",
                "趋势 最大回撤",
                "只定仓 年化",
                "只定仓 夏普",
                "只定仓 最大回撤",
            ],
        ),
        "",
        "## 诊断：如果允许做空",
        "",
        "信号为负时做空，其余和基线相同。没算融券费，空头的保证金占用也没算，所以偏乐观。",
        "",
        table([row("基线（只做多）", base_m), row("允许做空", short_m)], HEADER),
        "",
        table(
            [
                [f"{a} 到 {b}"]
                + [
                    x
                    for s_ in (base_res.returns, short_res.returns)
                    for x in (
                        pct(stats.summarize(s_.loc[a:b], rf)["cagr"]),
                        f"{stats.summarize(s_.loc[a:b], rf)['sharpe']:.2f}",
                    )
                ]
                for a, b in PERIODS
            ],
            ["时段", "只做多 年化", "只做多 夏普", "可做空 年化", "可做空 夏普"],
        ),
        "",
        "## 2. 分段",
        "",
        "同一条净值切成三段，不是重新跑。",
        "",
        "| 时段 | | 年化收益 | 夏普 | 最大回撤 |",
        "|---|---|---:|---:|---:|",
        *["| " + " | ".join(r) + " |" for r in period_rows],
        "",
        "## 3. 任意一天买入，持有三年",
        "",
        table(hold_rows, ["", "亏钱的比例", "最差的三年", "中位数的三年"]),
        "",
        "## 4. 运气的成分",
        "",
        (
            f"- 基线夏普 {sr:.2f}，{years:.1f} 年的样本下标准误约 {se:.2f}，t 值约 {sr / se:.1f}。"
            f"分块重抽样的 95% 区间是 {boot['sharpe_lo']:.2f} 到 {boot['sharpe_hi']:.2f}。"
        ),
        (
            f"- 趋势策略的夏普高于“只按波动率定仓”的概率：{boot['p_sharpe_higher'] * 100:.0f}%"
            f"（差值的 95% 区间 {boot['diff_lo']:.2f} 到 {boot['diff_hi']:.2f}）。"
        ),
        (
            f"- 趋势策略的最大回撤比“只按波动率定仓”浅的概率：{boot['p_dd_smaller'] * 100:.0f}%；"
            f"两者回撤之比的中位数 {boot['dd_ratio_median']:.2f}。"
        ),
        "",
        "重抽样的做法：把 19 年的日收益按 63 个交易日一块打乱重排 2000 次，两条序列用同一组日期块。",
        "",
        "## 5. 数据核对",
        "",
        "Yahoo 的未复权收盘价对纳斯达克官网的收盘价。相差超过 0.1% 算对不上。",
        "纳斯达克只给最近十年左右，而且只能核对收盘价，核对不了分红复权。",
        "",
        table(
            check_rows,
            ["标的", "核对天数", "起始日", "对不上的天数", "最大偏差", "备注"],
        ),
    ]
    out = REPORTS / "robustness.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"报告写到 {out}")
