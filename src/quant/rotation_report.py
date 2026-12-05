"""月度动量轮动的回测报告：结果、对照、分段、稳健性，写到 reports/rotation.md。

对照三样：现有趋势基线、60/40（SPY/IEF）、只拿 SPY。
稳健性检查和 robustness.py 同类：成本翻倍再翻倍、去掉一类资产、换调仓日、分块重抽样。
每换一种设定跑一次都记进 trials.jsonl。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd

from quant import stats
from quant.backtest import Result, run, static_mix
from quant.data import DATA_DIR, Universe, load_prices, load_risk_free, load_universe
from quant.report import LEDGER, REPORTS, log_trial, make_chart, pct, start_date, table
from quant.robustness import PERIODS, block_bootstrap, drop_class
from quant.robustness import one as run_trend
from quant.rotation import RotationParams, add_cash_interest, rotation_targets
from quant.strategy import Params

LABEL = "月度动量轮动（Faber GTAA Aggressive）"
BASE_COST = 5.0
COSTS = (5.0, 10.0, 20.0)
TOP_NS = (3, 6)  # 原文报的两种
OFFSETS = (5, 10, 15)  # 换调仓日：信号日比月末提前几个交易日
REFERENCE_FUND = "GMOM"  # Faber 自己管的同类 ETF，拿它的真实净值当参照，不进标的池

HEADER = [
    "",
    "年化收益",
    "年化波动",
    "夏普",
    "最大回撤",
    "最差年份",
    "年换手",
    "平均仓位",
]


def run_rotation(
    prices: pd.DataFrame,
    universe: Universe,
    params: RotationParams,
    cost: float,
    start: pd.Timestamp,
    rf: pd.Series,
) -> tuple[Result, pd.Series, dict[str, float]]:
    tickers = universe.tickers
    targets = rotation_targets(prices[tickers], params, start)
    result = run(prices[tickers], targets, cost, start, lag=params.exec_lag)
    returns = add_cash_interest(result, rf) if params.cash_interest else result.returns
    metrics = stats.summarize(returns, rf)
    log_trial(universe, LABEL, params, cost, returns, metrics)
    years = len(returns) / stats.TRADING_DAYS
    metrics["annual_turnover"] = float(result.turnover.sum() / years)
    metrics["avg_gross"] = float(result.weights.sum(axis=1).mean())
    return result, returns, metrics


def row(name: str, m: dict[str, float]) -> list[str]:
    return [
        name,
        pct(m["cagr"]),
        pct(m["vol"]),
        f"{m['sharpe']:.2f}",
        pct(m["max_drawdown"]),
        pct(m["worst_year"]),
        f"{m['annual_turnover']:.1f}" if "annual_turnover" in m else "",
        pct(m["avg_gross"], 0) if "avg_gross" in m else "",
    ]


def sharpe_t(sharpe: float, years: float) -> tuple[float, float]:
    """夏普的标准误和 t 值，算法和 robustness.py 一致。"""
    se = float(np.sqrt((1.0 + 0.5 * sharpe * sharpe) / years))
    return se, sharpe / se


def diff_t(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """两条日收益之差的年化均值和 t 值（把每天的差当独立样本，偏乐观）。"""
    d = (a - b).dropna()
    t = float(d.mean() / d.std(ddof=1) * np.sqrt(len(d)))
    return float(d.mean() * stats.TRADING_DAYS), t


def contribution(result: Result, prices: pd.DataFrame) -> pd.DataFrame:
    """每只标的每天贡献的收益：昨天收盘后的仓位 × 今天的涨跌。不含成本。"""
    ret = prices[result.weights.columns].pct_change(fill_method=None).fillna(0.0)
    return result.weights.shift(1).fillna(0.0) * ret.reindex(result.weights.index)


def fund_section(
    prices: pd.DataFrame, rf: pd.Series, ours: dict[str, pd.Series]
) -> list[str]:
    path = DATA_DIR / f"{REFERENCE_FUND}.parquet"
    if not path.exists():
        return [
            f"没有 {REFERENCE_FUND} 的数据（先运行 `uv run quant download`），这一节跳过。"
        ]
    fund = pd.read_parquet(path)["adj_close"]
    fund_ret = fund.pct_change(fill_method=None).dropna()
    fund_ret = fund_ret.loc[: prices.index[-1]]
    first = fund_ret.index[0]
    series = {
        f"{REFERENCE_FUND}（真实基金，已扣 0.95% 年费）": fund_ret,
        "60/40（SPY/IEF）": static_mix(prices, {"SPY": 0.6, "IEF": 0.4}, first),
        "只拿 SPY": static_mix(prices, {"SPY": 1.0}, first),
        **{f"我们的回测：{k}": v.loc[first:] for k, v in ours.items()},
    }
    rows = []
    for name, s in series.items():
        m = stats.summarize(s.loc[first:], rf)
        rows.append(
            [
                name,
                pct(m["cagr"]),
                pct(m["vol"]),
                f"{m['sharpe']:.2f}",
                pct(m["max_drawdown"]),
            ]
        )
    return [
        (
            f"{REFERENCE_FUND} 是 Faber 的公司 Cambria 发行的 ETF，2014-11-04 成立，规则同属“动量排名 + 趋势过滤”，"
            "但标的池有 50 多只，持有其中约三分之一，和我们回测的规则不完全一样。"
            "它的净值是真实成交、扣过费用的，价格取自 Yahoo 的复权收盘价。"
            f"Yahoo 只给到 {first.date()} 之后的数据，成立头四年的不在里面。"
        ),
        "",
        f"同一时段（{first.date()} 到 {fund_ret.index[-1].date()}）：",
        "",
        table(rows, ["", "年化收益", "年化波动", "夏普", "最大回撤"]),
    ]


def build() -> None:
    universe = load_universe("baseline")
    prices = load_prices(universe.tickers)
    rf = load_risk_free(prices.index)
    start = start_date(prices, universe, Params())  # 和趋势基线同一天开始，方便比
    classes = sorted(set(universe.asset_class.values()))

    # 对照
    trend_res, trend_m = run_trend(
        prices, universe, Params(), BASE_COST, start, rf, "趋势+波动率定仓"
    )
    trend = trend_res.returns
    trend_cash = add_cash_interest(trend_res, rf)
    bench = {
        "60/40（SPY/IEF）": static_mix(prices, {"SPY": 0.6, "IEF": 0.4}, start),
        "只拿 SPY": static_mix(prices, {"SPY": 1.0}, start),
    }
    bench_m = {k: stats.summarize(v, rf) for k, v in bench.items()}
    sixty = bench["60/40（SPY/IEF）"]
    years = len(trend) / stats.TRADING_DAYS

    # 主结果：两种 N，三档成本，外加现金计息的口径
    main: dict[int, dict[float, tuple[Result, pd.Series, dict]]] = {}
    cash: dict[int, tuple[pd.Series, dict]] = {}
    for n in TOP_NS:
        p = RotationParams(top_n=n)
        main[n] = {c: run_rotation(prices, universe, p, c, start, rf) for c in COSTS}
        _, r, m = run_rotation(
            prices, universe, replace(p, cash_interest=True), BASE_COST, start, rf
        )
        cash[n] = (r, m)
    base = {n: main[n][BASE_COST] for n in TOP_NS}
    name = {n: f"轮动前 {n}" for n in TOP_NS}

    result_rows = []
    for n in TOP_NS:
        for c in COSTS:
            result_rows.append(row(f"{name[n]}，单边 {c:g} 基点", main[n][c][2]))
        result_rows.append(row(f"{name[n]}，5 基点，现金计息", cash[n][1]))
    trend_cash_m = stats.summarize(trend_cash, rf)
    result_rows += [
        row("趋势基线，5 基点", trend_m),
        row("趋势基线，5 基点，现金计息", trend_cash_m),
        *[row(k, m) for k, m in bench_m.items()],
    ]

    # 分段
    series = {
        **{name[n]: base[n][1] for n in TOP_NS},
        "趋势基线": trend,
        **bench,
    }
    period_rows = []
    for a, b in PERIODS:
        for k, s in series.items():
            m = stats.summarize(s.loc[a:b], rf)
            period_rows.append(
                [
                    f"{a} 到 {b}",
                    k,
                    pct(m["cagr"]),
                    f"{m['sharpe']:.2f}",
                    pct(m["max_drawdown"]),
                ]
            )
    period_cash_rows = []
    cash_series = {
        **{f"{name[n]}（现金计息）": cash[n][0] for n in TOP_NS},
        "趋势基线（现金计息）": trend_cash,
        "60/40（SPY/IEF）": sixty,
    }
    for a, b in PERIODS:
        period_cash_rows.append(
            [f"{a} 到 {b}"]
            + [
                f"{stats.summarize(s.loc[a:b], rf)['sharpe']:.2f}"
                for s in cash_series.values()
            ]
        )

    # 相关系数
    daily = pd.DataFrame(series)
    monthly = (1.0 + daily).groupby(daily.index.to_period("M")).prod() - 1.0
    corr_d, corr_m = daily.corr(), monthly.corr()
    corr_rows = [
        [k] + [f"{corr_d.loc[k, j]:.2f}" for j in series]
        for k in [name[n] for n in TOP_NS]
    ]
    corr_month_rows = [
        [k] + [f"{corr_m.loc[k, j]:.2f}" for j in series]
        for k in [name[n] for n in TOP_NS]
    ]

    # 收益来自哪里
    contrib_rows = []
    for cls in classes:
        members = [t for t in universe.tickers if universe.asset_class[t] == cls]
        line = [cls]
        for n in TOP_NS:
            c = contribution(base[n][0], prices)[members].sum(axis=1)
            line.append(pct(float(c.sum() / years), 2))
            for a, b in PERIODS:
                part = c.loc[a:b]
                line.append(
                    pct(float(part.sum() / (len(part) / stats.TRADING_DAYS)), 2)
                )
        contrib_rows.append(line)
    ticker_rows = []
    for t in universe.tickers:
        line = [t, universe.asset_class[t]]
        for n in TOP_NS:
            res = base[n][0]
            c = contribution(res, prices)[t]
            line += [
                f"{(res.weights[t] > 0).mean() * 100:.0f}%",
                pct(float(c.sum() / years), 2),
            ]
        ticker_rows.append(line)

    # 稳健性一：去掉一类资产
    drop_rows = []
    for cls in classes:
        u = drop_class(universe, cls)
        line = [f"去掉 {cls}"]
        for n in TOP_NS:
            _, _, m = run_rotation(
                prices, u, RotationParams(top_n=n), BASE_COST, start, rf
            )
            line += [pct(m["cagr"]), f"{m['sharpe']:.2f}", pct(m["max_drawdown"])]
        _, mt = run_trend(prices, u, Params(), BASE_COST, start, rf, "趋势+波动率定仓")
        line += [pct(mt["cagr"]), f"{mt['sharpe']:.2f}", pct(mt["max_drawdown"])]
        drop_rows.append(line)
    full = ["全部四类"]
    for n in TOP_NS:
        m = base[n][2]
        full += [pct(m["cagr"]), f"{m['sharpe']:.2f}", pct(m["max_drawdown"])]
    full += [
        pct(trend_m["cagr"]),
        f"{trend_m['sharpe']:.2f}",
        pct(trend_m["max_drawdown"]),
    ]
    drop_rows.insert(0, full)

    # 稳健性二：换调仓日
    offset_rows = []
    for off in (0, *OFFSETS):
        line = ["月末（原文）" if off == 0 else f"月末前 {off} 个交易日"]
        for n in TOP_NS:
            if off == 0:
                m = base[n][2]
            else:
                _, _, m = run_rotation(
                    prices,
                    universe,
                    RotationParams(top_n=n, offset_days=off),
                    BASE_COST,
                    start,
                    rf,
                )
            line += [pct(m["cagr"]), f"{m['sharpe']:.2f}", pct(m["max_drawdown"])]
        offset_rows.append(line)

    # 运气
    luck_lines = []
    for n in TOP_NS:
        r, m = base[n][1], base[n][2]
        se, t = sharpe_t(m["sharpe"], years)
        vs60 = block_bootstrap(r, sixty, rf)
        vs_trend = block_bootstrap(r, trend, rf)
        gap, gap_t = diff_t(r, sixty)
        luck_lines += [
            f"**{name[n]}（5 基点）**",
            "",
            (
                f"- 夏普 {m['sharpe']:.2f}，{years:.1f} 年的样本下标准误约 {se:.2f}，t 值约 {t:.1f}。"
                f"分块重抽样的 95% 区间是 {vs60['sharpe_lo']:.2f} 到 {vs60['sharpe_hi']:.2f}。"
            ),
            (
                f"- 对 60/40：夏普更高的概率 {vs60['p_sharpe_higher'] * 100:.0f}%"
                f"（差值的 95% 区间 {vs60['diff_lo']:.2f} 到 {vs60['diff_hi']:.2f}）；"
                f"最大回撤更浅的概率 {vs60['p_dd_smaller'] * 100:.0f}%，回撤之比的中位数 {vs60['dd_ratio_median']:.2f}。"
                f"年化收益比 60/40 {'高' if gap > 0 else '低'} {abs(gap) * 100:.1f} 个百分点（算术平均），这个差的 t 值 {gap_t:.1f}。"
            ),
            (
                f"- 对趋势基线：夏普更高的概率 {vs_trend['p_sharpe_higher'] * 100:.0f}%"
                f"（差值的 95% 区间 {vs_trend['diff_lo']:.2f} 到 {vs_trend['diff_hi']:.2f}）；"
                f"最大回撤更浅的概率 {vs_trend['p_dd_smaller'] * 100:.0f}%。"
            ),
            "",
        ]

    # 分年
    yearly = pd.DataFrame(
        {
            **{name[n]: stats.yearly(base[n][1]) for n in TOP_NS},
            "趋势基线": stats.yearly(trend),
            "60/40": stats.yearly(sixty),
            "SPY": stats.yearly(bench["只拿 SPY"]),
        }
    )
    yearly_rows = [
        [str(y)] + [pct(v) for v in r] for y, r in zip(yearly.index, yearly.to_numpy())
    ]
    beat = {n: int((yearly[name[n]] > yearly["60/40"]).sum()) for n in TOP_NS}

    # 最后一天的仓位
    latest_rows = []
    for t in universe.tickers:
        ws = [float(base[n][0].weights[t].iloc[-1]) for n in TOP_NS]
        if max(ws) > 0.0005:
            latest_rows.append([t, universe.asset_class[t]] + [pct(w) for w in ws])
    latest_rows.append(
        ["现金", ""]
        + [
            pct(max(0.0, 1.0 - float(base[n][0].weights.iloc[-1].sum())))
            for n in TOP_NS
        ]
    )

    end = trend.index[-1]
    REPORTS.mkdir(exist_ok=True)
    chart = REPORTS / "rotation.png"
    make_chart(
        {
            "轮动前 3（扣 5 基点）": base[3][1],
            "轮动前 6（扣 5 基点）": base[6][1],
            "趋势基线（扣 5 基点）": trend,
            "60/40（SPY/IEF）": sixty,
        },
        chart,
        f"月度动量轮动，13 只 ETF：{start.date()} 到 {end.date()}",
    )

    n_trials = sum(1 for line in LEDGER.open(encoding="utf-8") if line.strip())
    drop_header = [""] + [
        f"{who} {what}"
        for who in ("前 3", "前 6", "趋势基线")
        for what in ("年化", "夏普", "最大回撤")
    ]
    lines = [
        "# 月度动量轮动回测",
        "",
        (
            f"标的池 baseline（13 只 ETF），{start.date()} 到 {end.date()}，{years:.1f} 年。"
            f"生成于 {datetime.now().strftime('%Y-%m-%d %H:%M')}。台账里现在一共 {n_trials} 条试验。"
        ),
        "",
        "这份是脚本生成的数据。怎么读、值不值得继续，见手写的 `rotation结论.md`。",
        "",
        "## 规则",
        "",
        "照 Faber《A Quantitative Approach to Tactical Asset Allocation》2013 年更新版的 GTAA Aggressive，参数用原文的值，没有在这份数据上调过。",
        "",
        "- 每月最后一个交易日，按 1、3、6、12 个月总收益的平均值排名。",
        "- 取前 3 名或前 6 名（原文两种都报了），每只占 1/3 或 1/6。",
        "- 入选的标的月末价格高于自己的 10 个月均线才持有，否则那一份留作现金，不递补。",
        "- 信号日的下一个交易日收盘成交，按成交金额扣成本。月中不调仓。",
        "- 现金不计息（本项目沿用的口径）。原文的现金放短期国债，所以另列一行“现金计息”。",
        "",
        (
            "和原文不同的地方：原文的 13 类资产是美国大盘价值、大盘动量、小盘价值、小盘动量、发达市场、新兴市场、美国 10 年和 30 年国债、外国国债、公司债、商品、黄金、房地产。"
            "我们用的是项目现有的 13 只 ETF，没有按因子拆的美股，没有外国国债，多了纳指、通胀保值债和白银。"
        ),
        "",
        "## 结果",
        "",
        table(result_rows, HEADER),
        "",
        "夏普按超过 13 周美国国债的超额收益算。60/40 和 SPY 不扣成本，每月调回原比例。",
        "",
        f"![净值和回撤]({chart.name})",
        "",
        "## 分段",
        "",
        "同一条净值切成三段，不是重新跑。都是单边 5 基点、现金不计息。",
        "",
        "| 时段 | | 年化收益 | 夏普 | 最大回撤 |",
        "|---|---|---:|---:|---:|",
        *["| " + " | ".join(r) + " |" for r in period_rows],
        "",
        "现金计息口径下的分段夏普：",
        "",
        table(period_cash_rows, ["时段"] + list(cash_series)),
        "",
        "## 和别的策略像不像",
        "",
        "日收益的相关系数：",
        "",
        table(corr_rows, [""] + list(series)),
        "",
        "月收益的相关系数：",
        "",
        table(corr_month_rows, [""] + list(series)),
        "",
        "## 收益来自哪里",
        "",
        "每类资产每年贡献多少个百分点（昨天的仓位 × 今天的涨跌，不含成本，算术加总）：",
        "",
        table(
            contrib_rows,
            ["类别"]
            + [
                f"前 {n} {label}"
                for n in TOP_NS
                for label in ["全程"] + [f"{a[:4]}–{b[:4]}" for a, b in PERIODS]
            ],
        ),
        "",
        "每只标的的持有时间占比和每年的贡献：",
        "",
        table(
            ticker_rows,
            [
                "标的",
                "类别",
                "前 3 持有天数占比",
                "前 3 年贡献",
                "前 6 持有天数占比",
                "前 6 年贡献",
            ],
        ),
        "",
        "## 稳健性",
        "",
        "### 去掉一类资产",
        "",
        "去掉后仍然取前 3 或前 6。单边 5 基点。",
        "",
        table(drop_rows, drop_header),
        "",
        "### 换调仓日",
        "",
        "原文在月末调仓。这里把信号日往前挪，其余不变。一个月只调一次的策略，结果对哪天调仓敏感是已知的问题（Newfound 和 Allocate Smartly 都写过）。",
        "",
        table(
            offset_rows,
            [""]
            + [
                f"前 {n} {what}"
                for n in TOP_NS
                for what in ("年化", "夏普", "最大回撤")
            ],
        ),
        "",
        "### 运气的成分",
        "",
        *luck_lines,
        "重抽样的做法：把日收益按 63 个交易日一块打乱重排 2000 次，两条序列用同一组日期块。",
        "",
        "## 分年收益",
        "",
        table(yearly_rows, ["年份"] + list(yearly.columns)),
        "",
        (
            f"{len(yearly)} 个年份里（首尾两年不完整），跑赢 60/40 的年数："
            + "，".join(f"{name[n]} {beat[n]} 年" for n in TOP_NS)
            + "。"
        ),
        "",
        f"## 真实基金的记录：{REFERENCE_FUND}",
        "",
        *fund_section(prices, rf, {name[n]: base[n][1] for n in TOP_NS}),
        "",
        f"## 最后一天（{end.date()}）的仓位",
        "",
        table(latest_rows, ["标的", "类别", "前 3", "前 6"]),
        "",
        "这是回测最后一天的状态，不是下单建议。",
        "",
        "## 这份回测没做到的",
        "",
        "- 标的是今天还在、成交量大的 ETF，事后挑的。",
        "- 价格只有 Yahoo 一个来源，2016 年以前和分红复权没有核对过。",
        "- 成本是统一的固定比例。没扣分红预扣税。",
        "- 起点 2007-05 是被 DBC 的上市时间和趋势基线的起点卡出来的，样本里只有一次大熊市（2008）。",
    ]
    out = REPORTS / "rotation.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"报告写到 {out}")
