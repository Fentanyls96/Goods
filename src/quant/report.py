"""跑一组回测，写出 Markdown 报告、图和试验台账。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quant import stats
from quant.backtest import Result, run, static_mix
from quant.data import ROOT, Universe, load_prices, load_risk_free, load_universe
from quant.rotation import RotationParams
from quant.strategy import Params, target_weights

REPORTS = ROOT / "reports"
LEDGER = ROOT / "trials.jsonl"

COST_LEVELS = (0.0, 5.0, 10.0)  # 单边成本，基点
BASE_COST = 5.0


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def start_date(
    prices: pd.DataFrame, universe: Universe, params: Params
) -> pd.Timestamp:
    """起点：加密货币以外的标的都有信号后的下一个交易日。

    加密货币（BTC-USD，或 2024 年才上市的现货 ETF）历史短，等它们的话前面十几年就没了；
    它们有信号之前不占仓位。
    """
    forecast = target_weights(prices, universe, params).forecast
    listed = [t for t in prices.columns if universe.asset_class[t] != "crypto"]
    ready = forecast[listed].notna().all(axis=1)
    first = ready.idxmax()
    return prices.index[prices.index.get_loc(first) + 1]


def capital_weights(universe: Universe) -> dict[str, float]:
    return dict(universe.risk_weight)


def log_trial(
    universe: Universe,
    label: str,
    params: Params | RotationParams,
    cost_bps: float,
    returns: pd.Series,
    metrics: dict,
) -> None:
    entry = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "universe": universe.name,
        "label": label,
        "params": params.to_dict(),
        "cost_bps": cost_bps,
        "start": str(returns.index[0].date()),
        "end": str(returns.index[-1].date()),
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
    }

    # 同一组设定重复跑不算新试验：除时间和结果外完全相同的记录不再追加。
    def key(e: dict) -> str:
        return json.dumps(
            {k: v for k, v in e.items() if k not in ("time", "metrics")}, sort_keys=True
        )

    if LEDGER.exists():
        seen = {
            key(json.loads(line))
            for line in LEDGER.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if key(entry) in seen:
            return
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def trading_stats(result: Result) -> dict[str, float]:
    years = len(result.returns) / stats.TRADING_DAYS
    return {
        "avg_gross": float(result.weights.sum(axis=1).mean()),
        "annual_turnover": float(result.turnover.sum() / years),
        "annual_cost": float(result.cost.sum() / years),
    }


def make_chart(curves: dict[str, pd.Series], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti TC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # 固定顺序，不循环

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(11, 7.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1.4], "hspace": 0.12},
    )
    fig.patch.set_facecolor(surface)
    for ax in (ax1, ax2):
        ax.set_facecolor(surface)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.grid(axis="y", color=grid, linewidth=1)
        ax.tick_params(colors=ink2, length=0, labelsize=10)

    ends = []
    for (name, ret), color in zip(curves.items(), palette):
        eq = stats.equity(ret)
        ax1.plot(
            eq.index,
            eq.to_numpy(),
            color=color,
            linewidth=2,
            solid_capstyle="round",
            label=name,
        )
        ends.append((float(eq.iloc[-1]), name, color))
        dd = stats.drawdown(ret)
        ax2.plot(dd.index, dd.to_numpy(), color=color, linewidth=1.4)

    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax1.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax1.set_yticks([0.5, 1, 2, 4, 8])
    ax1.minorticks_off()
    ax1.set_title(title, loc="left", color=ink, fontsize=14, fontweight="bold", pad=26)
    ax1.text(
        0,
        1.01,
        "净值，起点为 1，对数坐标",
        transform=ax1.transAxes,
        color=ink2,
        fontsize=10,
        va="bottom",
    )
    ax2.text(
        0,
        1.03,
        "从前高回落的幅度",
        transform=ax2.transAxes,
        color=ink2,
        fontsize=10,
        va="bottom",
    )
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))

    # 线尾直接标名字和终值；文字用墨色，靠旁边的线色认。标签按终值排开，避免重叠。
    ends.sort()
    log_pos = [np.log(v) for v, _, _ in ends]
    min_gap = 0.09
    for i in range(1, len(log_pos)):
        log_pos[i] = max(log_pos[i], log_pos[i - 1] + min_gap)
    last = next(iter(curves.values())).index[-1]
    for (value, name, color), lp in zip(ends, log_pos):
        ax1.annotate(
            f"{name}  {value:.2f}",
            xy=(last, value),
            xytext=(last + pd.Timedelta(days=120), float(np.exp(lp))),
            color=ink,
            fontsize=10,
            va="center",
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 1.2},
        )
    ax1.set_xlim(right=last + pd.Timedelta(days=1500))
    ax1.legend(
        loc="upper left",
        frameon=False,
        fontsize=10,
        labelcolor=ink2,
        bbox_to_anchor=(0, 0.97),
    )

    fig.savefig(path, dpi=160, facecolor=surface, bbox_inches="tight")
    plt.close(fig)


def table(rows: list[list[str]], header: list[str]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def metric_row(name: str, m: dict[str, float]) -> list[str]:
    return [
        name,
        pct(m["cagr"]),
        pct(m["vol"]),
        f"{m['sharpe']:.2f}",
        pct(m["max_drawdown"]),
        pct(m["worst_year"]),
        f"{m['positive_years'] * 100:.0f}%",
        f"{m['longest_underwater_days'] / stats.TRADING_DAYS:.1f}",
    ]


def build(universe_name: str, params: Params | None = None) -> Path:
    params = params or Params()
    universe = load_universe(universe_name)
    prices = load_prices(universe.tickers)
    rf = load_risk_free(prices.index)
    start = start_date(prices, universe, params)

    # 策略：同一条仓位路径，三档成本
    targets = target_weights(prices, universe, params)
    strategy: dict[float, Result] = {
        c: run(prices, targets, c, start) for c in COST_LEVELS
    }
    strat_metrics = {c: stats.summarize(r.returns, rf) for c, r in strategy.items()}
    for c in COST_LEVELS:
        log_trial(
            universe,
            "趋势+波动率定仓",
            params,
            c,
            strategy[c].returns,
            strat_metrics[c],
        )

    # 对照一：只按波动率定仓，不看趋势
    vol_only_params = Params(**{**params.to_dict(), "use_trend": False})
    vol_only = run(
        prices, target_weights(prices, universe, vol_only_params), BASE_COST, start
    )
    vol_only_metrics = stats.summarize(vol_only.returns, rf)
    log_trial(
        universe,
        "只按波动率定仓",
        vol_only_params,
        BASE_COST,
        vol_only.returns,
        vol_only_metrics,
    )

    # 对照二：买入持有类
    benchmarks = {
        "同一批标的按预算比例持有": static_mix(
            prices, capital_weights(universe), start
        ),
        "60/40（SPY/IEF）": static_mix(prices, {"SPY": 0.6, "IEF": 0.4}, start),
        "只拿 SPY": static_mix(prices, {"SPY": 1.0}, start),
    }
    bench_metrics = {k: stats.summarize(v, rf) for k, v in benchmarks.items()}

    base = strategy[BASE_COST]
    ts = trading_stats(base)
    end = base.returns.index[-1]

    REPORTS.mkdir(exist_ok=True)
    chart_path = REPORTS / f"{universe.name}.png"
    make_chart(
        {
            "趋势策略（扣 5 基点成本）": base.returns,
            "只拿 SPY": benchmarks["只拿 SPY"],
            "60/40（SPY/IEF）": benchmarks["60/40（SPY/IEF）"],
            "同一批标的按预算比例持有": benchmarks["同一批标的按预算比例持有"],
        },
        chart_path,
        f"{universe.description}：{start.date()} 到 {end.date()}",
    )

    header = [
        "",
        "年化收益",
        "年化波动",
        "夏普",
        "最大回撤",
        "最差年份",
        "赚钱年份占比",
        "最长水下（年）",
    ]
    rows = [
        metric_row("趋势策略，不扣成本", strat_metrics[0.0]),
        metric_row("趋势策略，单边 5 基点", strat_metrics[5.0]),
        metric_row("趋势策略，单边 10 基点", strat_metrics[10.0]),
        metric_row("只按波动率定仓，不看趋势（5 基点）", vol_only_metrics),
    ] + [metric_row(k, m) for k, m in bench_metrics.items()]

    yearly = pd.DataFrame(
        {
            "趋势策略（5 基点）": stats.yearly(base.returns),
            "只按波动率定仓": stats.yearly(vol_only.returns),
            "同一批标的持有": stats.yearly(benchmarks["同一批标的按预算比例持有"]),
            "60/40": stats.yearly(benchmarks["60/40（SPY/IEF）"]),
            "SPY": stats.yearly(benchmarks["只拿 SPY"]),
        }
    )
    yearly_rows = [
        [str(y)] + [pct(v) for v in row]
        for y, row in zip(yearly.index, yearly.to_numpy())
    ]

    latest = base.weights.iloc[-1]
    latest_rows = [
        [t, universe.asset_class[t], pct(w)] for t, w in latest.items() if w > 0.0005
    ]
    latest_rows.append(["现金", "", pct(1.0 - float(latest.sum()))])

    p = params
    lines = [
        f"# 基线回测：{universe.description}",
        "",
        (
            f"区间 {start.date()} 到 {end.date()}，{len(base.returns) / stats.TRADING_DAYS:.1f} 年。"
            f"首尾两年不是完整年份。生成于 {datetime.now().strftime('%Y-%m-%d %H:%M')}。"
        ),
        "",
        "## 结果",
        "",
        table(rows, header),
        "",
        "夏普按超过 13 周美国国债的超额收益算。策略里的现金不计利息，所以策略这几行偏保守。买入持有的三行不扣成本。",
        "",
        (
            f"策略的平均仓位 {pct(ts['avg_gross'])}，其余是现金。年换手（单边）{ts['annual_turnover']:.1f} 倍净值，"
            f"按 5 基点算每年成本 {pct(ts['annual_cost'], 2)}。"
        ),
        "",
        f"![净值和回撤]({chart_path.name})",
        "",
        "## 分年收益",
        "",
        table(yearly_rows, ["年份"] + list(yearly.columns)),
        "",
        f"## 最后一天（{end.date()}）的仓位",
        "",
        table(latest_rows, ["标的", "类别", "占净值"]),
        "",
        "这是回测最后一天的状态，不是下单建议。",
        "",
        "## 参数",
        "",
        "全部取自 Carver《Systematic Trading》或事先定好，没有在这份数据上调过。",
        "",
        f"- 趋势信号：EWMAC 16/64、32/128、64/256 三组平均，系数 3.75、2.65、1.87，上限 {p.forecast_cap:g}；只做多。",
        f"- 波动率：日收益指数加权标准差，窗口 {p.vol_span} 天。",
        f"- 组合目标年化波动 {pct(p.target_vol, 0)}，分散化乘数 {p.idm:g}，总仓位上限 {pct(p.max_gross, 0)}（不加杠杆）。",
        f"- 缓冲带 {pct(p.buffer, 0)}。",
        "- 风险预算：资产类别之间平分，类别内部平分"
        + ("；加密货币固定 10%。" if "crypto" in universe.class_weight else "。"),
        "- 成交：前一天收盘后出信号，当天收盘价成交。",
        "",
        "## 这份回测没做到的",
        "",
        "- 标的是今天还在、成交量大的 ETF，事后挑的。已经清盘的同类 ETF 不在里面。",
        "- 价格用 Yahoo 的复权收盘价，没有和第二个数据源核对。",
        "- 成本是统一的固定比例，没按每只 ETF 的买卖价差分别估。",
        "- 没扣税。美股 ETF 的分红对非美国居民有预扣税，复权价按分红全额再投资算。",
        "- 没做稳健性检查（换参数、换起点、分段看）。这是下一步。",
    ]
    if "crypto" in universe.class_weight:
        lines.append(
            "- 比特币在 2024-01 之前用的是现货报价，不是 ETF 的成交价；周末的涨跌并进了周一。"
        )
    out = REPORTS / f"{universe.name}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
