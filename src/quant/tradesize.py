"""碎单研究：佣金有每笔最低收费时，调仓规则怎么改才不被小单子吃掉。

起因（见 costs.py 和 reports/碎单结论.md）：10 万美元的账户按基线规则一年约 977 笔，
一笔的中位数不到 300 美元，几乎每一笔收的都是每笔最低佣金。

有出处的做法：
- Dybvig（2005）《Mean-Variance Portfolio Rebalancing with Transaction Costs》摘要原话：
  只有按比例的成本时，交易只到不动区间的边上；有固定成本时，交易会进到区间里面。
  基线的“出了区间就调到最近的边”是按比例成本下的最优做法，而每笔最低佣金是固定成本。
- Rob Carver 的 pysystemtrade 文档里有两种缓冲：position（出了 10% 就调到目标仓位）
  和 forecast（调到区间的边上）。基线用的是后一种。
- Carver《Smart Portfolios》里给每只基金定最小买入金额，让佣金占比不过高
  （6 英镑的佣金对应 1800 英镑，即金额约为佣金的 300 倍；这一条是从读书笔记转引的，没读原书）。

这里的回测和 quant.backtest.run 是同一条时间线（t-1 日收盘后的目标，t 日收盘成交），多三样：
1. 份数取整：按一个固定的账户大小把仓位变动换算成整数份。
2. 佣金按券商公布的费率收（quant.costs.commission），不是按固定比例。
3. 调仓规则可以换：调到哪（边上、一半、目标）、带宽放大几倍、最小成交金额、一周只调一次。

规则清单在 RULES 里，是跑之前定好的，跑完不加不减。每条规则记一条进 trials.jsonl。
选规则看的是成本省了多少、仓位有没有走样，不看哪一行夏普最高：这些差别都在噪声里。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from quant import stats
from quant.costs import PLANS, Plan, commission
from quant.paper import Market
from quant.strategy import Params


@dataclass(frozen=True)
class Rule:
    key: str
    name: str
    to: float = 0.0  # 出了区间调到哪：0 是最近的边，1 是目标仓位，0.5 是两者中间
    band: float = 1.0  # 带宽是基线的几倍
    min_value: float = 0.0  # 一笔不到这么多美元就不下
    weekly: bool = False  # 一周只在最后一个交易日调一次


# 跑之前定好的清单。300 美元是 1 美元最低佣金的 300 倍（Carver 的比例），其余是它的整数倍。
RULES = (
    Rule("base", "基线：调到边上，带宽 10%"),
    Rule("min300", "最小成交 300 美元", min_value=300),
    Rule("min500", "最小成交 500 美元", min_value=500),
    Rule("min1000", "最小成交 1000 美元", min_value=1000),
    Rule("min2000", "最小成交 2000 美元", min_value=2000),
    Rule("half", "调到边和目标的中间", to=0.5),
    Rule("target", "调到目标仓位", to=1.0),
    Rule("band20", "带宽 20%", band=2.0),
    Rule("band30", "带宽 30%", band=3.0),
    Rule("weekly", "一周调一次", weekly=True),
    Rule("target_band20", "调到目标仓位，带宽 20%", to=1.0, band=2.0),
)


@dataclass(frozen=True)
class Outcome:
    returns: pd.Series  # 扣成本后的日收益
    gross_returns: pd.Series  # 没扣成本的日收益（同一条仓位路径）
    weights: pd.DataFrame  # 每天收盘成交后的仓位
    shares: pd.DataFrame  # 每天成交的份数（正买负卖）；不取整时是 0
    value: pd.DataFrame  # 每天成交金额占账户的比例
    cost: pd.Series  # 每天成本占账户的比例


def simulate(
    market: Market,
    rule: Rule,
    start: pd.Timestamp,
    capital: float | None = None,
    plan: Plan | None = None,
    cost_bps: float = 0.0,
) -> Outcome:
    """按一条规则把回测走一遍。

    capital 是账户大小：给了就按它把仓位变动取整成份数，佣金按 plan 的费率收。
    不给 capital 就不取整，成本按 cost_bps 的固定比例收，这时基线规则的结果和
    quant.backtest.run 完全一样。账户大小固定不滚动，理由见 costs.replay。
    """
    tickers = market.universe.tickers
    ret = market.adj[tickers].pct_change(fill_method=None).fillna(0.0)
    target = market.targets.weight[tickers].shift(1).fillna(0.0)
    band = market.targets.band[tickers].shift(1).fillna(0.0) * rule.band
    index = ret.index[ret.index >= start]
    r = ret.loc[index].to_numpy()
    tgt = target.loc[index].to_numpy()
    half = band.loc[index].to_numpy()
    px = market.close.loc[index, tickers].to_numpy()
    # 一周调一次：这一周的最后一个交易日才调
    weeks = index.to_period("W-FRI")
    last = np.append(weeks[1:] != weeks[:-1], True)

    n, k = r.shape
    w = np.zeros(k)
    weights = np.zeros((n, k))
    shares = np.zeros((n, k))
    value = np.zeros((n, k))
    gross = np.zeros(n)
    net = np.zeros(n)
    cost = np.zeros(n)
    for i in range(n):
        day = float(w @ r[i])
        gross[i] = day
        w = w * (1.0 + r[i]) / (1.0 + day)
        fee = 0.0
        if not rule.weekly or last[i]:
            edge = np.clip(w, tgt[i] - half[i], tgt[i] + half[i])
            dest = np.where(edge != w, edge + rule.to * (tgt[i] - edge), w)
            move = dest - w
            if capital is None:
                fee = float(np.abs(move).sum()) * cost_bps / 1e4
                value[i] = np.abs(move)
            else:
                price = np.nan_to_num(px[i])
                with np.errstate(invalid="ignore", divide="ignore"):
                    qty = np.where(price > 0, np.round(move * capital / price), 0.0)
                qty = np.where(np.abs(qty) * price < rule.min_value, 0.0, qty)
                # 取整后不能卖出比持有的更多
                move = np.maximum(qty * price / capital, -w)
                shares[i] = qty
                value[i] = np.abs(move)
                if plan is None:
                    fee = float(np.abs(move).sum()) * cost_bps / 1e4
                else:
                    fee = float(commission(qty, price, plan).sum()) / capital
            w = w + move
        cost[i] = fee
        net[i] = (1.0 + day) * (1.0 - fee) - 1.0
        weights[i] = w

    def frame(x: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(x, index=index, columns=tickers)

    return Outcome(
        returns=pd.Series(net, index=index, name="net"),
        gross_returns=pd.Series(gross, index=index, name="gross"),
        weights=frame(weights),
        shares=frame(shares),
        value=frame(value),
        cost=pd.Series(cost, index=index, name="cost"),
    )


def measure(
    out: Outcome, rf: pd.Series, capital: float, ideal: pd.DataFrame | None = None
) -> dict:
    """一条规则的结果：业绩、交易了多少、成本占多少、仓位离理想的有多远。

    ideal 是不取整、不收成本时基线规则的仓位，拿来量这条规则让仓位走样了多少。
    """
    years = len(out.returns) / stats.TRADING_DAYS
    done = out.value.to_numpy() > 0
    traded = float(out.value.to_numpy().sum())
    m = stats.summarize(out.returns, rf)
    m["gross_cagr"] = stats.summarize(out.gross_returns, rf)["cagr"]
    m["trades_per_year"] = float(done.sum() / years)
    m["median_trade"] = (
        float(np.median(out.value.to_numpy()[done]) * capital) if done.any() else 0.0
    )
    m["annual_turnover"] = traded / years
    m["cost_drag"] = float(out.cost.sum() / years)
    m["cost_bps"] = float(out.cost.sum() / traded * 1e4) if traded else 0.0
    m["mean_gross"] = float(out.weights.sum(axis=1).mean())
    if ideal is not None:
        gap = (out.weights - ideal.reindex(out.weights.index)).abs().sum(axis=1)
        m["drift"] = float(gap.mean())
    return m


@dataclass(frozen=True)
class Logged:
    """记进试验账本时的参数：策略参数加上这条调仓规则、账户大小和费率。"""

    params: Params
    rule: Rule
    capital: float
    plan: str

    def to_dict(self) -> dict:
        return {
            **self.params.to_dict(),
            "rule": asdict(self.rule),
            "capital": self.capital,
            "plan": self.plan,
        }


def study(
    market: Market,
    start: pd.Timestamp,
    rf: pd.Series,
    capital: float,
    plans: tuple[Plan, ...] = PLANS,
    rules: tuple[Rule, ...] = RULES,
    log: bool = False,
) -> list[dict]:
    """每条规则在一个账户大小上、每套费率下各跑一遍。返回一行一条规则。"""
    ideal = simulate(market, RULES[0], start).weights
    rows = []
    for rule in rules:
        row: dict = {"rule": asdict(rule), "plans": {}}
        for plan in plans:
            out = simulate(market, rule, start, capital, plan)
            m = measure(out, rf, capital, ideal)
            row["plans"][plan.key] = m
            if log:
                from quant.report import log_trial

                keep = {k: v for k, v in m.items() if not np.isnan(v)}
                log_trial(
                    market.universe,
                    f"碎单：{rule.name}",
                    Logged(Params(), rule, capital, plan.key),
                    float("nan"),
                    out.returns,
                    keep,
                )
        rows.append(row)
    return rows


# ---------- 报告 ----------

OTHER_SIZES = (25_000, 250_000)
PERIODS = (("2007-05", "2012-12"), ("2013-01", "2019-12"), ("2020-01", "2030-12"))


def _pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def build(root=None) -> str:
    """跑清单上的每条规则，记账，写 reports/tradesize.md。返回报告的路径。"""
    import json
    from datetime import datetime

    from quant import data
    from quant.backtest import run
    from quant.data import ROOT
    from quant.paper import load_market, load_settings
    from quant.report import REPORTS, start_date, table

    root = root or ROOT
    settings = load_settings(root / "config" / "paper.toml")
    universe = data.load_universe(settings.universe, root / "config" / "universe.toml")
    market = load_market(universe, root / "data" / "daily")
    start = start_date(market.adj, universe, Params())
    rf = data.load_risk_free(market.adj.index, root / "data" / "daily")
    capital = settings.initial_cash
    flat = run(market.adj, market.targets, settings.cost_bps, start=start)
    flat_m = stats.summarize(flat.returns, rf)

    rows = study(market, start, rf, capital, log=True)
    main = []
    for r in rows:
        f, t = r["plans"]["fixed"], r["plans"]["tiered"]
        main.append(
            [
                r["rule"]["name"],
                f"{f['trades_per_year']:.0f}",
                f"{f['median_trade']:,.0f}",
                f"{f['annual_turnover']:.1f}",
                _pct(f["cost_drag"]),
                _pct(f["cagr"]),
                f"{f['sharpe']:.2f}",
                _pct(t["cost_drag"]),
                _pct(t["cagr"]),
                _pct(f["gross_cagr"]),
                _pct(f["max_drawdown"], 1),
                _pct(f["drift"]),
            ]
        )
    header = [
        "规则",
        "一年几笔",
        "一笔的中位数（美元）",
        "年换手",
        "成本：固定",
        "净年化：固定",
        "夏普：固定",
        "成本：阶梯",
        "净年化：阶梯",
        "毛年化",
        "最大回撤",
        "仓位偏离",
    ]

    # 分三段：每条规则的净年化比基线多多少（固定费率）
    base_out = simulate(market, RULES[0], start, capital, PLANS[0])
    period_rows = []
    for rule in RULES[1:]:
        out = simulate(market, rule, start, capital, PLANS[0])
        cells = [rule.name]
        for a, b in PERIODS:
            mine = stats.summarize(out.returns.loc[a:b], rf)["cagr"]
            ref = stats.summarize(base_out.returns.loc[a:b], rf)["cagr"]
            cells.append(f"{(mine - ref) * 100:+.2f}")
        period_rows.append(cells)

    sized = {}
    for size in OTHER_SIZES:
        sized[size] = study(market, start, rf, size, log=True)
    size_rows = []
    for i, r in enumerate(rows):
        cells = [r["rule"]["name"]]
        for size in OTHER_SIZES:
            f, t = sized[size][i]["plans"]["fixed"], sized[size][i]["plans"]["tiered"]
            cells += [
                f"{f['trades_per_year']:.0f}",
                _pct(f["cost_drag"]),
                _pct(f["cagr"]),
                _pct(t["cagr"]),
            ]
        size_rows.append(cells)
    size_header = ["规则"]
    for size in OTHER_SIZES:
        label = f"{size / 1e4:g} 万"
        size_header += [
            f"{label}：一年几笔",
            f"{label}：成本（固定）",
            f"{label}：净年化（固定）",
            f"{label}：净年化（阶梯）",
        ]

    ledger = root / "trials.jsonl"
    n_trials = sum(1 for _ in ledger.open(encoding="utf-8")) if ledger.exists() else 0
    text = "\n\n".join(
        [
            "# 碎单研究：调仓规则和佣金",
            (
                f"生成于 {datetime.now().strftime('%Y-%m-%d %H:%M')}，由 `uv run quant tradesize` 写出，重跑会覆盖。"
                f"结论在 `碎单结论.md`（手写，不会被覆盖）。台账里现在一共 {n_trials} 条试验。"
            ),
            (
                f"标的池 `{universe.name}`，{start.date()} 到 {market.adj.index[-1].date()}。"
                f"账户大小固定为 {capital:,.0f} 美元，仓位变动取整成份数，佣金按 IBKR 公布的费率收"
                "（固定：每股 0.005 美元、每笔最低 1 美元；阶梯：每股 0.0035 美元、每笔最低 0.35 美元，交易所费没算）。"
                "规则清单是跑之前定好的。"
            ),
            (
                f"对照：不取整、成本按单边 {settings.cost_bps:g} 基点（原来的基线回测），"
                f"年化 {_pct(flat_m['cagr'])}，夏普 {flat_m['sharpe']:.2f}，最大回撤 {_pct(flat_m['max_drawdown'], 1)}。"
            ),
            f"## {capital / 1e4:g} 万美元的账户",
            table(main, header),
            (
                "成本是一年的佣金占账户的比例。毛年化是同一条仓位路径不扣成本的年化，用来看规则本身有没有改变策略。"
                "仓位偏离是每天各标的仓位和“不取整、不收成本的基线”之差的绝对值加起来，再对所有交易日取平均。"
            ),
            "## 分三段：净年化比基线多多少（百分点，固定费率）",
            table(period_rows, ["规则", *[f"{a} 到 {b[:4]}" for a, b in PERIODS]]),
            "## 别的账户大小",
            table(size_rows, size_header),
        ]
    )
    out_path = REPORTS / "tradesize.md"
    out_path.write_text(text + "\n", encoding="utf-8")
    (REPORTS / "tradesize.json").write_text(
        json.dumps(
            {"capital": capital, "start": str(start.date()), "rows": rows},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return str(out_path)
