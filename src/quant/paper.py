"""每日信号和模拟账户。不接券商，不下单。

每个交易日 d 收盘后做三件事，顺序和回测一致：
1. 前一个交易日清单里的单，按 d 日收盘价成交，另扣成本。持仓在 d 日除息的，分红记进现金。
2. 用 d 日及之前的价格算目标仓位（quant.strategy.target_weights），
   过缓冲带（quant.backtest.apply_buffer），换算成整数份数，这就是 d 日的清单。
3. 对账，两层：
   a. 用另一套单独写的代码（shadow）把账户从起始日按同样的规则重算一遍，净值和份数要和账户一分不差。
      对不上说明账户文件被动过、漏了或重复了成交、数据被改过，或者两套代码有一套写错了。
   b. 用回测引擎（不取整，按仓位比例算）从账户起始日重跑，看净值走开了多少。这一层只是参照。

模拟账户和回测有三处不一样，都是实际下单时躲不开的：
- 清单上的份数是按 d 日收盘价定的，到下一个交易日收盘成交时价格已经变了；回测是成交那一刻才算要交易多少。
- 份数取整。
- 模拟账户按实际收盘价记账，分红当天进现金；回测用复权价，相当于分红当天买回原标的。
这三处造成的差本来很小。加了最小成交金额之后会大一些：它是“过线才动”的规则，
取整的账户和不取整的回测一旦有一天一个动了一个没动，仓位会差上几百美元，要到下次过线才重新对齐。
用真实数据回放过，3 年里和回测的差最大到过 0.33%，63 个交易日里最多变过 0.36%、21 个交易日里最多 0.43%（2026 年 1 月白银大跌那几天）。
所以 b 的线放在 0.5%，真正管对错的是 a。
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quant import data, sessions
from quant.backtest import apply_buffer, run
from quant.data import ROOT, Universe
from quant.strategy import ANNUAL_DAYS, Params, Targets, daily_vol, target_weights

RECON_LIMIT = 0.005  # 和不取整的回测比，最近 RECON_WINDOW 个交易日里净值差的变化超过这个比例就标出来
RECON_WINDOW = 63
EXACT_TOL = (
    2e-6  # 和独立重放比，净值差超过起始金额的这个比例就算对不上（10 万美元是 0.2 美元）
)
DIVIDEND_EPS = (
    1e-5  # 复权系数的相对变动超过它才算分红；数据里非分红日的噪声在 3e-6 以内
)
PRICE_CHANGED = 1e-4  # 上次记下的收盘价和现在数据里同一天的价格差这么多，说明历史被改写
CHECK_BACK_DAYS = 14  # 首次运行时往回检查多少个自然日的数据是否齐全
WEEKDAYS = "一二三四五六日"

DISCLAIMER = (
    "这是模拟，不是下单建议。程序不接券商，不会下单；"
    "下面“要下的单”只记在模拟账户上，要不要照着做由你自己决定。"
)


class SignalError(RuntimeError):
    """出不了清单的情况：数据没到齐、状态文件和设置对不上等。模拟账户不会被改动。"""


@dataclass(frozen=True)
class Settings:
    universe: str
    initial_cash: float
    cost_bps: float
    closed_days: frozenset[date]
    min_trade: float = 0.0  # 要调的金额不到这么多美元就不下单


@dataclass(frozen=True)
class Market:
    universe: Universe
    adj: pd.DataFrame  # 复权收盘价，算信号和回测用
    close: pd.DataFrame  # 实际收盘价，模拟账户成交和估值用
    targets: Targets
    ann_vol: pd.DataFrame

    def until(self, day: pd.Timestamp) -> Market:
        """只留 day 及之前的数据。看板和每日记录用它保证不会用到那天之后的东西。"""
        return Market(
            universe=self.universe,
            adj=self.adj.loc[:day],
            close=self.close.loc[:day],
            targets=Targets(
                weight=self.targets.weight.loc[:day],
                band=self.targets.band.loc[:day],
                forecast=self.targets.forecast.loc[:day],
            ),
            ann_vol=self.ann_vol.loc[:day],
        )


@dataclass(frozen=True)
class Recon:
    start: pd.Timestamp  # 回测从哪天开始（账户起始日的下一个交易日）
    paper_nav: float
    backtest_nav: float
    diff: float  # 模拟账户 / 回测 - 1，最新一天
    change: float  # 最新一天的差比前一个交易日变了多少
    worst: float  # 起始以来绝对值最大的一天
    worst_date: pd.Timestamp
    drift: float = 0.0  # diff 在最近 RECON_WINDOW 个交易日里变了多少
    gap: float = 0.0  # 和独立重放比，净值差得最多的一天差多少美元
    shares_ok: bool = True  # 和独立重放比，份数一不一样
    tolerance: float = 0.0  # gap 的容差，美元

    @property
    def exact_ok(self) -> bool:
        return self.shares_ok and self.gap <= self.tolerance

    @property
    def ok(self) -> bool:
        return self.exact_ok and abs(self.drift) <= RECON_LIMIT

    @property
    def note(self) -> str:
        """一句话：过了说过在哪，没过说差在哪。"""
        if not self.exact_ok:
            what = (
                "份数不一样" if not self.shares_ok else f"净值差 {self.gap:,.2f} 美元"
            )
            return (
                f"账户和独立重放的对不上，{what}。"
                "多半是数据被改过，或者账户文件被动过、漏了或重复了成交"
            )
        if abs(self.drift) > RECON_LIMIT:
            return (
                f"和重放一分不差，但和不取整的回测在最近 {RECON_WINDOW} 个交易日里走开了 "
                f"{self.drift * 100:+.2f}%，超过 {RECON_LIMIT * 100:.1f}%"
            )
        return f"和独立重放一分不差；和不取整的回测差 {self.diff * 100:+.4f}%"


@dataclass(frozen=True)
class Outcome:
    path: Path
    summary: list[str]


def load_settings(path: Path) -> Settings:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return Settings(
        universe=raw["universe"],
        initial_cash=float(raw["initial_cash"]),
        cost_bps=float(raw["cost_bps"]),
        closed_days=frozenset(raw.get("closed_days", [])),
        min_trade=float(raw.get("min_trade", 0.0)),
    )


def load_market(
    universe: Universe, data_dir: Path, params: Params | None = None
) -> Market:
    params = params or Params()
    adj = data.load_prices(universe.tickers, data_dir)
    close = data.load_prices(universe.tickers, data_dir, column="close")
    return Market(
        universe=universe,
        adj=adj,
        close=close,
        targets=target_weights(adj, universe, params),
        ann_vol=daily_vol(adj, params.vol_span) * np.sqrt(ANNUAL_DAYS),
    )


def check_data(
    tickers: list[str],
    since: date,
    through: date,
    closed: frozenset[date],
    data_dir: Path,
) -> None:
    """since 到 through 之间的每个交易日，每只标的都要有数据，也不能有 through 之后的数据。"""
    need = [pd.Timestamp(d) for d in sessions.sessions_between(since, through, closed)]
    problems = []
    for t in tickers:
        path = data_dir / f"{t}.parquet"
        if not path.exists():
            problems.append(f"{t} 没有数据文件")
            continue
        idx = pd.read_parquet(path, columns=["close"]).index
        missing = [str(d.date()) for d in need if d not in idx]
        if missing:
            problems.append(
                f"{t} 缺 {'、'.join(missing)}（最后一天是 {idx[-1].date()}）"
            )
        elif idx[-1] > pd.Timestamp(through):
            problems.append(f"{t} 有 {through} 之后的数据（{idx[-1].date()}）")
    if problems:
        raise SignalError(
            f"数据没有更新到 {through}：" + "；".join(problems) + "。"
            "稍后重跑；如果那天是临时休市，把日期加进 config/paper.toml 的 closed_days。"
        )


# ---------- 模拟账户 ----------


def new_state(settings: Settings, market: Market, day: pd.Timestamp) -> dict:
    state = {
        "version": 1,
        "universe": settings.universe,
        "initial_cash": settings.initial_cash,
        "cost_bps": settings.cost_bps,
        "min_trade": settings.min_trade,
        "start_date": str(day.date()),
        "asof": str(day.date()),
        "cash": settings.initial_cash,
        "nav": settings.initial_cash,
        "shares": {t: 0 for t in market.universe.tickers},
        "last_close": _closes(market, day),
        "pending": {},
        "history": [
            {
                "date": str(day.date()),
                "nav": settings.initial_cash,
                "cash": settings.initial_cash,
                "cost": 0.0,
                "dividends": {},
                "fills": [],
                "late": False,
            }
        ],
    }
    state["pending"] = make_orders(state, market, day)
    return state


def _closes(market: Market, day: pd.Timestamp) -> dict[str, float]:
    row = market.close.loc[day]
    if row.isna().any():
        raise SignalError(
            f"{day.date()} 有标的没有收盘价：{list(row[row.isna()].index)}"
        )
    return {t: float(v) for t, v in row.items()}


def make_orders(state: dict, market: Market, day: pd.Timestamp) -> dict[str, int]:
    """day 收盘后的清单：标的 -> 买卖份数（正买负卖），不动的不列。

    要调的金额（取整之前）不到账户的 min_trade 就不下：佣金有每笔最低收费，单子太小不划算。
    """
    tickers = market.universe.tickers
    close = market.close.loc[day, tickers].to_numpy()
    shares = np.array([state["shares"][t] for t in tickers], dtype=float)
    nav = state["nav"]
    current = shares * close / nav
    wanted = apply_buffer(
        current,
        market.targets.weight.loc[day, tickers].to_numpy(),
        market.targets.band.loc[day, tickers].to_numpy(),
    )
    qty = np.round((wanted - current) * nav / close)
    qty = np.maximum(qty, -shares)  # 取整不能卖出比持有更多
    small = np.abs(wanted - current) * nav < state.get("min_trade", 0.0)
    qty = np.where(small, 0.0, qty)
    return {t: int(q) for t, q in zip(tickers, qty) if q != 0}


def implied_dividends(
    market: Market, prev: pd.Timestamp, day: pd.Timestamp
) -> pd.Series:
    """day 这天每份的分红，从复权系数（复权价 / 收盘价）的变动反推。没分红的为 0。"""
    factor = market.adj / market.close
    ratio = factor.loc[prev] / factor.loc[day]
    per_share = market.close.loc[prev] * (1.0 - ratio)
    return per_share.where((ratio - 1.0).abs() > DIVIDEND_EPS, 0.0).fillna(0.0)


def step(state: dict, market: Market, day: pd.Timestamp, late: bool) -> None:
    """把模拟账户从 state["asof"] 推进到下一个交易日 day。"""
    prev = pd.Timestamp(state["asof"])
    close = _closes(market, day)
    rate = state["cost_bps"] / 1e4
    cash = state["cash"]
    shares = dict(state["shares"])

    dividends = {}
    for t, per_share in implied_dividends(market, prev, day).items():
        if shares[t] and per_share:
            dividends[t] = shares[t] * float(per_share)
            cash += dividends[t]

    fills = []
    for t, qty in state["pending"].items():
        amount = qty * close[t]
        cost = abs(amount) * rate
        cash -= amount + cost
        shares[t] += qty
        fills.append(
            {
                "ticker": t,
                "shares": qty,
                "price": close[t],
                "amount": amount,
                "cost": cost,
            }
        )

    nav = cash + sum(shares[t] * close[t] for t in shares)
    if nav <= 0:
        raise SignalError(f"{day.date()} 模拟账户净值不为正，停止")
    state.update(
        asof=str(day.date()), cash=cash, nav=nav, shares=shares, last_close=close
    )
    state["history"].append(
        {
            "date": str(day.date()),
            "nav": nav,
            "cash": cash,
            "cost": sum(f["cost"] for f in fills),
            "dividends": dividends,
            "fills": fills,
            "late": late,
        }
    )
    state["pending"] = make_orders(state, market, day)


def advance(state: dict, market: Market, through: pd.Timestamp) -> int:
    """把账户推进到 through，返回处理了几个交易日。漏跑的日子按每天都跑过来补算。"""
    asof = pd.Timestamp(state["asof"])
    if asof > through:
        raise SignalError(
            f"模拟账户已经记到 {asof.date()}，比数据日期 {through.date()} 还晚"
        )
    for t, recorded in state["last_close"].items():
        now = float(market.close.loc[asof, t])
        if abs(now / recorded - 1.0) > PRICE_CHANGED:
            raise SignalError(
                f"{t} 在 {asof.date()} 的收盘价上次记的是 {recorded:.4f}，现在数据里是 {now:.4f}。"
                "可能是拆股或数据被改，模拟账户的份数对不上了，需要人工核对。"
            )
    days = market.close.index[
        (market.close.index > asof) & (market.close.index <= through)
    ]
    for day in days:
        step(state, market, day, late=day < through)
    return len(days)


def shadow(state: dict, market: Market) -> tuple[pd.Series, dict[str, int]]:
    """把账户从起始日按同一套规则重算一遍，返回每天的净值和最后的份数。

    故意不调用 step 和 make_orders：这是照着同一份规则另写的一套，整天整天地用数组算。
    两套各算各的，结果要一分不差，对账才有意义。
    """
    tickers = market.universe.tickers
    days = market.close.index
    days = days[
        (days >= pd.Timestamp(state["start_date"]))
        & (days <= pd.Timestamp(state["asof"]))
    ]
    close = market.close.loc[days, tickers].to_numpy()
    factor = (
        market.adj.loc[days, tickers] / market.close.loc[days, tickers]
    ).to_numpy()
    target = market.targets.weight.loc[days, tickers].to_numpy()
    band = market.targets.band.loc[days, tickers].to_numpy()
    rate = state["cost_bps"] / 1e4
    floor = state.get("min_trade", 0.0)
    cash = float(state["initial_cash"])
    held = np.zeros(len(tickers))
    order = np.zeros(len(tickers))
    path = []
    for i in range(len(days)):
        if i:
            # 除息：复权系数变了的那天，按前一天的收盘价反推每份分了多少
            ratio = factor[i - 1] / factor[i]
            paid = np.where(
                np.abs(ratio - 1.0) > DIVIDEND_EPS, close[i - 1] * (1.0 - ratio), 0.0
            )
            cash += float(np.nansum(held * paid))
            amount = order * close[i]
            cash -= float(amount.sum() + np.abs(amount).sum() * rate)
            held = held + order
        nav = cash + float(held @ close[i])
        path.append(nav)
        now = held * close[i] / nav
        move = np.clip(now, target[i] - band[i], target[i] + band[i]) - now
        order = np.maximum(np.round(move * nav / close[i]), -held)
        order = np.where(np.abs(move) * nav < floor, 0.0, order)
    return pd.Series(path, index=days), {
        t: int(q) for t, q in zip(tickers, held, strict=True)
    }


def reconcile(state: dict, market: Market) -> Recon | None:
    """对账。一是和独立重放（shadow）比，要一分不差；二是和回测引擎比，看走开了多少。

    回测从账户起始日的下一个交易日（第一次能成交的那天）重跑。
    """
    paper = pd.Series(
        {pd.Timestamp(h["date"]): h["nav"] for h in state["history"]}, dtype=float
    )
    if len(paper) < 2:
        return None
    start = paper.index[1]
    result = run(
        market.adj,
        market.targets,
        state["cost_bps"],
        start=start,
        min_trade=state.get("min_trade", 0.0),
        capital=state["initial_cash"],
    )
    backtest = state["initial_cash"] * (1.0 + result.returns).cumprod()
    diff = (
        paper.loc[start:] / backtest.reindex(paper.loc[start:].index) - 1.0
    ).dropna()
    worst_date = diff.abs().idxmax()
    replayed, held = shadow(state, market)
    off = (paper - replayed.reindex(paper.index)).abs()
    back = diff.iloc[-1 - RECON_WINDOW] if len(diff) > RECON_WINDOW else 0.0
    return Recon(
        drift=float(diff.iloc[-1] - back),
        gap=float(off.max()) if off.notna().all() else float("inf"),
        shares_ok=held == {t: int(q) for t, q in state["shares"].items()},
        tolerance=EXACT_TOL * state["initial_cash"],
        start=start,
        paper_nav=float(paper.iloc[-1]),
        backtest_nav=float(backtest.iloc[-1]),
        diff=float(diff.iloc[-1]),
        change=float(diff.iloc[-1] - (diff.iloc[-2] if len(diff) > 1 else 0.0)),
        worst=float(diff.loc[worst_date]),
        worst_date=worst_date,
    )


# ---------- 清单 ----------


def _day(d: pd.Timestamp | date) -> str:
    return f"{d:%Y-%m-%d}（周{WEEKDAYS[d.weekday()]}）"


def _money(x: float) -> str:
    return f"{x:,.2f}"


def _pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def _signed(x: float, digits: int = 2) -> str:
    return f"{x * 100:+.{digits}f}%"


def _table(
    header: list[str], rows: list[list[str]], left: tuple[int, ...] = (0,)
) -> str:
    """left 里的列左对齐（文字），其余右对齐（数字）。"""
    lines = [
        "| " + " | ".join(header) + " |",
        "|"
        + "|".join("---" if i in left else "---:" for i in range(len(header)))
        + "|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _reason(
    current: float,
    low: float,
    high: float,
    qty: int,
    forecast: float,
    nav: float = 0.0,
    floor: float = 0.0,
) -> str:
    if np.isnan(forecast):
        return "历史不够长，还没有信号"
    if qty > 0:
        return "低于不动区间，买到下沿"
    if qty < 0:
        why = "信号为 0，" if forecast == 0 else ""
        return f"{why}高于不动区间，卖到上沿"
    if low - 1e-12 <= current <= high + 1e-12:
        return (
            "信号为 0，空仓" if forecast == 0 and current == 0 else "在不动区间内，不动"
        )
    need = (low - current if current < low else current - high) * nav
    if need < floor:
        return f"出了不动区间，要调的 {need:,.0f} 美元不到 {floor:,.0f} 美元，不动"
    return "要调的不足 1 份，不动"


def render(
    state: dict, market: Market, recon: Recon | None, closed: frozenset[date]
) -> str:
    tickers = market.universe.tickers
    day = pd.Timestamp(state["asof"])
    today = state["history"][-1]
    idx = market.close.index
    before = idx[idx.get_loc(day) - 1]
    fill_day = sessions.next_session(day.date(), closed)
    nav, cash = state["nav"], state["cash"]
    cost_bps = state["cost_bps"]
    orders = state["pending"]
    close = market.close.loc[day]
    weight = market.targets.weight
    band = market.targets.band.loc[day]
    forecast = market.targets.forecast

    lines = [f"# 模拟清单 {day.date()}", "", f"> {DISCLAIMER}", ""]

    if recon is not None and not recon.ok:
        lines += [
            f"> **对账没过：{recon.note}。** 先查原因，再看下面的单。细节见“对账”一节。",
            "",
        ]
    skipped = 0
    for h in reversed(state["history"][:-1]):
        if not h["late"]:
            break
        skipped += 1
    if skipped:
        lines += [
            f"> 这之前有 {skipped} 个交易日没有运行。已经按每天都运行过补算了成交和净值，那几天没有单独出清单。",
            "",
        ]

    lines += [
        (
            f"数据截到 {_day(day)}收盘。下面的单按回测的约定在下一个交易日 {_day(fill_day)}收盘成交，"
            f"成交价用那天的收盘价，另扣单边 {cost_bps:g} 基点成本。"
        ),
        "",
        "## 账户",
        "",
        _table(
            ["", "金额（美元）"],
            [
                ["净值", _money(nav)],
                ["其中现金", f"{_money(cash)}（{_pct(cash / nav)}）"],
                [f"起始金额（{state['start_date']}）", _money(state["initial_cash"])],
                ["起始以来收益", _signed(nav / state["initial_cash"] - 1.0)],
                ["今天成交扣的成本", _money(today["cost"])],
                ["今天收到的分红", _money(sum(today["dividends"].values()))],
            ],
        ),
        "",
        "现金不计利息，和回测一致。",
        "",
        "## 今天成交的",
        "",
    ]
    if today["fills"]:
        lines += [
            f"上一份清单里的单，按 {day.date()} 收盘价成交：",
            "",
            _table(
                ["标的", "份数", "成交价", "金额", "成本"],
                [
                    [
                        f["ticker"],
                        f"{f['shares']:+d}",
                        f"{f['price']:.2f}",
                        _money(f["amount"]),
                        _money(f["cost"]),
                    ]
                    for f in today["fills"]
                ],
            ),
        ]
    elif len(state["history"]) == 1:
        lines.append("今天是模拟账户的起始日，还没有成交。")
    else:
        lines.append("上一份清单没有单，今天没有成交。")
    if today["dividends"]:
        paid = "，".join(f"{t} {_money(v)}" for t, v in today["dividends"].items())
        lines += ["", f"分红进现金：{paid}。"]

    rows = []
    buy = sell = 0.0
    for t in tickers:
        held = state["shares"][t]
        current = held * close[t] / nav
        target = float(weight.loc[day, t])
        low, high = max(target - band[t], 0.0), target + band[t]
        qty = orders.get(t, 0)
        amount = qty * close[t]
        buy += max(amount, 0.0)
        sell += max(-amount, 0.0)
        rows.append(
            [
                t,
                f"{close[t]:.2f}",
                str(held),
                _pct(current),
                _pct(target),
                f"{_pct(low)} 到 {_pct(high)}",
                f"{qty:+d}" if qty else "0",
                _money(amount) if qty else "",
                _reason(
                    current,
                    low,
                    high,
                    qty,
                    float(forecast.loc[day, t]),
                    nav,
                    state.get("min_trade", 0.0),
                ),
            ]
        )
    invested = 1.0 - cash / nav
    rows.append(
        [
            "合计",
            "",
            "",
            _pct(invested),
            _pct(float(weight.loc[day].sum())),
            "",
            "",
            _money(buy - sell) if orders else "",
            "",
        ]
    )
    cash_after = cash - (buy - sell) - (buy + sell) * cost_bps / 1e4
    lines += [
        "",
        "## 仓位和要下的单",
        "",
        _table(
            [
                "标的",
                "收盘价",
                "现有份数",
                "现有仓位",
                "目标仓位",
                "不动区间",
                "买卖份数",
                "金额",
                "原因",
            ],
            rows,
            left=(0, 8),
        ),
        "",
        (
            "仓位是占净值的比例。现有仓位在不动区间里就不交易，在外面就交易到最近的边界。"
            + (
                f"要调的金额不到 {state['min_trade']:,.0f} 美元的不下单（佣金有每笔最低收费，单子太小不划算）。"
                if state.get("min_trade")
                else ""
            )
            + "买卖份数正数是买、负数是卖，金额按今天收盘价估。"
        ),
        "",
    ]
    if orders:
        lines.append(
            f"共 {len(orders)} 笔：买入约 {_money(buy)} 美元，卖出约 {_money(sell)} 美元。"
            f"按今天收盘价估，成交后现金约 {_money(cash_after)} 美元。"
        )
    else:
        lines.append("今天没有要下的单。")
    if cash_after < 0 or cash < 0:
        lines += [
            "",
            "现金会是负数。回测允许总仓位在缓冲带内略超 100%，模拟账户照做；真实账户里这要用保证金，或者少买一点。",
        ]

    signal_rows = [
        [
            t,
            market.universe.asset_class[t],
            f"{forecast.loc[before, t]:.1f} → {forecast.loc[day, t]:.1f}",
            f"{_pct(market.ann_vol.loc[before, t], 1)} → {_pct(market.ann_vol.loc[day, t], 1)}",
            f"{_pct(float(weight.loc[before, t]))} → {_pct(float(weight.loc[day, t]))}",
        ]
        for t in tickers
    ]
    lines += [
        "",
        "## 信号和波动率",
        "",
        f"每格是前一个交易日（{before.date()}）→ 今天。",
        "",
        _table(
            ["标的", "类别", "趋势信号", "年化波动", "目标仓位"],
            signal_rows,
            left=(0, 1),
        ),
        "",
        (
            "趋势信号在 0 到 20 之间，10 是平均强度；只做多，趋势向下时记 0，目标仓位也是 0。"
            "目标仓位 = 风险预算 × 目标波动率 ÷ 这只标的的波动率 × 信号 ÷ 10，合计超过 100% 时等比例缩小。"
            "所以信号变强或波动变小，目标仓位变大。"
        ),
        "",
        "## 对账",
        "",
    ]
    if recon is None:
        lines.append("模拟账户还没有过成交日，没有可比的。下次运行开始对账。")
    else:
        verdict = "超过" if abs(recon.drift) > RECON_LIMIT else "没超过"
        lines += [
            (
                "第一层：另一套单独写的代码把账户从起始日按同样的规则重算了一遍，"
                + (
                    "净值和份数都对得上。"
                    if recon.exact_ok
                    else f"**对不上**：{recon.note}。"
                )
            ),
            "",
            f"第二层：回测引擎（不取整）从 {recon.start.date()}（第一个成交日）重跑到 {day.date()}，起始金额和成本相同：",
            "",
            _table(
                ["", "净值（美元）"],
                [
                    ["模拟账户", _money(recon.paper_nav)],
                    ["回测", _money(recon.backtest_nav)],
                    ["差（模拟账户 ÷ 回测 − 1）", _signed(recon.diff, 4)],
                ],
            ),
            "",
            (
                f"这个差最近 {RECON_WINDOW} 个交易日里变了 {_signed(recon.drift, 4)}，{verdict} {_pct(RECON_LIMIT, 1)} 的线；"
                f"比前一个交易日变了 {_signed(recon.change, 4)}。"
                f"起始以来差得最多的一天是 {recon.worst_date.date()}，{_signed(recon.worst, 4)}。"
            ),
            "",
            (
                "第二层两边本来就有差别：清单上的份数是前一天定的、取了整，分红进现金而不是买回原标的；"
                "有最小成交金额时，两边偶尔一个动了一个没动，仓位会差几百美元，到下次过线才对齐。"
                "用真实数据回放过，这个差 3 年里最大到过 0.33%，有正有负。所以第二层只是参照，管对错的是第一层。"
            ),
        ]
    return "\n".join(lines) + "\n"


# ---------- 入口 ----------


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def run_signal(
    now: datetime | None = None,
    root: Path = ROOT,
    fetcher: Callable[[str, str], pd.DataFrame] = data.fetch,
) -> Outcome:
    """更新数据、推进模拟账户、对账、写清单。出不了清单时抛 SignalError，不改任何状态。"""
    settings = load_settings(root / "config" / "paper.toml")
    universe = data.load_universe(settings.universe, root / "config" / "universe.toml")
    not_listed = [t for t in universe.tickers if t.endswith("-USD")]
    if not_listed:
        raise SignalError(f"模拟账户只支持交易所上市的标的，标的池里有 {not_listed}")
    data_dir = root / "data" / "daily"
    state_path = root / "paper" / "state.json"

    state = None
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for key in ("universe", "initial_cash", "cost_bps", "min_trade"):
            if state.get(key, 0.0) != getattr(settings, key):
                raise SignalError(
                    f"config/paper.toml 里的 {key}（{getattr(settings, key)}）和模拟账户建立时的"
                    f"（{state.get(key, 0.0)}）不一样。改回去，或者把 paper/ 挪走重新开始。"
                )

    through_date = sessions.last_finished_session(now, settings.closed_days)
    through = pd.Timestamp(through_date)
    updated = data.update(universe.tickers, through, data_dir, fetcher)
    since = (
        date.fromisoformat(state["asof"])
        if state
        else through_date - pd.Timedelta(days=CHECK_BACK_DAYS)
    )
    check_data(universe.tickers, since, through_date, settings.closed_days, data_dir)

    market = load_market(universe, data_dir)
    if market.close.index[-1] != through:
        raise SignalError(
            f"数据最后一天是 {market.close.index[-1].date()}，不是 {through_date}"
        )

    if state is None:
        state = new_state(settings, market, through)
        progress = f"新建模拟账户，起始金额 {_money(settings.initial_cash)} 美元"
    else:
        n = advance(state, market, through)
        progress = (
            f"模拟账户推进了 {n} 个交易日"
            if n
            else "模拟账户已经记到这一天，没有重复成交"
        )
    recon = reconcile(state, market)
    text = render(state, market, recon, settings.closed_days)

    _write_text(state_path, json.dumps(state, ensure_ascii=False, indent=1) + "\n")
    out = root / "paper" / "orders" / f"{through_date}.md"
    _write_text(out, text)

    changed = {t: how for t, how in updated.items() if how != "已是最新"}
    summary = [
        f"数据日期 {through_date}。"
        + (
            "数据：" + "；".join(f"{t} {how}" for t, how in changed.items())
            if changed
            else "数据已是最新。"
        ),
        progress
        + f"。净值 {_money(state['nav'])} 美元，清单上 {len(state['pending'])} 笔单。",
    ]
    if recon is None:
        summary.append("对账：还没有成交日，没有可比的。")
    else:
        flag = "" if recon.ok else "没过，清单顶部已标出。"
        summary.append(f"对账：{flag}{recon.note}。")
    return Outcome(path=out, summary=summary)
