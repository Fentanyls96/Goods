"""成交成本：回测里假设的单边 5 基点，和按公开费率、采样到的买卖价差算出来的比。

Rob Carver 的成本报告拿三样东西和配置里的成本比：下单前看到的半个买卖价差、
实际成交相对中间价付出去的、定时采样的半个价差，取最差的一个。
我们没接券商，没有真实成交，能做的是其中两样：

1. 佣金：IBKR 官网公布的美股费率（固定、阶梯两种），套到模拟账户的成交上，
   再套到回测里的每一笔交易上。佣金有每笔最低收费，所以成本占成交金额的比例和一笔的大小有关：
   账户越小、单子越碎，比例越高。回测里按固定比例扣成本，看不出这一点。
2. 买卖价差：交易时段里定时去拿每只标的的买一价、卖一价，记下来，取中位数的一半。
   quant serve 开着的时候每 5 分钟采一次，quant costs --sample 可以手动采一次。

做不了的：真实成交相对中间价的滑点。那要接了券商（券商的模拟账户也行）才有。

只读模拟账户和本地日线，联网只去拿买卖报价，请求里只有标的代码。采到的报价记在 paper/spreads.csv。
"""

from __future__ import annotations

import csv
import math
import threading
import urllib.parse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quant import sessions, stats
from quant.backtest import run
from quant.paper import Market
from quant.risk import CLASS_NAMES

SPREADS = "spreads.csv"  # paper/ 下面，一行一个报价：时间戳、标的、买一、卖一
SAMPLE_EVERY = 300.0  # 实时服务多久采一次价差（秒）
OPEN_SKIP_MINUTES = 15  # 开盘头这么多分钟不采：那会儿价差比平时宽，也不是下单的时候
MAX_SPREAD = 0.02  # 价差超过 2% 的当成坏报价，不记
MIN_SAMPLES = 20  # 一只标的采到这么多个报价，价差的数才算数
WORKERS = 5
QUOTE_URL = "https://api.nasdaq.com/api/quote/{ticker}/info"
SIZES = (10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000)


@dataclass(frozen=True)
class Plan:
    key: str
    name: str
    per_share: float  # 每股多少美元
    minimum: float  # 每笔最低收多少
    cap: float  # 每笔最多收成交金额的多少


# IBKR 官网“Commissions - Stocks”页，美国，月成交 30 万股以内那一档。FEES_CHECKED 是哪天看的。
# 阶梯另收交易所费和清算费，按成交的交易所不同，这里没算；所以阶梯那一列是偏低的。
PLANS = (
    Plan("fixed", "IBKR Pro 固定", 0.005, 1.00, 0.01),
    Plan("tiered", "IBKR Pro 阶梯", 0.0035, 0.35, 0.01),
)
SEC_FEE = 0.0000206  # 美国证监会的交易费，只在卖出时收，按卖出金额
FEES_SOURCE = "https://www.interactivebrokers.com/en/pricing/commissions-stocks.php"
FEES_CHECKED = "2026-11-25"


def _num(x: float, digits: int = 4) -> float | None:
    if x is None or math.isnan(x) or math.isinf(x):
        return None
    return round(float(x), digits)


# ---------- 佣金 ----------


def commission(shares: np.ndarray | float, price: np.ndarray | float, plan: Plan):
    """一笔交易的佣金加监管费（美元）。shares 正买负卖；0 份不收。可以传数组。

    每股收 per_share，不到 minimum 按 minimum 收，但不超过成交金额的 cap。卖出另加证监会的费。
    """
    shares = np.asarray(shares, dtype=float)
    value = np.abs(shares) * np.asarray(price, dtype=float)
    fee = np.minimum(
        np.maximum(np.abs(shares) * plan.per_share, plan.minimum), value * plan.cap
    )
    fee = fee + np.where(shares < 0, value * SEC_FEE, 0.0)
    return np.where(shares == 0, 0.0, fee)


def fills_cost(state: dict) -> dict:
    """模拟账户已经成交的那些单：账上按假设扣了多少，按公开费率会扣多少。"""
    fills = [f for h in state["history"] for f in h["fills"]]
    out = {
        "n": len(fills),
        "traded": _num(sum(abs(f["amount"]) for f in fills), 2),
        "assumed": _num(sum(f["cost"] for f in fills), 2),
    }
    for plan in PLANS:
        out[plan.key] = _num(
            sum(float(commission(f["shares"], f["price"], plan)) for f in fills), 2
        )
    return out


# ---------- 按账户大小把这套规则从头走一遍 ----------


def replay(
    market: Market, start: pd.Timestamp, capital: float, min_trade: float = 0.0
) -> dict:
    """账户一直是 capital 这么大时，这套规则每天会下哪些单、各套费率收多少。

    下单的算法和模拟账户一样（quant.paper.make_orders）：当天收盘按目标仓位和不动区间算出整数份数，
    下一个交易日收盘成交，一份也下。不一样的只有一处：账户大小固定，不随盈亏滚动。
    要回答的是“这么大的账户按这套规则交易，成本占成交金额多少”，所以不让净值漂走。
    """
    tickers = market.universe.tickers
    days = market.close.index[market.close.index >= start]
    close = market.close.loc[days, tickers].to_numpy()
    target = market.targets.weight.loc[days, tickers].fillna(0.0).to_numpy()
    band = market.targets.band.loc[days, tickers].fillna(0.0).to_numpy()
    held = np.zeros(len(tickers))
    pending = np.zeros(len(tickers))
    filled = np.zeros_like(close)
    for i in range(len(days)):
        px = close[i]
        filled[i] = pending
        held = held + pending
        listed = ~np.isnan(px)
        current = np.where(listed, held * np.nan_to_num(px) / capital, 0.0)
        wanted = np.clip(current, target[i] - band[i], target[i] + band[i])
        with np.errstate(invalid="ignore", divide="ignore"):
            qty = np.round((wanted - current) * capital / px)
        pending = np.where(listed, np.maximum(np.nan_to_num(qty), -held), 0.0)
        pending = np.where(np.abs(wanted - current) * capital < min_trade, 0.0, pending)

    price = np.nan_to_num(close)
    value = np.abs(filled) * price
    done = filled != 0
    years = len(days) / stats.TRADING_DAYS
    total = float(value.sum())
    out: dict = {
        "capital": capital,
        "years": years,
        "end": days[-1],
        "trades": int(done.sum()),
        "per_year": _num(done.sum() / years, 1),
        "traded": total,
        "turnover": _num(total / capital / years),  # 一年成交金额是账户的多少倍
        "median_value": _num(float(np.median(value[done])), 0) if total else None,
        "fees": {},
        "filled": pd.DataFrame(filled, index=days, columns=tickers),
        "value_by_ticker": pd.Series(value.sum(axis=0), index=tickers),
        "count_by_ticker": pd.Series(done.sum(axis=0), index=tickers),
        "median_by_ticker": pd.Series(
            [
                float(np.median(v[d])) if d.any() else float("nan")
                for v, d in zip(value.T, done.T, strict=True)
            ],
            index=tickers,
        ),
    }
    for plan in PLANS:
        fee = commission(filled, price, plan)
        floor = (np.abs(filled) * plan.per_share < plan.minimum) & done
        out["fees"][plan.key] = {
            "bps": _num(fee.sum() / total * 1e4, 2) if total else None,
            "drag": _num(fee.sum() / capital / years, 6),  # 一年占账户多少
            "at_minimum": _num(floor.sum() / max(out["trades"], 1), 3),
            "by_ticker": pd.Series(fee.sum(axis=0), index=tickers),
        }
    return out


# ---------- 买卖价差采样 ----------


def quote_url(ticker: str, asset: str) -> str:
    return (
        QUOTE_URL.format(ticker=urllib.parse.quote(ticker))
        + "?"
        + urllib.parse.urlencode({"assetclass": asset})
    )


def _price(text: object) -> float | None:
    try:
        return float(str(text).replace("$", "").replace(",", ""))
    except ValueError:
        return None


def parse_quote(raw: object) -> dict | None:
    """Nasdaq 接口的返回 -> 买一、卖一。没开盘、没有报价、买卖价倒挂的都不要。"""
    try:
        data = raw["data"]  # type: ignore[index]
        main = data["primaryData"]
        bid, ask = _price(main["bidPrice"]), _price(main["askPrice"])
    except KeyError, TypeError:
        return None
    if data.get("marketStatus") != "Open" or not bid or not ask:
        return None
    if bid <= 0 or ask <= bid or (ask - bid) / ((ask + bid) / 2) > MAX_SPREAD:
        return None
    return {"bid": bid, "ask": ask}


def fetch_quote(ticker: str) -> dict | None:
    """去拿一只标的现在的买一、卖一。ETF 和信托在那边分属两类，挨个试。"""
    from quant.sources import Http

    http = Http()
    for asset in ("etf", "stocks"):
        raw = http.get(quote_url(ticker, asset))
        if isinstance(raw, dict) and raw.get("data"):
            return parse_quote(raw)
    return None


_write_lock = threading.Lock()


def should_sample(now: datetime, closed: frozenset = frozenset()) -> bool:
    """现在该不该采：正常交易时段里，开盘头 OPEN_SKIP_MINUTES 分钟除外。"""
    local = now.astimezone(sessions.NEW_YORK)
    if not sessions.is_session(local.date(), closed):
        return False
    minutes = local.hour * 60 + local.minute
    return 9 * 60 + 30 + OPEN_SKIP_MINUTES <= minutes < 16 * 60


def take_sample(
    root: Path,
    tickers: list[str],
    fetcher: Callable[[str], dict | None] | None = None,
    now: float | None = None,
) -> list[dict]:
    """每只标的拿一次报价，记进 paper/spreads.csv。返回这次记下的。拿不到的跳过。"""
    fetcher = fetcher or fetch_quote
    when = datetime.now().timestamp() if now is None else now

    def pull(ticker: str) -> dict | None:
        try:
            return fetcher(ticker)
        except Exception:  # noqa: BLE001 外面的接口，断了、改了格式都只当这次没采到
            return None

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        got = dict(zip(tickers, pool.map(pull, tickers), strict=True))
    rows = [
        {"time": int(when), "ticker": t, "bid": q["bid"], "ask": q["ask"]}
        for t, q in got.items()
        if q
    ]
    if rows:
        path = root / "paper" / SPREADS
        path.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock, path.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(
                [r["time"], r["ticker"], r["bid"], r["ask"]] for r in rows
            )
    return rows


def read_samples(root: Path) -> pd.DataFrame:
    """采到的全部报价：time、ticker、bid、ask、half（半个价差占中间价的比例）。坏行跳过。"""
    path = root / "paper" / SPREADS
    rows = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for line in csv.reader(f):
                try:
                    when, ticker, bid, ask = (
                        int(line[0]),
                        line[1],
                        float(line[2]),
                        float(line[3]),
                    )
                except ValueError, IndexError:
                    continue
                if bid > 0 and ask > bid:
                    rows.append((when, ticker, bid, ask))
    frame = pd.DataFrame(rows, columns=["time", "ticker", "bid", "ask"])
    frame["half"] = (frame["ask"] - frame["bid"]) / (frame["ask"] + frame["bid"])
    return frame


def spread_stats(root: Path, tickers: list[str]) -> dict:
    """每只标的采到多少个报价、半个价差的中位数和偏宽的时候（九成的时候不超过它）是多少基点。"""
    frame = read_samples(root)
    rows = {}
    for ticker in tickers:
        own = frame[frame["ticker"] == ticker]
        if own.empty:
            rows[ticker] = {"n": 0, "half_bps": None, "wide_bps": None, "enough": False}
            continue
        rows[ticker] = {
            "n": len(own),
            "half_bps": _num(float(own["half"].median()) * 1e4, 2),
            "wide_bps": _num(float(own["half"].quantile(0.9)) * 1e4, 2),
            "enough": len(own) >= MIN_SAMPLES,
        }
    days = {datetime.fromtimestamp(t, sessions.NEW_YORK).date() for t in frame["time"]}
    return {
        "samples": len(frame),
        "rounds": int(frame["time"].nunique()),
        "days": len(days),
        "first": int(frame["time"].min()) if len(frame) else None,
        "last": int(frame["time"].max()) if len(frame) else None,
        "min_samples": MIN_SAMPLES,
        "rows": rows,
    }


# ---------- 汇总 ----------


def report(
    root: Path, state: dict, market: Market, start: str | None, base_cagr: float | None
) -> dict:
    """成本报告。start 是长期回测从哪天开始（看板算好的），没有就不做重放。"""
    tickers = market.universe.tickers
    assumed = float(state["cost_bps"])
    capital = float(state["initial_cash"])
    spread = spread_stats(root, tickers)
    out: dict = {
        "assumed_bps": assumed,
        "capital": capital,
        "plans": [asdict(p) for p in PLANS],
        "sec_fee_bps": SEC_FEE * 1e4,
        "fees_source": FEES_SOURCE,
        "fees_checked": FEES_CHECKED,
        "fills": fills_cost(state),
        "spread": {k: v for k, v in spread.items() if k != "rows"},
        "replay": None,
        "sizes": [],
        "rows": [],
        "all_in": None,
        "cagr": None,
        "verdict": None,
    }
    if start is None:
        return out
    first = pd.Timestamp(start)
    floor = float(state.get("min_trade", 0.0))
    out["min_trade"] = floor
    mine = replay(market, first, capital, floor)
    share = mine["value_by_ticker"] / mine["traded"] if mine["traded"] else None
    years = mine["years"]

    measured = [t for t in tickers if spread["rows"][t]["half_bps"] is not None]
    half = None
    if share is not None and measured:
        # 按各标的在成交金额里的占比加权；没采到的标的不算，权重在采到的里面重新分
        weight = share[measured] / share[measured].sum()
        half = float(sum(weight[t] * spread["rows"][t]["half_bps"] for t in measured))
    out["spread"]["half_bps"] = _num(half, 2)
    out["spread"]["covered"] = len(measured)
    out["spread"]["enough"] = sum(1 for t in tickers if spread["rows"][t]["enough"])

    out["replay"] = {
        "start": start,
        "end": str(mine["end"].date()),
        "years": _num(years, 1),
        "per_year": mine["per_year"],
        "turnover": mine["turnover"],
        "median_value": mine["median_value"],
        "assumed_drag": _num(mine["traded"] * assumed / 1e4 / capital / years, 6),
        "fees": {
            k: {x: v[x] for x in ("bps", "drag", "at_minimum")}
            for k, v in mine["fees"].items()
        },
    }
    for size in SIZES:
        at = mine if size == capital else replay(market, first, size, floor)
        out["sizes"].append(
            {
                "capital": size,
                "per_year": at["per_year"],
                "median_value": at["median_value"],
                **{k: v["bps"] for k, v in at["fees"].items()},
            }
        )
    for t in tickers:
        value = float(mine["value_by_ticker"][t])
        row = {
            "ticker": t,
            "cls": CLASS_NAMES.get(
                market.universe.asset_class[t], market.universe.asset_class[t]
            ),
            "per_year": _num(float(mine["count_by_ticker"][t]) / years, 1),
            "median_value": _num(float(mine["median_by_ticker"][t]), 0),
            **spread["rows"][t],
        }
        for plan in PLANS:
            fee = float(mine["fees"][plan.key]["by_ticker"][t])
            row[plan.key] = _num(fee / value * 1e4, 2) if value else None
        out["rows"].append(row)

    # 两种下单方式：收盘竞价只付佣金；盘中吃对手价再加半个价差
    fees = {k: v["bps"] for k, v in mine["fees"].items()}
    out["all_in"] = {
        "close": fees,
        "cross": None
        if half is None
        else {k: _num(v + half, 2) for k, v in fees.items()},
    }
    worst = max(v for v in fees.values() if v is not None) + (half or 0.0)
    again = run(
        market.adj,
        market.targets,
        worst,
        start=first,
        min_trade=floor,
        capital=capital,
    )
    out["cagr"] = {
        "assumed_bps": assumed,
        "measured_bps": _num(worst, 2),
        "assumed": base_cagr,
        "measured": _num(stats.summarize(again.returns, again.returns * 0.0)["cagr"]),
    }
    out["verdict"] = verdict(out)
    return out


def verdict(out: dict) -> dict:
    """一句话：假设的成本够不够。拿最贵的一种算法（固定费率，盘中吃对手价）和假设比。"""
    assumed, worst = out["assumed_bps"], out["cagr"]["measured_bps"]
    cheap = min(v for v in out["all_in"]["close"].values() if v is not None)
    spread = out["spread"]
    note = (
        f"价差采到 {spread['samples']} 个报价"
        if spread["samples"]
        else "还没采到买卖价差，这里只算了佣金"
    )
    basis = "按公开费率和采到的价差算" if spread["samples"] else "只按公开费率算"
    if worst > assumed:
        return {
            "level": "warn",
            "title": f"假设的 {assumed:g} 基点偏低",
            "detail": f"{basis}，一笔的成本在 {cheap:.1f} 到 {worst:.1f} 基点之间，"
            f"最贵的算法比假设高。{note}",
        }
    return {
        "level": "ok",
        "title": f"假设的 {assumed:g} 基点够用",
        "detail": f"{basis}，一笔的成本在 {cheap:.1f} 到 {worst:.1f} 基点之间，"
        f"都不超过假设。{note}",
    }
