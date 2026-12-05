"""数据质量检查：进到决定里的日线对不对。

信号、仓位、对账全都从 data/daily/ 里的日线算出来，日线错了后面全错，而且错得不声不响。
这里查四件事：

1. 日线本身：缺不缺天、有没有多出来的天、日期乱不乱、价格是不是正数、复权系数走得对不对、
   最近几天的收盘价是不是一动不动。
2. 尖峰：某天的涨跌是平时的很多倍。做法照 Rob Carver 的 pysystemtrade：
   当天涨跌的绝对值除以它的指数加权平均（span 500），超过 8 倍算尖峰（他的默认值 max_price_spike=8）。
   他用价差，这里用百分比涨跌，因为 ETF 二十多年里价格水平变了好几倍。
3. 第二来源：最近几天的收盘价拿另一个来源（Nasdaq 网站的公开接口）再对一遍。
   Carver 遇到尖峰是停下来等人去别的来源核对；这里把“去别的来源核对”每天自动做掉，
   两个来源一致的尖峰当成真行情，不拦。
4. 改动：每日记录里记的是当时看到的收盘价、信号、波动率、目标仓位和清单，拿它和现在的数据重算的比。
   对不上说明数据源过后改了历史；清单都不一样了，说明当时的决定是按后来被改掉的数据做的。

报出来的问题分两种。日线缺天、价格不是正数这类是数据坏了，要重拉。
尖峰、两个来源对不上、和当时记的不一样，是要人去看一眼的：核对过没问题，
运行 quant data --accept 记成“看过了”，之后不再报（相当于 Carver 流程里人工核对后选接受）。

只读日线和每日记录，联网只去拿第二来源的收盘价，请求里只有标的代码。
结果存在 paper/quality.json，看板和体检读它，不会每开一次页面就去联网。
这里只报不拦：发现问题不会停掉当天的信号，模拟账户照常往前走。
"""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from quant import history
from quant.paper import Market, make_orders

REPORT = "quality.json"  # paper/ 下面，quant daily 每跑一次重写
ACK = "quality-ack.json"  # paper/ 下面，人看过、认可了的问题
SPIKE = 8.0  # 当天涨跌是平时的多少倍算尖峰。Carver 的默认值
SPIKE_SPAN = 500  # “平时”怎么算：涨跌绝对值的指数加权平均，span 取他源码里的 500
SPIKE_MIN_DAYS = 60  # 上市不到这么多天的不查尖峰，平均值还不稳
RECENT = 5  # 尖峰和第二来源看最近几个交易日
FLAT_DAYS = 4  # 最近连着这么多天收盘价一模一样，当成数据停了（历史上最长是 3 天）
FACTOR_EPS = 1e-5  # 复权系数的噪声，和 paper.DIVIDEND_EPS 一个量级
SECOND_RTOL = 0.001  # 两个来源的收盘价差超过千分之一算对不上
SECOND_URL = "https://api.nasdaq.com/api/quote/{ticker}/historical"
SECOND_WORKERS = 5
SECOND_TRIES = 2
# 每日记录和重算的比，差多少算改了。记录里存的是四舍五入后的数，容差要盖住舍入
TOL = {"close": 1e-4, "forecast": 0.05, "vol": 0.002, "target": 1e-4}
FIELD_NAMES = {
    "close": "收盘价",
    "forecast": "趋势信号",
    "vol": "年化波动",
    "target": "目标仓位",
}
MAX_LIST = 40  # 每类问题最多列多少条


def item(key: str, level: str, title: str, detail: str = "") -> dict:
    return {"key": key, "level": level, "title": title, "detail": detail}


# ---------- 日线本身 ----------


def calendar(frames: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """交易日历：当时已上市的标的里至少一半有数据的日子。

    不用规则算的日历，是因为历史上的临时休市（2001 年 9 月、2012 年飓风）规则算不出来。
    """
    days = pd.DatetimeIndex(sorted(set().union(*[f.index for f in frames.values()])))
    have = pd.Series(0, index=days)
    listed = pd.Series(0, index=days)
    for f in frames.values():
        have.loc[f.index.unique()] += 1
        listed.loc[days >= f.index.min()] += 1
    return days[have * 2 >= listed]


def spike_ratio(prices: pd.Series) -> pd.Series:
    """每天的涨跌是之前平均涨跌的多少倍。平均只用那天之前的数据。"""
    change = prices.pct_change().abs()
    usual = change.ewm(span=SPIKE_SPAN, min_periods=SPIKE_MIN_DAYS).mean().shift(1)
    return change / usual


def check_bars(ticker: str, df: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    """一只标的的日线查一遍。days 是交易日历。返回这只标的的一行，问题列在 problems 里。"""
    problems: list[dict] = []

    def add(kind: str, text: str, when: pd.Timestamp | None = None) -> None:
        problems.append(
            {
                "ticker": ticker,
                "kind": kind,
                "date": None if when is None else str(when.date()),
                "text": text,
            }
        )

    idx = df.index
    if not idx.is_monotonic_increasing or idx.has_duplicates:
        add("order", "日期没有按顺序排，或者有重复的日子")
        df = df[~df.index.duplicated(keep="last")].sort_index()
        idx = df.index
    need = days[(days >= idx[0]) & (days <= idx[-1])]
    gaps = need.difference(idx)
    for d in gaps[:MAX_LIST]:
        add("gap", "缺这一天", d)
    extra = idx.difference(days)
    for d in extra[:MAX_LIST]:
        add("extra", "别的标的这天都没有数据，只有它有", d)

    prices = df[["open", "high", "low", "close", "adj_close"]]
    bad = prices.isna().any(axis=1) | (prices <= 0).any(axis=1)
    for d in idx[bad][:MAX_LIST]:
        add("value", "有空值，或者价格不是正数", d)
    clean = df[~bad]
    factor = clean["adj_close"] / clean["close"]
    # 复权系数只该往上走（每次分红把之前的价格再调低一点），也不该超过 1
    wrong = (factor.pct_change() < -FACTOR_EPS) | (factor > 1.0 + FACTOR_EPS)
    for d in clean.index[wrong][:MAX_LIST]:
        add("factor", "复权价和收盘价的关系不对", d)
    top = clean[["open", "close"]].max(axis=1)
    bottom = clean[["open", "close"]].min(axis=1)
    slack = clean["close"] * 1e-6
    ohlc = int(((clean["high"] < top - slack) | (clean["low"] > bottom + slack)).sum())
    zero_volume = int((df["volume"] <= 0).sum())

    close = clean["close"]
    flat = 1
    for i in range(len(close) - 1, 0, -1):
        if close.iloc[i] != close.iloc[i - 1]:
            break
        flat += 1
    if flat >= FLAT_DAYS:
        add("flat", f"最近 {flat} 个交易日收盘价一模一样", idx[-1])

    ratio = spike_ratio(clean["adj_close"])
    move = clean["adj_close"].pct_change()
    usual = move.abs().ewm(span=SPIKE_SPAN, min_periods=SPIKE_MIN_DAYS).mean()
    spikes = ratio[ratio > SPIKE]
    recent_days = set(days[days <= idx[-1]][-RECENT:])
    recent = [
        {
            "ticker": ticker,
            "date": str(d.date()),
            "move": round(float(move[d]), 6),
            "times": round(float(x), 1),
        }
        for d, x in spikes.items()
        if d in recent_days
    ]
    return {
        "ticker": ticker,
        "rows": len(df),
        "first": str(idx[0].date()),
        "last": str(idx[-1].date()),
        "gaps": len(gaps),
        "extra": len(extra),
        "bad_values": int(bad.sum()),
        "factor": int(wrong.sum()),
        "ohlc": ohlc,
        "zero_volume": zero_volume,
        "flat": flat,
        "usual_move": None
        if pd.isna(usual.iloc[-1])
        else round(float(usual.iloc[-1]), 6),
        "last_times": None
        if pd.isna(ratio.iloc[-1])
        else round(float(ratio.iloc[-1]), 1),
        "spikes_ever": len(spikes),
        "spikes": recent,
        "problems": problems,
    }


def load_frames(tickers: list[str], data_dir: Path) -> dict[str, pd.DataFrame]:
    return {t: pd.read_parquet(data_dir / f"{t}.parquet") for t in tickers}


# ---------- 第二来源 ----------


def second_url(ticker: str, asset: str, start: date, end: date) -> str:
    query = urllib.parse.urlencode(
        {"assetclass": asset, "fromdate": start, "todate": end, "limit": 40}
    )
    return SECOND_URL.format(ticker=urllib.parse.quote(ticker)) + "?" + query


def parse_second(raw: object) -> dict[str, float]:
    """Nasdaq 接口的返回 -> {日期: 收盘价}。没有这只标的或者格式不认识就是空的。"""
    try:
        rows = raw["data"]["tradesTable"]["rows"]  # type: ignore[index]
    except KeyError, TypeError:
        return {}
    out: dict[str, float] = {}
    for row in rows or []:
        try:
            day = datetime.strptime(row["date"], "%m/%d/%Y").date()
            out[str(day)] = float(str(row["close"]).replace("$", "").replace(",", ""))
        except KeyError, TypeError, ValueError:
            continue
    return out


def fetch_second(ticker: str, start: date, end: date) -> dict[str, float]:
    """从第二来源拿一只标的 start 到 end 的收盘价。ETF 和信托在那边分属两类，挨个试。"""
    from quant.sources import Http

    http = Http()
    for asset in ("etf", "stocks"):
        closes = parse_second(http.get(second_url(ticker, asset, start, end)))
        if closes:
            return closes
    return {}


def cross_check(
    frames: dict[str, pd.DataFrame],
    days: pd.DatetimeIndex,
    fetcher: Callable[[str, date, date], dict[str, float]],
) -> dict:
    """去第二来源拿最近 RECENT 个交易日的收盘价，和本地的比。拿不到不算错，记成没核对。"""
    window = days[-RECENT:]
    start, end = window[0].date(), window[-1].date()

    def pull(ticker: str) -> dict[str, float] | str:
        error = ""
        for _ in range(SECOND_TRIES):  # 那边偶尔超时，再试一次多半就好
            try:
                return fetcher(ticker, start - timedelta(days=3), end)
            except Exception as e:  # noqa: BLE001 第二来源是外面的接口，断了、改了格式都只当没核对
                error = f"{type(e).__name__}: {e}"[:160]
        return error

    # 那边的接口一次要两三秒，几只一起拿
    with ThreadPoolExecutor(max_workers=SECOND_WORKERS) as pool:
        fetched = dict(zip(frames, pool.map(pull, frames), strict=True))
    wanted = {str(d.date()) for d in window}
    rows = []
    for ticker, theirs in fetched.items():
        if isinstance(theirs, str):
            rows.append({"ticker": ticker, "theirs": {}, "error": theirs})
        else:
            kept = {d: c for d, c in theirs.items() if d in wanted}
            rows.append({"ticker": ticker, "theirs": kept})
    second = {
        "source": "Nasdaq",
        "start": str(start),
        "end": str(end),
        "tolerance": SECOND_RTOL,
        "rows": rows,
    }
    return compare(second, frames)


def compare(second: dict, frames: dict[str, pd.DataFrame]) -> dict:
    """拿存着的第二来源收盘价和现在的日线比。

    每次出报告都重新比，所以核对之后本地数据再变了也看得出来。
    """
    for row in second["rows"]:
        df = frames.get(row["ticker"])
        row.update(checked=0, diffs=[], worst=0.0)
        for day, other in sorted(row["theirs"].items()):
            d = pd.Timestamp(day)
            if df is None or d not in df.index:
                continue
            ours = float(df.loc[d, "close"])
            diff = ours / other - 1.0
            row["checked"] += 1
            row["worst"] = round(max(row["worst"], abs(diff)), 6)
            if abs(diff) > SECOND_RTOL:
                row["diffs"].append(
                    {
                        "date": day,
                        "ours": round(ours, 4),
                        "theirs": other,
                        "diff": round(diff, 6),
                    }
                )
        if row["diffs"]:
            row["status"] = "diff"
        elif row["checked"]:
            row["status"] = "ok"
        else:
            row["status"] = "error" if row.get("error") else "missing"
    return second


# ---------- 每日记录和重算的比 ----------


def revisions(journal: list[dict], state: dict, market: Market) -> dict:
    """每日记录里记的，和现在的数据重算的比。market 要是没截断过的全量数据。

    信号、波动率、目标仓位都只用当天及之前的数据算，所以现在重算某一天，
    用的还是那天之前的数据，只是数据本身可能被数据源改过了。
    """
    recorded = {row["date"]: row for row in journal}
    past = {p["asof"]: p for p in history.past_states(state)}
    changes: list[dict] = []
    orders: list[dict] = []
    checked = 0
    for day_text in sorted(recorded):
        row = recorded[day_text]
        day = pd.Timestamp(day_text)
        if day not in market.close.index or day_text not in past:
            continue
        checked += 1
        for ticker, was in row.get("tickers", {}).items():
            if ticker not in market.close.columns:
                continue
            now = {
                "close": market.close.loc[day, ticker],
                "forecast": market.targets.forecast.loc[day, ticker],
                "vol": market.ann_vol.loc[day, ticker],
                "target": market.targets.weight.loc[day, ticker],
            }
            for field, tol in TOL.items():
                old, new = was.get(field), now[field]
                if old is None or pd.isna(new):
                    continue
                new = float(new)
                gap = abs(new / old - 1.0) if field == "close" else abs(new - old)
                if gap > tol:
                    changes.append(
                        {
                            "date": day_text,
                            "ticker": ticker,
                            "field": field,
                            "was": old,
                            "now": round(new, 6),
                        }
                    )
        again = make_orders(past[day_text], market, day)
        if again != {t: q for t, q in row.get("orders", {}).items() if q}:
            orders.append(
                {"date": day_text, "was": row.get("orders", {}), "now": again}
            )
    return {
        "days": checked,
        "first": min(recorded) if recorded else None,
        "last": max(recorded) if recorded else None,
        "changed_days": len({c["date"] for c in changes} | {o["date"] for o in orders}),
        "changes": changes,
        "orders": orders,
    }


# ---------- 看过了的 ----------


def read_seen(root: Path) -> dict[str, str]:
    """人看过、认可了的问题：编号 -> 什么时候认可的。认可过的不再报。"""
    path = root / "paper" / ACK
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}


def _flagged(bars: list[dict], second: dict | None, revised: dict) -> list[dict]:
    """能被认可的问题：尖峰、两个来源对不上、和当时记的不一样。日线缺天这类要修，不能认可。"""
    out = [s for row in bars for s in row["spikes"]]
    out += [d for r in (second["rows"] if second else []) for d in r["diffs"]]
    return out + revised["changes"] + revised["orders"]


def _mark(
    bars: list[dict], second: dict | None, revised: dict, seen: dict[str, str]
) -> None:
    """给每个问题一个编号，标上看没看过。数据再被改一次，编号会变，会重新报。"""
    for row in bars:
        for s in row["spikes"]:
            s["id"] = f"spike|{s['ticker']}|{s['date']}"
    for r in second["rows"] if second else []:
        for d in r["diffs"]:
            d["id"] = f"second|{r['ticker']}|{d['date']}"
    for c in revised["changes"]:
        c["id"] = f"rev|{c['date']}|{c['ticker']}|{c['field']}|{c['now']}"
    for o in revised["orders"]:
        o["id"] = f"orders|{o['date']}|{json.dumps(o['now'], sort_keys=True)}"
    for thing in _flagged(bars, second, revised):
        thing["seen"] = thing["id"] in seen


def _fresh(things: list[dict]) -> list[dict]:
    return [t for t in things if not t["seen"]]


# ---------- 汇总 ----------

ACCEPT = "uv run quant data --accept"


def _spike_text(s: dict) -> str:
    return f"{s['ticker']} {s['date'][5:]} {s['move'] * 100:+.1f}%（平时的 {s['times']:.0f} 倍）"


def _seen_note(things: list[dict]) -> str:
    n = len(things) - len(_fresh(things))
    return f"；另有 {n} 处看过了" if n else ""


def summarize(
    bars: list[dict], second: dict | None, revised: dict, asof: str
) -> list[dict]:
    """把各项检查收成四行结论，和体检一个格式。看过了的问题不算。"""
    out = []
    problems = [p for row in bars for p in row["problems"]]
    if problems:
        names = sorted({p["ticker"] for p in problems})
        out.append(
            item(
                "bars",
                "warn",
                f"{len(names)} 只标的的日线有问题",
                "；".join(
                    f"{p['ticker']}{' ' + p['date'][5:] if p['date'] else ''} {p['text']}"
                    for p in problems[:4]
                )
                + (f"，共 {len(problems)} 处" if len(problems) > 4 else "")
                + "。多半要重拉：uv run quant download --universe 标的池",
            )
        )
    else:
        rows = sum(r["rows"] for r in bars)
        out.append(
            item(
                "bars",
                "ok",
                "日线齐全",
                f"{len(bars)} 只标的 {rows} 行，不缺天，价格和复权系数没有异常",
            )
        )

    status = {r["ticker"]: r for r in (second["rows"] if second else [])}
    diffs = [d | {"ticker": r["ticker"]} for r in status.values() for d in r["diffs"]]
    unchecked = [r["ticker"] for r in status.values() if not r["checked"]]
    if second is None:
        out.append(
            item("second", "idle", "第二来源还没核对", "quant daily 跑的时候核对")
        )
    elif _fresh(diffs):
        out.append(
            item(
                "second",
                "warn",
                f"两个来源的收盘价有 {len(_fresh(diffs))} 处对不上",
                "；".join(
                    f"{d['ticker']} {d['date'][5:]} 这边 {d['ours']:.2f}，{second['source']} {d['theirs']:.2f}"
                    for d in _fresh(diffs)[:3]
                )
                + f"。先看哪边对：这边错了要重拉数据，这边没错再运行 {ACCEPT}"
                + _seen_note(diffs),
            )
        )
    elif len(unchecked) == len(status):
        out.append(
            item(
                "second",
                "idle",
                "第二来源没拿到",
                f"{second['source']} 的接口这次没通，收盘价没有核对",
            )
        )
    else:
        out.append(
            item(
                "second",
                "ok",
                "两个来源的收盘价一致" if not diffs else "两个来源对不上的都看过了",
                f"{len(status) - len(unchecked)} 只标的最近 {RECENT} 天和 {second['source']} 对过"
                + (f"，{'、'.join(unchecked)} 没拿到" if unchecked else "")
                + _seen_note(diffs),
            )
        )

    spikes = [s for row in bars for s in row["spikes"]]
    for s in spikes:
        other = status.get(s["ticker"])
        # 第二来源那天的收盘价和这边一致，这个涨跌就是真的
        s["confirmed"] = bool(
            other
            and s["date"] in other["theirs"]
            and not any(d["date"] == s["date"] for d in other["diffs"])
        )
    loose = [s for s in spikes if not s["confirmed"]]
    if _fresh(loose):
        out.append(
            item(
                "spike",
                "warn",
                f"{len(_fresh(loose))} 处涨跌特别大，没有第二来源印证",
                "；".join(_spike_text(s) for s in _fresh(loose)[:3])
                + f"。先核对再看清单；是真行情就运行 {ACCEPT}"
                + _seen_note(loose),
            )
        )
    elif spikes:
        out.append(
            item(
                "spike",
                "ok",
                f"{len(spikes)} 处涨跌特别大，核对过了",
                "；".join(_spike_text(s) for s in spikes[:3])
                + ("。两个来源一致，是真行情" if not loose else "。人看过了"),
            )
        )
    else:
        biggest = max(
            (r for r in bars if r["last_times"] is not None),
            key=lambda r: r["last_times"],
            default=None,
        )
        out.append(
            item(
                "spike",
                "ok",
                f"最近 {RECENT} 天没有尖峰",
                f"{asof[5:]} 最大的是 {biggest['ticker']}，平时的 {biggest['last_times']:.1f} 倍；过 {SPIKE:.0f} 倍才算"
                if biggest
                else "",
            )
        )

    changed = revised["changes"] + revised["orders"]
    if not revised["days"]:
        out.append(item("revision", "idle", "还没有可比的每日记录", "记过一天之后才有"))
    elif _fresh(revised["orders"]):
        days = "、".join(o["date"][5:] for o in _fresh(revised["orders"])[:4])
        out.append(
            item(
                "revision",
                "warn",
                f"数据被改过，{len(_fresh(revised['orders']))} 天的清单会不一样",
                f"{days} 按现在的数据重算，清单和当时记的不同。弄清原因后运行 {ACCEPT}"
                + _seen_note(changed),
            )
        )
    elif _fresh(revised["changes"]):
        fresh = _fresh(revised["changes"])
        out.append(
            item(
                "revision",
                "warn",
                f"数据被改过，{len({c['date'] for c in fresh})} 天的数和当时记的不一样",
                f"共 {len(fresh)} 处，比如 {fresh[0]['ticker']} {fresh[0]['date'][5:]} 的"
                f"{FIELD_NAMES[fresh[0]['field']]}。清单没有变。看过之后运行 {ACCEPT}"
                + _seen_note(changed),
            )
        )
    else:
        out.append(
            item(
                "revision",
                "ok",
                "和当时记的一致" if not changed else "和当时记的不一样的都看过了",
                f"{revised['days']} 天的每日记录按现在的数据重算，"
                + (
                    "收盘价、信号、仓位、清单都对得上"
                    if not changed
                    else f"{len(changed)} 处不一样，都看过了"
                ),
            )
        )
    return out


def headline(checks: list[dict], notes: list[str] | tuple[str, ...] = ()) -> dict:
    """几行结论再收成体检上的一格。notes 是实时页上现价可疑的那几句。"""
    bad = [c for c in checks if c["level"] in ("warn", "fail")]
    if bad or notes:
        titles = [c["title"] for c in bad] + (["现价可疑"] if notes else [])
        details = [c["detail"] for c in bad] + list(notes)
        return item(
            "data",
            "warn",
            titles[0] if len(titles) == 1 else f"数据有 {len(titles)} 项要看",
            details[0] if len(titles) == 1 else "；".join(titles),
        )
    idle = [c["title"] for c in checks if c["level"] == "idle"]
    return item(
        "data",
        "ok",
        "数据没发现问题",
        "日线齐全，没有尖峰，和当时记的一致" + (f"；{'、'.join(idle)}" if idle else ""),
    )


def _examine(
    root: Path, state: dict, market: Market, second: dict | None
) -> tuple[list[dict], dict | None, dict, str]:
    tickers = market.universe.tickers
    frames = load_frames(tickers, root / "data" / "daily")
    days = calendar(frames)
    bars = [check_bars(t, frames[t], days) for t in tickers]
    revised = revisions(history.read_journal(root), state, market)
    asof = str(days[-1].date())
    if second is not None and second.get("end") != asof:
        second = None  # 上次核对的不是这一天的数据
    if second is not None:
        second = compare(second, frames)
    _mark(bars, second, revised, read_seen(root))
    return bars, second, revised, asof


def report(
    root: Path,
    state: dict,
    market: Market,
    second: dict | None = None,
    now: datetime | None = None,
) -> dict:
    """查一遍，返回整份报告。market 要是没截断过的全量数据。second 是 cross_check 的结果。"""
    bars, second, revised, asof = _examine(root, state, market, second)
    checks = summarize(bars, second, revised, asof)
    return {
        "asof": asof,
        "checked": (now or datetime.now(UTC))
        .astimezone(UTC)
        .isoformat(timespec="seconds"),
        "spike": SPIKE,
        "recent": RECENT,
        "flat_days": FLAT_DAYS,
        "checks": checks,
        "headline": headline(checks),
        "ok": all(c["level"] not in ("warn", "fail") for c in checks),
        "bars": [{k: v for k, v in row.items() if k != "problems"} for row in bars],
        "problems": [p for row in bars for p in row["problems"]][:MAX_LIST],
        "second": second,
        "revisions": {
            **revised,
            "changes_total": len(revised["changes"]),
            "changes": revised["changes"][-MAX_LIST:],
            "orders": revised["orders"][-MAX_LIST:],
        },
    }


def accept(
    root: Path, state: dict, market: Market, now: datetime | None = None
) -> list[str]:
    """把现在报出来的尖峰、对不上、和当时记的不一样都记成看过了。返回这次记了哪些。

    相当于 Carver 那套流程里人工核对之后选“接受这个价格”。日线缺天这类问题不在这里，要修数据。
    """
    bars, second, revised, _ = _examine(root, state, market, saved_second(root))
    stamp = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")
    seen = read_seen(root)
    added = []
    for thing in _flagged(bars, second, revised):
        if not thing["seen"] and not thing.get("confirmed"):
            seen[thing["id"]] = stamp
            added.append(thing["id"])
    if added:
        path = root / "paper" / ACK
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(seen, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
    return added


def read(root: Path) -> dict | None:
    """上次存的报告。文件不在或者坏了就是没有。"""
    path = root / "paper" / REPORT
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def write(root: Path, result: dict) -> Path:
    path = root / "paper" / REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def saved_second(root: Path) -> dict | None:
    """上次核对第二来源的结果，页面和体检用它，不重新联网。"""
    saved = read(root)
    return None if saved is None else saved.get("second")


def run(
    root: Path,
    state: dict,
    market: Market,
    fetcher: Callable[[str, date, date], dict[str, float]] | None = fetch_second,
    now: datetime | None = None,
) -> dict:
    """quant daily 用的：联网核对第二来源，查一遍，存盘。fetcher 传 None 就不联网。"""
    second = saved_second(root)
    if fetcher is not None:
        frames = load_frames(market.universe.tickers, root / "data" / "daily")
        second = cross_check(frames, calendar(frames), fetcher)
    result = report(root, state, market, second, now)
    write(root, result)
    return result


def for_root(
    root: Path,
    fetcher: Callable[[str, date, date], dict[str, float]] | None = None,
    now: datetime | None = None,
) -> dict:
    """自己读账户和全量数据再查。fetcher 不传就用上次核对第二来源的结果，不联网。"""
    from quant import data
    from quant.paper import load_market

    state = json.loads((root / "paper" / "state.json").read_text(encoding="utf-8"))
    universe = data.load_universe(state["universe"], root / "config" / "universe.toml")
    market = load_market(universe, root / "data" / "daily")
    if fetcher is None:
        return report(root, state, market, saved_second(root), now)
    return run(root, state, market, fetcher, now)


# ---------- 实时报价 ----------


def usual_moves(result: dict | None) -> dict[str, float]:
    """每只标的平时一天的涨跌幅，从报告里取。"""
    if not result:
        return {}
    return {r["ticker"]: r["usual_move"] for r in result["bars"] if r["usual_move"]}


def quote_issues(
    state: dict, quotes: dict[str, dict], usual: dict[str, float]
) -> list[str]:
    """持仓里现价比上一个收盘价动得特别大的。usual 是每只标的平时一天的涨跌幅。

    实时净值是按这些现价估的，一个错价会让净值跳一下。这里只标出来，不改净值。
    """
    out = []
    for ticker, held in state["shares"].items():
        quote, typical = quotes.get(ticker), usual.get(ticker)
        if not held or not quote or not typical:
            continue
        move = quote["price"] / state["last_close"][ticker] - 1.0
        if abs(move) > SPIKE * typical:
            out.append(
                f"{ticker} 现价比收盘 {move * 100:+.1f}%，是平时一天的 {abs(move) / typical:.0f} 倍"
            )
    return out
