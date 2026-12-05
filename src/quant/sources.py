"""实时看板用到的公开数据源。每个函数拉一路，整理成页面要的样子。

全部只读、不用账号、不带任何账户信息。接口都是各家公开的行情或链上查询：
Yahoo（指数、期货、外汇、ETF）、Coinbase（现货）、Kraken（深度）、Binance 和 Bybit（永续合约）、
CoinGecko（全市场）、alternative.me（恐惧贪婪指数）、mempool.space（比特币链上）、
publicnode（以太坊节点）、Solana 官方节点、DeFiLlama（锁仓和稳定币）、几家媒体的 RSS。
"""

from __future__ import annotations

import json
import math
import statistics
import time
import tomllib
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

TIMEOUT = 8.0
MAX_BYTES = 4_000_000  # 一次最多读这么多，免得哪个接口回一个巨大的东西
AGENT = {"User-Agent": "Mozilla/5.0"}
# 一路数据拉不到或格式不对时会抛的错：网络（OSError）和内容不对（其余几种）
FEED_ERRORS = (
    OSError,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
    ArithmeticError,
    ET.ParseError,
)

COINBASE = "https://api.exchange.coinbase.com"
COINBASE_WS = "wss://ws-feed.exchange.coinbase.com"
MEMPOOL = "https://mempool.space/api"
ETH_RPC = "https://ethereum-rpc.publicnode.com"
SOL_RPC = "https://api.mainnet-beta.solana.com"
HALVING_EVERY = 210_000  # 比特币每这么多个区块减半一次

# 详情里的时间范围 -> Yahoo 的 (range, interval, 含不含盘前盘后)
YAHOO_RANGES = {
    "1d": ("1d", "5m", True),
    "5d": ("5d", "30m", True),
    "1mo": ("1mo", "1h", False),
    "6mo": ("6mo", "1d", False),
    "1y": ("1y", "1d", False),
    "5y": ("5y", "1wk", False),
}
# 详情里的时间范围 -> Coinbase 的 (一根 K 线几秒, 取几根)。Coinbase 一次最多给 300 根。
COIN_RANGES = {
    "5h": (60, 300),
    "1d": (300, 288),
    "1w": (3600, 168),
    "1mo": (21600, 120),
    "300d": (86400, 300),
}
MOOD = {
    "Extreme Fear": "极度恐惧",
    "Fear": "恐惧",
    "Neutral": "中性",
    "Greed": "贪婪",
    "Extreme Greed": "极度贪婪",
}


class Http:
    """三种取法：GET 拿 JSON、POST 拿 JSON、GET 拿文本。测试里换成假的。"""

    def get(self, url: str) -> object:
        return json.loads(self._read(urllib.request.Request(url, headers=AGENT)))

    def post(self, url: str, payload: object) -> object:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={**AGENT, "Content-Type": "application/json"},
        )
        return json.loads(self._read(request))

    def text(self, url: str) -> str:
        raw = self._read(urllib.request.Request(url, headers=AGENT))
        return raw.decode("utf-8-sig", "replace")

    @staticmethod
    def _read(request: urllib.request.Request) -> bytes:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return response.read(MAX_BYTES)


def gather(calls: Sequence[Callable[[], object]]) -> list:
    """几个取数并行跑。哪个失败了那一格放 None；全失败就抛错，让这一路显示成断了。"""
    errors: list[BaseException] = []

    def run(call: Callable[[], object]) -> object:
        try:
            return call()
        except FEED_ERRORS as e:
            errors.append(e)
            return None

    if not calls:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(calls))) as pool:
        out = list(pool.map(run, calls))
    if all(x is None for x in out):
        why = f"{type(errors[-1]).__name__}: {errors[-1]}" if errors else "回的是空的"
        raise OSError(f"一个都没拿到（{why}）")
    return out


def num(x: object) -> float | None:
    try:
        v = float(x)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return None
    return v if math.isfinite(v) else None


def thin(values: list, limit: int) -> list:
    """太长就等距抽样，头尾都留。"""
    if len(values) <= limit:
        return list(values)
    step = (len(values) - 1) / (limit - 1)
    return [values[round(i * step)] for i in range(limit)]


# ---------- 看哪些东西（config/live.toml） ----------


@dataclass(frozen=True)
class Coin:
    id: str
    name: str
    perp: str = ""
    kraken: str = ""
    etf: str = ""


@dataclass(frozen=True)
class Symbol:
    id: str
    name: str


@dataclass(frozen=True)
class Group:
    name: str
    symbols: tuple[Symbol, ...]
    kind: str = "price"


@dataclass(frozen=True)
class Watch:
    coins: tuple[Coin, ...] = ()
    groups: tuple[Group, ...] = ()
    news: tuple[tuple[str, str], ...] = ()
    overview: tuple[str, ...] = ()

    def market_ids(self) -> list[str]:
        return [s.id for g in self.groups for s in g.symbols]


def load_watch(path: Path) -> Watch:
    with path.open("rb") as f:
        raw = tomllib.load(f)
    return Watch(
        coins=tuple(Coin(**c) for c in raw.get("crypto", {}).get("coins", [])),
        groups=tuple(
            Group(
                name=g["name"],
                kind=g.get("kind", "price"),
                symbols=tuple(Symbol(**s) for s in g["symbols"]),
            )
            for g in raw.get("markets", [])
        ),
        news=tuple((n["name"], n["url"]) for n in raw.get("news", [])),
        overview=tuple(raw.get("overview", {}).get("keys", [])),
    )


# ---------- Yahoo：ETF、指数、期货、外汇 ----------


def spark_url(tickers: Sequence[str], interval: str = "1m") -> str:
    symbols = urllib.parse.quote(",".join(tickers), safe=",")
    return (
        "https://query1.finance.yahoo.com/v7/finance/spark"
        f"?symbols={symbols}&range=1d&interval={interval}&includePrePost=true"
    )


def parse_spark(raw: dict) -> dict[str, dict]:
    """Yahoo 批量分钟线 -> 标的 -> 最新价、时间、当天的统计数、走势。

    最新价取最后一根有价格的线；一根都没有（刚开机、还没成交）就用上一个收盘价。
    """
    names = {
        "prev_close": "previousClose",
        "reg_price": "regularMarketPrice",
        "reg_time": "regularMarketTime",
        "high": "regularMarketDayHigh",
        "low": "regularMarketDayLow",
        "volume": "regularMarketVolume",
        "high_52w": "fiftyTwoWeekHigh",
        "low_52w": "fiftyTwoWeekLow",
        "digits": "priceHint",
    }
    out: dict[str, dict] = {}
    for item in (raw.get("spark") or {}).get("result") or []:
        response = (item.get("response") or [{}])[0]
        meta = response.get("meta") or {}
        stamps = response.get("timestamp") or []
        quote = ((response.get("indicators") or {}).get("quote") or [{}])[0]
        closes = quote.get("close") or []
        points = [(t, c) for t, c in zip(stamps, closes, strict=False) if c is not None]
        price, when = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
        if points:
            when, price = points[-1]
        if price is None or when is None:
            continue
        fields = {k: num(meta.get(v)) for k, v in names.items()}
        if fields["prev_close"] is None:
            fields["prev_close"] = num(meta.get("chartPreviousClose"))
        regular = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
        fields["reg_start"] = num(regular.get("start"))
        fields["reg_end"] = num(regular.get("end"))
        out[item["symbol"]] = {
            "price": float(price),
            "time": float(when),
            "fields": {k: v for k, v in fields.items() if v is not None},
            "spark": thin([round(c, 6) for _, c in points], 48),
        }
    return out


def change_base(quote: dict) -> float | None:
    """涨跌比的是哪个价。

    正常交易时段里比上一个交易日的收盘价。盘前、盘后、隔夜的成交比最近一次正常时段的收盘价，
    不然盘前的价会被拿去跟前天的收盘比。
    """
    prev, reg, reg_time = (
        quote.get("prev_close"),
        quote.get("reg_price"),
        quote.get("reg_time"),
    )
    if reg is None or reg_time is None:
        return prev
    start, end = quote.get("reg_start"), quote.get("reg_end")
    in_session = (
        start is not None
        and end is not None
        and reg_time >= start
        and quote["time"] < end
    )
    if quote["time"] > reg_time and not in_session:
        return reg
    return prev if prev is not None else reg


def chart_url(symbol: str, span: str) -> str:
    range_, interval, prepost = YAHOO_RANGES[span]
    return (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{urllib.parse.quote(symbol, safe='')}?range={range_}&interval={interval}"
        f"&includePrePost={'true' if prepost else 'false'}"
    )


def parse_chart(raw: dict) -> dict:
    """Yahoo 的 K 线 -> {candles: [[时间, 开, 高, 低, 收, 量], ...], meta: {...}}，时间从早到晚。"""
    result = raw["chart"]["result"][0]
    meta = result.get("meta") or {}
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    candles = []
    for i, t in enumerate(result.get("timestamp") or []):
        row = [
            (quote.get(k) or [])[i : i + 1] for k in ("open", "high", "low", "close")
        ]
        if any(not x or x[0] is None for x in row):
            continue
        volume = (quote.get("volume") or [])[i : i + 1]
        candles.append(
            [t, *(round(x[0], 6) for x in row), (volume[0] if volume else 0) or 0]
        )
    keep = {
        "name": "longName",
        "short": "shortName",
        "exchange": "fullExchangeName",
        "type": "instrumentType",
        "currency": "currency",
        "high_52w": "fiftyTwoWeekHigh",
        "low_52w": "fiftyTwoWeekLow",
        "high": "regularMarketDayHigh",
        "low": "regularMarketDayLow",
        "volume": "regularMarketVolume",
        "reg_price": "regularMarketPrice",
        "prev_close": "previousClose",
    }
    return {
        "candles": candles,
        "meta": {k: meta[v] for k, v in keep.items() if meta.get(v) is not None},
    }


# ---------- Coinbase、Kraken：现货 ----------


def coinbase_url(product: str, what: str) -> str:
    return f"{COINBASE}/products/{product}/{what}"


def parse_coinbase_ticker(raw: dict, fallback: float) -> tuple[float, float]:
    try:
        when = datetime.fromisoformat(raw["time"]).timestamp()
    except KeyError, ValueError:
        when = fallback
    return float(raw["price"]), when


def parse_coinbase_tick(message: dict) -> tuple[str, float, float, dict] | None:
    """推送里的一笔行情 -> (交易对, 价格, 时间, 其余字段)。不是行情的消息返回 None。"""
    if message.get("type") != "ticker" or "product_id" not in message:
        return None
    price, when = parse_coinbase_ticker(message, time.time())
    names = {
        "open_24h": "open_24h",
        "high_24h": "high_24h",
        "low_24h": "low_24h",
        "volume_24h": "volume_24h",
        "bid": "best_bid",
        "ask": "best_ask",
    }
    fields = {k: num(message.get(v)) for k, v in names.items()}
    return (
        message["product_id"],
        price,
        when,
        {k: v for k, v in fields.items() if v is not None},
    )


def parse_candles(raw: list, count: int) -> list[list[float]]:
    """Coinbase 的 K 线（新的在前，[时间, 低, 高, 开, 收, 量]）-> 从早到晚的 [时间, 开, 高, 低, 收, 量]。"""
    rows = [[r[0], r[3], r[2], r[1], r[4], r[5]] for r in raw[:count]]
    return rows[::-1]


def parse_depth(raw: dict, levels: int = 15) -> dict:
    """Kraken 的深度 -> {bids, asks}，每档 [价格, 数量]，都从最靠近成交价的一档排起。"""
    if raw.get("error"):
        raise ValueError(str(raw["error"]))
    book = next(iter(raw["result"].values()))
    return {
        side: [[float(p), float(q)] for p, q, *_ in book[side][:levels]]
        for side in ("bids", "asks")
    }


def parse_trades(raw: list, limit: int = 30) -> list[list]:
    """Coinbase 的最近成交 -> [时间, 价格, 数量, 主动方向]。

    Coinbase 给的 side 是挂单一方；挂的是卖单，说明这一笔是主动买。
    """
    out = []
    for r in raw[:limit]:
        when = datetime.fromisoformat(r["time"]).timestamp()
        taker = "buy" if r["side"] == "sell" else "sell"
        out.append([when, float(r["price"]), float(r["size"]), taker])
    return out


def pull_coin_sparks(http: Http, coins: Sequence[Coin]) -> dict:
    """每个币最近 24 小时的走势（15 分钟一个点）。"""
    raws = gather(
        [
            lambda c=c: http.get(coinbase_url(c.id, "candles") + "?granularity=900")
            for c in coins
        ]
    )
    return {
        c.id: [row[4] for row in parse_candles(raw, 96)]
        for c, raw in zip(coins, raws, strict=True)
        if raw
    }


# ---------- Binance、Bybit：永续合约 ----------


def pull_derivs(http: Http, coins: Sequence[Coin]) -> dict:
    """资金费率、标记价、未平仓量、多空账户比。哪家拿不到就只给另一家的。"""
    coins = [c for c in coins if c.perp]
    binance = "https://fapi.binance.com"
    calls: list[Callable[[], object]] = []
    for c in coins:
        calls += [
            lambda c=c: http.get(f"{binance}/fapi/v1/premiumIndex?symbol={c.perp}"),
            lambda c=c: http.get(f"{binance}/fapi/v1/openInterest?symbol={c.perp}"),
            lambda c=c: http.get(
                f"{binance}/futures/data/globalLongShortAccountRatio"
                f"?symbol={c.perp}&period=5m&limit=1"
            ),
            lambda c=c: http.get(
                "https://api.bybit.com/v5/market/tickers"
                f"?category=linear&symbol={c.perp}"
            ),
        ]
    raws = gather(calls)
    out: dict[str, dict] = {}
    for i, c in enumerate(coins):
        out[c.id] = parse_derivs(*raws[i * 4 : i * 4 + 4])
    return out


def parse_derivs(
    premium: object, interest: object, ratio: object, bybit: object
) -> dict:
    row: dict[str, dict] = {}
    if isinstance(premium, dict) and "lastFundingRate" in premium:
        mark, index = num(premium.get("markPrice")), num(premium.get("indexPrice"))
        row["binance"] = {
            "funding": num(premium["lastFundingRate"]),
            "next": (num(premium.get("nextFundingTime")) or 0) / 1000 or None,
            "mark": mark,
            "index": index,
            "basis": mark / index - 1 if mark and index else None,
            "oi": num(interest.get("openInterest"))
            if isinstance(interest, dict)
            else None,
            "long": num(ratio[0].get("longAccount"))
            if isinstance(ratio, list) and ratio
            else None,
        }
    tickers = ((bybit or {}).get("result") or {}).get("list") if bybit else None
    if tickers:
        t = tickers[0]
        row["bybit"] = {
            "funding": num(t.get("fundingRate")),
            "next": (num(t.get("nextFundingTime")) or 0) / 1000 or None,
            "oi_usd": num(t.get("openInterestValue")),
            "turnover": num(t.get("turnover24h")),
        }
    return row


# ---------- CoinGecko、alternative.me：全市场 ----------


def pull_global(http: Http) -> dict:
    base = "https://api.coingecko.com/api/v3"
    summary, top = gather(
        [
            lambda: http.get(f"{base}/global"),
            lambda: http.get(
                f"{base}/coins/markets?vs_currency=usd&order=market_cap_desc"
                "&per_page=30&page=1&price_change_percentage=1h,24h,7d"
            ),
        ]
    )
    return parse_global(summary, top)


def parse_global(summary: dict | None, top: list | None) -> dict:
    out: dict = {"time": time.time()}
    if summary:
        d = summary["data"]
        share = d.get("market_cap_percentage") or {}
        out.update(
            mcap=num(d["total_market_cap"]["usd"]),
            volume=num(d["total_volume"]["usd"]),
            mcap_chg=(num(d.get("market_cap_change_percentage_24h_usd")) or 0) / 100,
            btc_share=(num(share.get("btc")) or 0) / 100,
            eth_share=(num(share.get("eth")) or 0) / 100,
            coins=d.get("active_cryptocurrencies"),
        )
    if top:

        def pct(row: dict, key: str) -> float | None:
            v = num(row.get(key))
            return None if v is None else v / 100

        out["top"] = [
            {
                "rank": r.get("market_cap_rank"),
                "sym": str(r.get("symbol", "")).upper(),
                "name": r.get("name"),
                "price": num(r.get("current_price")),
                "h1": pct(r, "price_change_percentage_1h_in_currency"),
                "h24": pct(r, "price_change_percentage_24h_in_currency"),
                "d7": pct(r, "price_change_percentage_7d_in_currency"),
                "mcap": num(r.get("market_cap")),
                "volume": num(r.get("total_volume")),
            }
            for r in top
        ]
    return out


def pull_mood(http: Http) -> dict:
    return parse_mood(http.get("https://api.alternative.me/fng/?limit=30"))


def parse_mood(raw: dict) -> dict:
    rows = raw["data"]  # 新的在前
    latest = rows[0]
    return {
        "value": int(latest["value"]),
        "label": MOOD.get(
            latest["value_classification"], latest["value_classification"]
        ),
        "time": num(latest.get("timestamp")),
        "history": [int(r["value"]) for r in rows][::-1],
    }


# ---------- 链上：比特币、以太坊、Solana ----------


def pull_btc(http: Http) -> dict:
    fees, pool, blocks = gather(
        [
            lambda: http.get(f"{MEMPOOL}/v1/fees/recommended"),
            lambda: http.get(f"{MEMPOOL}/mempool"),
            lambda: http.get(f"{MEMPOOL}/v1/blocks"),
        ]
    )
    return parse_btc(fees, pool, blocks)


def parse_btc(fees: dict | None, pool: dict | None, blocks: list | None) -> dict:
    out: dict = {}
    if fees:
        out["fees"] = {
            "fast": fees.get("fastestFee"),
            "half": fees.get("halfHourFee"),
            "hour": fees.get("hourFee"),
            "eco": fees.get("economyFee"),
            "min": fees.get("minimumFee"),
        }
    if pool:
        out["mempool"] = {
            "count": pool.get("count"),
            "vsize": pool.get("vsize"),
            "fee": pool.get("total_fee"),
        }
    if blocks:
        height = blocks[0]["height"]
        left = HALVING_EVERY - height % HALVING_EVERY
        out["height"] = height
        out["halving"] = {"left": left, "height": height + left}
        out["blocks"] = [
            {
                "h": b["height"],
                "t": b["timestamp"],
                "n": b.get("tx_count"),
                "size": b.get("size"),
                "fee": (b.get("extras") or {}).get("medianFee"),
                "reward": ((b.get("extras") or {}).get("reward") or 0) / 1e8,
                "pool": ((b.get("extras") or {}).get("pool") or {}).get("name"),
            }
            for b in blocks[:8]
        ]
    return out


def pull_btc_mining(http: Http) -> dict:
    rate, adjust = gather(
        [
            lambda: http.get(f"{MEMPOOL}/v1/mining/hashrate/3d"),
            lambda: http.get(f"{MEMPOOL}/v1/difficulty-adjustment"),
        ]
    )
    out: dict = {}
    if rate:
        out["hashrate"] = num(rate.get("currentHashrate"))
        out["difficulty"] = num(rate.get("currentDifficulty"))
    if adjust:
        out["adjust"] = {
            "progress": (num(adjust.get("progressPercent")) or 0) / 100,
            "change": (num(adjust.get("difficultyChange")) or 0) / 100,
            "prev": (num(adjust.get("previousRetarget")) or 0) / 100,
            "left": adjust.get("remainingBlocks"),
            "eta": (num(adjust.get("estimatedRetargetDate")) or 0) / 1000 or None,
            "block_time": (num(adjust.get("timeAvg")) or 0) / 1000 or None,
        }
    return out


def pull_eth(http: Http) -> dict:
    raw = http.post(
        ETH_RPC,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "eth_feeHistory",
                "params": ["0x32", "latest", [50]],
            },
            {"jsonrpc": "2.0", "id": 2, "method": "eth_blobBaseFee", "params": []},
        ],
    )
    return parse_eth(raw)


def parse_eth(raw: list) -> dict:
    """手续费用 gwei 表示。base 是下一个区块的基础费，tip 是最近十个区块里小费的中位数。"""
    by_id = {r.get("id"): r.get("result") for r in raw}
    history = by_id[1]
    base = [int(x, 16) / 1e9 for x in history["baseFeePerGas"]]
    used = history.get("gasUsedRatio") or []
    tips = [int(r[0], 16) / 1e9 for r in history.get("reward") or [] if r]
    blob = by_id.get(2)
    return {
        "block": int(history["oldestBlock"], 16) + len(used) - 1,
        "base": base[-1],
        "tip": statistics.median(tips[-10:]) if tips else None,
        "used": statistics.fmean(used[-10:]) if used else None,
        "blob": int(blob, 16) / 1e9 if isinstance(blob, str) else None,
        "history": [round(b, 5) for b in base],
    }


def pull_sol(http: Http) -> dict:
    raw = http.post(
        SOL_RPC,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getRecentPerformanceSamples",
            "params": [1],
        },
    )
    sample = raw["result"][0]
    seconds = sample["samplePeriodSecs"] or 60
    return {
        "slot": sample["slot"],
        "tps": sample["numTransactions"] / seconds,
        "user_tps": (sample.get("numNonVoteTransactions") or sample["numTransactions"])
        / seconds,
        "slot_time": seconds / sample["numSlots"] if sample.get("numSlots") else None,
    }


# ---------- DeFiLlama：锁仓和稳定币 ----------


def pull_defi(http: Http) -> dict:
    chains, stables = gather(
        [
            lambda: http.get("https://api.llama.fi/v2/chains"),
            lambda: http.get(
                "https://stablecoins.llama.fi/stablecoins?includePrices=false"
            ),
        ]
    )
    return parse_defi(chains, stables)


def parse_defi(chains: list | None, stables: dict | None) -> dict:
    out: dict = {}
    if chains:
        rows = sorted(chains, key=lambda c: c.get("tvl") or 0, reverse=True)
        out["tvl"] = sum(c.get("tvl") or 0 for c in rows)
        out["chains"] = [
            {"name": c["name"], "tvl": c.get("tvl") or 0} for c in rows[:10]
        ]
    if stables:

        def usd(row: dict, key: str) -> float:
            return (row.get(key) or {}).get("peggedUSD") or 0.0

        rows = sorted(
            stables["peggedAssets"],
            key=lambda r: usd(r, "circulating"),
            reverse=True,
        )
        total = sum(usd(r, "circulating") for r in rows)
        before = sum(usd(r, "circulatingPrevWeek") for r in rows)
        out["stable"] = total
        out["stable_chg"] = total / before - 1 if before else None
        out["stables"] = [
            {
                "sym": r.get("symbol"),
                "name": r.get("name"),
                "cap": usd(r, "circulating"),
                "chg": usd(r, "circulating") / usd(r, "circulatingPrevWeek") - 1
                if usd(r, "circulatingPrevWeek")
                else None,
            }
            for r in rows[:6]
        ]
    return out


# ---------- 新闻 ----------


def parse_rss(text: str, source: str, limit: int = 12) -> list[dict]:
    """RSS 2.0 -> [{src, title, url, t}]。只留 http(s) 链接，标题只取文字。"""
    items = []
    for item in ET.fromstring(text).iter("item"):
        title = " ".join((item.findtext("title") or "").split())
        link = (item.findtext("link") or "").strip()
        if not title or not link.startswith(("https://", "http://")):
            continue
        try:
            when = parsedate_to_datetime(item.findtext("pubDate") or "").timestamp()
        except TypeError, ValueError:
            when = None
        items.append({"src": source, "title": title[:300], "url": link, "t": when})
        if len(items) >= limit:
            break
    return items


def pull_news(http: Http, feeds: Sequence[tuple[str, str]]) -> dict:
    texts = gather([lambda url=url: http.text(url) for _, url in feeds])
    items: list[dict] = []
    failed: list[str] = []
    for (name, _), text in zip(feeds, texts, strict=True):
        try:
            items += parse_rss(text, name)
        except FEED_ERRORS:
            failed.append(name)
    items.sort(key=lambda x: x["t"] or 0, reverse=True)
    return {"items": items[:80], "failed": failed}


# ---------- 一路数据源 ----------


@dataclass(frozen=True)
class Source:
    name: str  # 状态里的名字，也是页面拿到的那块数据的名字
    label: str
    every: float  # 多少秒拉一次
    pull: Callable[[], dict]
    panel: str = ""  # 放进哪一块；空着就是 name
    merge: bool = False  # 合进已有的那一块，而不是整块换掉


def build_sources(http: Http, watch: Watch) -> list[Source]:
    out = [
        Source("mood", "恐惧贪婪指数（alternative.me）", 900, lambda: pull_mood(http)),
        Source(
            "global", "全市场和市值前 30（CoinGecko）", 120, lambda: pull_global(http)
        ),
        Source("btc", "比特币链上（mempool.space）", 30, lambda: pull_btc(http)),
        Source(
            "btc_mining",
            "比特币算力和难度（mempool.space）",
            600,
            lambda: pull_btc_mining(http),
        ),
        Source("eth", "以太坊链上（publicnode 节点）", 15, lambda: pull_eth(http)),
        Source("sol", "Solana 链上（官方节点）", 60, lambda: pull_sol(http)),
        Source("defi", "锁仓和稳定币（DeFiLlama）", 900, lambda: pull_defi(http)),
    ]
    if watch.coins:
        out += [
            Source(
                "coin_sparks",
                "加密货币 24 小时走势（Coinbase）",
                300,
                lambda: pull_coin_sparks(http, watch.coins),
                panel="sparks",
                merge=True,
            ),
            Source(
                "derivs",
                "永续合约（Binance、Bybit）",
                60,
                lambda: pull_derivs(http, watch.coins),
            ),
        ]
    if watch.news:
        out.append(
            Source("news", "新闻（RSS）", 300, lambda: pull_news(http, watch.news))
        )
    return out
