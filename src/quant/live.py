"""实时行情和本地看板服务。只读行情、只读模拟账户；不改 paper/state.json，不接券商，不下单。

quant serve 起一个只监听本机的网页服务。页面每两秒向它要一次最新的数。

数据都来自公开接口，不用账号，不发送任何账户信息（每一路是什么见 sources.py）：
- ETF、指数、期货、外汇：Yahoo 的推送行情（yfinance.WebSocket），另外每 20 秒批量拉一次分钟线兜底。
- 加密货币现货：Coinbase 的推送行情；推送断了改成每 5 秒轮询一次。
- 永续合约、全市场、链上、锁仓、新闻：各自隔一段时间拉一次，见 sources.build_sources。
- 点开某个标的时才去拉它的 K 线、深度和最近成交。

模拟账户的规则没有变：每天收盘后算一次信号，下一个交易日收盘成交。
这里的“实时”只是把持仓按最新成交价重新估值，不会因为盘中价格变动去改清单。

它只往两个地方写东西：paper/intraday/，按现价估的净值一分钟落一个点（见 history.py），
重启之后曲线还在；paper/spreads.csv，交易时段里每 5 分钟采一次买卖价差（见 costs.py）。
"""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
import urllib.parse
import warnings
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import asdict
from datetime import date, datetime
from datetime import time as clock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from quant import costs, health, history, quality, sessions
from quant.data import ROOT
from quant.sources import (
    COIN_RANGES,
    COINBASE_WS,
    FEED_ERRORS,
    TIMEOUT,
    YAHOO_RANGES,
    Coin,
    Http,
    Source,
    Watch,
    build_sources,
    change_base,
    chart_url,
    coinbase_url,
    gather,
    load_watch,
    num,
    parse_candles,
    parse_chart,
    parse_coinbase_tick,
    parse_coinbase_ticker,
    parse_depth,
    parse_spark,
    parse_trades,
    spark_url,
    thin,
)

PHASES = {"pre": "盘前", "regular": "交易中", "post": "盘后", "closed": "休市"}

POLL_MS = 2000  # 页面多久要一次数据
SERIES_STEP = 5.0  # 净值和加密货币价格每隔几秒记一个点
SERIES_MAX = 8640  # 最多留多少个点（5 秒一个是 12 小时）
NAV_POINTS = 1500  # 落盘的净值一次最多给页面多少个点
RESTORE_SECONDS = 86400.0  # 重启后把多久以内落盘的净值放回内存
SPARK_EVERY = 20.0
COIN_REST_EVERY = 5.0
STATS_EVERY = 60.0
STREAM_QUIET = 15.0  # 推送这么久没动静，就当它断了
YAHOO_BATCH = 20  # Yahoo 批量接口一次最多 20 个代码


def describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:200]


def phase(now: datetime, closed: Collection[date] = ()) -> str:
    """纽约时间现在是哪一段。提前收盘的半日市（感恩节次日等）没有单独处理。"""
    local = now.astimezone(sessions.NEW_YORK)
    if not sessions.is_session(local.date(), closed):
        return "closed"
    t = local.time()
    if clock(4, 0) <= t < clock(9, 30):
        return "pre"
    if clock(9, 30) <= t < clock(16, 0):
        return "regular"
    if clock(16, 0) <= t < clock(20, 0):
        return "post"
    return "closed"


# ---------- 行情 ----------


class Book:
    """最新价格和几条时间序列。几个线程同时读写，所以都过一把锁。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._quotes: dict[str, dict] = {}
        self._series: dict[str, deque[tuple[float, float]]] = {}
        self._feeds: dict[str, dict] = {}
        self._panels: dict[str, tuple[int, dict]] = {}
        self._version = 0

    def put(self, ticker: str, price: float, when: float, source: str) -> bool:
        """记一笔报价。比手里这笔更早的不要（推送和轮询两路会乱序到）。"""
        try:
            price, when = float(price), float(when)
        except TypeError, ValueError:
            return False
        if not math.isfinite(price) or price <= 0 or not math.isfinite(when):
            return False
        with self._lock:
            old = self._quotes.get(ticker)
            if old is not None and when < old["time"]:
                return False
            self._quotes[ticker] = {
                **(old or {}),
                "price": price,
                "time": when,
                "source": source,
            }
            return True

    def extra(self, ticker: str, **fields: float) -> None:
        with self._lock:
            self._quotes.setdefault(ticker, {}).update(fields)

    def quotes(self) -> dict[str, dict]:
        with self._lock:
            return {t: dict(q) for t, q in self._quotes.items() if "price" in q}

    def record(self, key: str, when: float, value: float) -> None:
        # 时间在记的时候就取整。页面拿最后一个点的时间来要“这之后的”，
        # 要是给出去的时候才取整，同一个点会被反复发出去。
        when = round(when, 1)
        with self._lock:
            series = self._series.setdefault(key, deque(maxlen=SERIES_MAX))
            if not series or when - series[-1][0] >= SERIES_STEP - 0.5:
                series.append((when, value))

    def preload(self, key: str, points: list[list[float]]) -> None:
        """服务刚起来时把落盘的点放回去。这条序列已经有点了就不动。"""
        with self._lock:
            if not self._series.get(key):
                self._series[key] = deque(
                    ((round(t, 1), v) for t, v in points), maxlen=SERIES_MAX
                )

    def series(self, key: str, since: float = 0.0) -> list[list[float]]:
        with self._lock:
            return [[t, v] for t, v in self._series.get(key, ()) if t > since]

    def feed(self, name: str, ok: bool, error: str = "") -> None:
        now = time.time()
        with self._lock:
            old = self._feeds.get(name) or {}
            self._feeds[name] = {
                "ok": ok,
                "time": now,
                "ok_time": now if ok else old.get("ok_time"),
                "error": error,
            }

    def feeds(self) -> dict[str, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self._feeds.items()}

    def set_panel(self, name: str, data: dict, merge: bool = False) -> None:
        """换掉（或合进）一块慢数据。每改一次版本号加一，页面凭版本号只拿变过的。"""
        with self._lock:
            if merge:
                data = {**self._panels.get(name, (0, {}))[1], **data}
            self._version += 1
            self._panels[name] = (self._version, data)

    def panels(self, since: int = 0) -> tuple[dict[str, dict], int]:
        with self._lock:
            changed = {k: v for k, (stamp, v) in self._panels.items() if stamp > since}
            return changed, self._version


class Feed:
    """后台线程：把数据拉进 Book。任何一路断了都只记状态、过一会儿重试，不让服务退出。"""

    def __init__(
        self,
        book: Book,
        tickers: list[str],
        watch: Watch | None = None,
        http: Http | None = None,
    ) -> None:
        self.book = book
        self.watch = watch or Watch()
        self.http = http or Http()
        self.tickers = list(tickers)  # 模拟账户里的 ETF
        self.market = [s for s in self.watch.market_ids() if s not in self.tickers]
        self.yahoo = {*self.tickers, *self.market}
        self.coins = [c.id for c in self.watch.coins]
        self.sources = build_sources(self.http, self.watch)
        self._stop = threading.Event()
        self._socket = None
        self._coin_tick = 0.0  # 上一笔加密货币推送是什么时候
        self._coin_ok = 0.0

    def meta(self) -> list[dict]:
        """每一路叫什么、多久一次，给页面的“数据源”那一页用。every 是 0 表示推送。"""
        fixed = [
            ("etf_stream", "Yahoo 推送（ETF、指数、期货、外汇）", 0.0),
            ("quotes", "Yahoo 行情快照", SPARK_EVERY),
            ("coin_stream", "Coinbase 推送（现货）", 0.0),
            ("coin_rest", "Coinbase 轮询（推送断了才用）", COIN_REST_EVERY),
            ("account", "模拟账户估值", SERIES_STEP),
        ]
        rows = [{"name": n, "label": label, "every": e} for n, label, e in fixed]
        rows += [
            {"name": s.name, "label": s.label, "every": s.every} for s in self.sources
        ]
        return rows

    def start(self, stream: bool = True) -> None:
        loops: list[Callable[[], None]] = [self._spark_loop]
        if self.coins:
            loops.append(self._coin_rest_loop)
        if stream:
            loops.append(self._stream_loop)
            if self.coins:
                loops.append(self._coin_stream_loop)
        for loop in loops:
            threading.Thread(target=loop, daemon=True, name=loop.__name__).start()
        for source in self.sources:
            threading.Thread(
                target=self._source_loop, args=(source,), daemon=True, name=source.name
            ).start()

    def stop(self) -> None:
        self._stop.set()
        if self._socket is not None:
            # 关不掉就算了，线程是守护线程
            with contextlib.suppress(Exception):
                self._socket.close()

    # ----- Yahoo -----

    def pull_spark(self) -> None:
        """账户里的 ETF 用 1 分钟线，其余用 5 分钟线；一次最多 20 个代码，所以分批。"""
        batches = [
            (group[i : i + YAHOO_BATCH], interval)
            for group, interval in ((self.tickers, "1m"), (self.market, "5m"))
            for i in range(0, len(group), YAHOO_BATCH)
        ]
        raws = gather(
            [lambda b=b, iv=iv: self.http.get(spark_url(b, iv)) for b, iv in batches]
        )
        sparks: dict[str, list[float]] = {}
        for raw in raws:
            for ticker, quote in parse_spark(raw or {}).items():
                self.book.put(ticker, quote["price"], quote["time"], "Yahoo")
                self.book.extra(ticker, **quote["fields"])
                if quote["spark"]:
                    sparks[ticker] = quote["spark"]
        self.book.set_panel("sparks", sparks, merge=True)

    def _spark_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.pull_spark()
                self.book.feed("quotes", True)
            except FEED_ERRORS as e:
                self.book.feed("quotes", False, describe(e))
            self._stop.wait(SPARK_EVERY)

    def _on_tick(self, message: dict) -> None:
        ticker, price, when = (
            message.get("id"),
            message.get("price"),
            message.get("time"),
        )
        if (
            ticker in self.yahoo
            and price is not None
            and when is not None
            and self.book.put(ticker, price, float(when) / 1000.0, "Yahoo 推送")
        ):
            self.book.feed("etf_stream", True)

    def _stream_loop(self) -> None:
        import yfinance as yf

        wait = 2.0
        while not self._stop.is_set():
            try:
                self._socket = yf.WebSocket(verbose=False)
                with warnings.catch_warnings():
                    # 推送库自己用了一个快要淘汰的写法，每次连接都会提醒一遍
                    warnings.simplefilter("ignore", DeprecationWarning)
                    self._socket.subscribe(sorted(self.yahoo))
                self.book.feed("etf_stream", True)
                self._socket.listen(self._on_tick)  # 连接断了才返回
                wait = 2.0
            except Exception as e:  # noqa: BLE001 推送库会抛各种连接错误，都是过一会儿重连
                self.book.feed("etf_stream", False, describe(e))
                wait = min(wait * 2, 60.0)
            finally:
                if self._socket is not None:
                    with contextlib.suppress(Exception):
                        self._socket.close()
            self._stop.wait(wait)

    # ----- Coinbase -----

    def on_coin_tick(self, message: dict) -> None:
        tick = parse_coinbase_tick(message)
        if tick is None or tick[0] not in self.coins:
            return
        product, price, when, fields = tick
        self.book.put(product, price, when, "Coinbase 推送")
        self.book.extra(product, **fields)
        self._coin_tick = time.time()
        if self._coin_tick - self._coin_ok >= 1.0:  # 一秒记一次状态就够了
            self._coin_ok = self._coin_tick
            self.book.feed("coin_stream", True)

    def _coin_stream_loop(self) -> None:
        from websockets.sync.client import connect

        wait = 2.0
        while not self._stop.is_set():
            try:
                with connect(COINBASE_WS, open_timeout=TIMEOUT) as socket:
                    socket.send(
                        json.dumps(
                            {
                                "type": "subscribe",
                                "product_ids": self.coins,
                                "channels": ["ticker"],
                            }
                        )
                    )
                    self.book.feed("coin_stream", True)
                    wait = 2.0
                    while not self._stop.is_set():
                        # 半分钟没有任何消息就当连接死了，抛超时去重连
                        self.on_coin_tick(json.loads(socket.recv(timeout=30.0)))
            except Exception as e:  # noqa: BLE001 连接会以各种方式断，都是过一会儿重连
                self.book.feed("coin_stream", False, describe(e))
                wait = min(wait * 2, 60.0)
            self._stop.wait(wait)

    def pull_coinbase(self, stats: bool) -> None:
        raws = gather(
            [lambda p=p: self.http.get(coinbase_url(p, "ticker")) for p in self.coins]
        )
        for product, raw in zip(self.coins, raws, strict=True):
            if raw:
                price, when = parse_coinbase_ticker(raw, time.time())
                self.book.put(product, price, when, "Coinbase")
        if not stats:
            return
        days = gather(
            [lambda p=p: self.http.get(coinbase_url(p, "stats")) for p in self.coins]
        )
        names = {
            "open_24h": "open",
            "high_24h": "high",
            "low_24h": "low",
            "volume_24h": "volume",
        }
        for product, day in zip(self.coins, days, strict=True):
            fields = {k: num((day or {}).get(v)) for k, v in names.items()}
            self.book.extra(
                product, **{k: v for k, v in fields.items() if v is not None}
            )

    def _coin_rest_loop(self) -> None:
        last_stats = 0.0
        while not self._stop.is_set():
            if time.time() - self._coin_tick > STREAM_QUIET:
                try:
                    stats = time.time() - last_stats >= STATS_EVERY
                    self.pull_coinbase(stats)
                    if stats:
                        last_stats = time.time()
                    self.book.feed("coin_rest", True)
                except FEED_ERRORS as e:
                    self.book.feed("coin_rest", False, describe(e))
            self._stop.wait(COIN_REST_EVERY)

    # ----- 其余各路 -----

    def _source_loop(self, source: Source) -> None:
        while not self._stop.is_set():
            wait = source.every
            try:
                self.book.set_panel(
                    source.panel or source.name, source.pull(), merge=source.merge
                )
                self.book.feed(source.name, True)
            except FEED_ERRORS as e:
                self.book.feed(source.name, False, describe(e))
                wait = min(wait, 60.0)  # 没拿到就早点再试
            self._stop.wait(wait)


# ---------- 按现价估值 ----------


def live_account(state: dict, quotes: dict[str, dict]) -> dict:
    """持仓按最新成交价估值。没有报价的标的用账户里记的上一个收盘价。

    清单上还没成交的单不算进去：它们要到下一个交易日收盘才成交。
    """
    rows: dict[str, dict] = {}
    value = 0.0
    for ticker, held in state["shares"].items():
        close = state["last_close"][ticker]
        quote = quotes.get(ticker)
        price = quote["price"] if quote else close
        value += held * price
        rows[ticker] = {
            "price": price,
            "time": quote["time"] if quote else None,
            "chg": price / close - 1.0,
            "value": held * price,
        }
    nav = state["cash"] + value
    for row in rows.values():
        row["weight"] = row.pop("value") / nav
    return {
        "nav": nav,
        "change": nav / state["nav"] - 1.0,
        "ret": nav / state["initial_cash"] - 1.0,
        "invested": value / nav,
        "rows": rows,
    }


# ---------- 网页服务 ----------

QUOTE_FIELDS = (
    ("hi", "high"),
    ("lo", "low"),
    ("v", "volume"),
    ("h52", "high_52w"),
    ("l52", "low_52w"),
    ("d", "digits"),
)
COIN_FIELDS = (
    ("o", "open_24h"),
    ("hi", "high_24h"),
    ("lo", "low_24h"),
    ("v", "volume_24h"),
    ("bid", "bid"),
    ("ask", "ask"),
)
CHART_TTL = {"1d": 20.0, "5d": 60.0}  # 其余范围 5 分钟


def quote_row(quote: dict) -> dict:
    """Yahoo 的一个标的给页面的样子。b 是算涨跌用的基准价。"""
    row = {"p": quote["price"], "t": quote["time"], "b": change_base(quote)}
    row.update({short: quote[key] for short, key in QUOTE_FIELDS if key in quote})
    return row


def coin_row(quote: dict) -> dict:
    row = {"p": quote["price"], "t": quote["time"]}
    row.update({short: quote[key] for short, key in COIN_FIELDS if key in quote})
    return row


class App:
    """页面、/api/live 和 /api/detail 的数据。模拟账户文件变了（跑过 quant signal）就重新读。"""

    def __init__(
        self,
        root: Path,
        book: Book,
        closed: Collection[date] = (),
        watch: Watch | None = None,
        http: Http | None = None,
        feeds: Collection[dict] = (),
        home: Path | None = None,
    ) -> None:
        self.root = root
        self.home = home  # 定时任务的文件在谁的主目录下找；测试里换成临时目录
        self._recon: dict | None = None
        self._risk: dict | None = None
        self._quality: dict | None = None
        self.book = book
        self.closed = closed
        self.watch = watch or Watch()
        self.http = http or Http()
        self.feeds = list(feeds)
        self._lock = threading.Lock()
        self._key = ""
        self._state: dict = {}
        self._page = b""
        self._cache: dict[tuple, tuple[float, object]] = {}
        self._boot = time.time_ns()
        self._stop = threading.Event()
        self.log = history.IntradayLog(root)
        # 上次采买卖价差是什么时候：接着落盘的最后一次算，重启不会多采
        self._sampled = float(costs.spread_stats(root, [])["last"] or 0.0)
        self._sampling = False

    def _refresh(self) -> None:
        from quant import dashboard

        path = self.root / "paper" / "state.json"
        # 运行记录、数据质量报告、“看过了”的记号，哪个变了都算
        others = [
            self.root / "paper" / name
            for name in (health.RUNS, quality.REPORT, quality.ACK)
        ]
        ran = max((p.stat().st_mtime_ns for p in others if p.exists()), default=0)
        # 账户文件变了、又跑过一次 quant daily、或者服务重启过（配置、页面可能改了），页面都要重新载入
        key = f"{path.stat().st_mtime_ns}-{ran}-{self._boot}"
        with self._lock:
            if key == self._key:
                return
            page_data = dashboard.page_data(self.root)
            page_data["live"] = {
                "poll_ms": POLL_MS,
                "state_key": key,
                "coins": [asdict(c) for c in self.watch.coins],
                "groups": [
                    {
                        "name": g.name,
                        "kind": g.kind,
                        "symbols": [asdict(x) for x in g.symbols],
                    }
                    for g in self.watch.groups
                ],
                "overview": list(self.watch.overview),
                "feeds": self.feeds,
                "ranges": {"yahoo": list(YAHOO_RANGES), "coin": ["live", *COIN_RANGES]},
            }
            self._page = dashboard.render(page_data).encode("utf-8")
            self._state = json.loads(path.read_text(encoding="utf-8"))
            self._recon = page_data["recon"]
            self._risk = page_data["risk"]
            self._quality = page_data["quality"]
            self._key = key

    def set_feeds(self, feeds: Collection[dict]) -> None:
        """告诉页面有哪几路数据。页面是缓存的，所以要作废重做。"""
        with self._lock:
            self.feeds = list(feeds)
            self._key = ""

    def tickers(self) -> list[str]:
        self._refresh()
        return list(self._state["shares"])

    def page(self) -> bytes:
        self._refresh()
        return self._page

    def tick(self, now: float | None = None) -> None:
        """记一个净值点和每种加密货币的一个价格点。"""
        self._refresh()
        now = time.time() if now is None else now
        quotes = self.book.quotes()
        nav = live_account(self._state, quotes)["nav"]
        self.book.record("nav", now, nav)
        # 落盘：一分钟一个点。休市时净值不动就不记
        quiet = phase(datetime.fromtimestamp(now, sessions.NEW_YORK), self.closed)
        self.log.add(now, nav, quiet=quiet == "closed")
        for coin in self.watch.coins:
            if coin.id in quotes:
                self.book.record(coin.id, now, quotes[coin.id]["price"])
        self.sample_spreads(now)

    def sample_spreads(self, now: float, wait: bool = False) -> bool:
        """交易时段里每隔 SAMPLE_EVERY 秒采一次买卖价差。在另一个线程里拿，不挡估值。

        只多写 paper/spreads.csv 这一个文件。返回这次有没有去采。
        """
        when = datetime.fromtimestamp(now, sessions.NEW_YORK)
        if (
            self._sampling
            or now - self._sampled < costs.SAMPLE_EVERY - 0.5
            or not costs.should_sample(when, self.closed)
        ):
            return False
        self._sampled = now
        self._sampling = True
        tickers = list(self._state["shares"])

        def work() -> None:
            try:
                costs.take_sample(self.root, tickers, now=now)
            finally:
                self._sampling = False

        worker = threading.Thread(target=work, daemon=True, name="spreads")
        worker.start()
        if wait:
            worker.join()
        return True

    def live(
        self, since: float = 0.0, panels_since: int = 0, now: float | None = None
    ) -> dict:
        self._refresh()
        now = time.time() if now is None else now
        quotes = self.book.quotes()
        coins = {c.id for c in self.watch.coins}
        panels, version = self.book.panels(panels_since)
        return {
            "time": now,
            "phase": phase(datetime.fromtimestamp(now, sessions.NEW_YORK), self.closed),
            "state_key": self._key,
            "account": live_account(self._state, quotes),
            "nav_series": self.book.series("nav", since),
            "quotes": {t: quote_row(q) for t, q in quotes.items() if t not in coins},
            "coins": {t: coin_row(q) for t, q in quotes.items() if t in coins},
            "panels": panels,
            "pv": version,
            "feeds": self.book.feeds(),
            "health": health.for_root(
                self.root,
                self._state,
                self._recon,
                self.closed,
                datetime.fromtimestamp(now, sessions.NEW_YORK),
                self.home,
                self._risk,
                self._quality,
                quality.quote_issues(
                    self._state, quotes, quality.usual_moves(self._quality)
                ),
            ),
        }

    def nav_history(self, days: int) -> dict:
        """落盘的实时净值，最近 days 个有记录的日子，抽到最多 NAV_POINTS 个点。"""
        days = max(1, min(int(days), 400))
        return {"days": days, "nav": thin(self.log.read(days), NAV_POINTS)}

    def restore(self, now: float | None = None) -> int:
        """服务刚起来时，把最近一天落盘的净值放回内存，页面上的曲线接着画。"""
        now = time.time() if now is None else now
        points = [p for p in self.log.read(2) if now - RESTORE_SECONDS < p[0] <= now]
        self.book.preload("nav", points)
        return len(points)

    # ----- 单个标的的详情：点开才拉 -----

    def _cached(self, key: tuple, ttl: float, make: Callable[[], object]) -> object:
        """同一个东西在 ttl 秒内只向外面要一次。"""
        now = time.time()
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
        value = make()
        with self._lock:
            self._cache[key] = (now + ttl, value)
        return value

    def detail(self, symbol: str, span: str) -> dict | None:
        """K 线，加密货币另有深度和最近成交。只认看板上有的标的，别的返回 None。"""
        coin = next((c for c in self.watch.coins if c.id == symbol), None)
        if coin is not None:
            return self._coin_detail(coin, span)
        if symbol in {*self.tickers(), *self.watch.market_ids()}:
            return self._yahoo_detail(symbol, span)
        return None

    def _yahoo_detail(self, symbol: str, span: str) -> dict:
        span = span if span in YAHOO_RANGES else "1d"
        chart = self._cached(
            ("chart", symbol, span),
            CHART_TTL.get(span, 300.0),
            lambda: parse_chart(self.http.get(chart_url(symbol, span))),
        )
        return {"symbol": symbol, "kind": "yahoo", "range": span, **chart}

    def _coin_detail(self, coin: Coin, span: str) -> dict:
        out: dict = {"symbol": coin.id, "kind": "coin"}
        if span == "live":
            out["range"] = "live"
            out["series"] = thin(self.book.series(coin.id), 600)
        else:
            span = span if span in COIN_RANGES else "1d"
            seconds, count = COIN_RANGES[span]
            url = coinbase_url(coin.id, "candles") + f"?granularity={seconds}"
            out["range"] = span
            out["candles"] = self._cached(
                ("candles", coin.id, span),
                min(60.0, seconds / 4),
                lambda: parse_candles(self.http.get(url), count),
            )
        out["depth"], out["trades"] = self._cached(
            ("tape", coin.id), 2.0, lambda: self._tape(coin)
        )
        return out

    def _tape(self, coin: Coin) -> tuple[dict | None, list | None]:
        """深度（Kraken）和最近成交（Coinbase）。拿不到的那样给 None，不影响 K 线。"""
        calls: list[Callable[[], object]] = [
            lambda: parse_trades(
                self.http.get(coinbase_url(coin.id, "trades") + "?limit=30")
            )
        ]
        if coin.kraken:
            url = f"https://api.kraken.com/0/public/Depth?pair={coin.kraken}&count=15"
            calls.append(lambda: parse_depth(self.http.get(url)))
        try:
            got = gather(calls)
        except OSError:
            return None, None
        return (got[1] if len(got) > 1 else None), got[0]

    def run_ticks(self) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                try:
                    self.tick()
                    self.book.feed("account", True)
                except (*FEED_ERRORS, RuntimeError) as e:
                    self.book.feed("account", False, describe(e))
                self._stop.wait(SERIES_STEP)

        threading.Thread(target=loop, daemon=True, name="ticks").start()

    def stop(self) -> None:
        self._stop.set()


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _text(self, status: int, message: str) -> None:
            self._send(status, "text/plain; charset=utf-8", message.encode("utf-8"))

        def _json(self, data: object) -> None:
            body = json.dumps(data, separators=(",", ":"))
            self._send(200, "application/json", body.encode("utf-8"))

        def do_GET(self) -> None:  # 标准库规定的名字
            # 只认本机的名字，免得别的网站借浏览器来读
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):
                self._text(403, "只能从本机访问")
                return
            url = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(url.query)

            def arg(name: str, default: str) -> str:
                return query.get(name, [default])[0]

            try:
                if url.path == "/":
                    self._send(200, "text/html; charset=utf-8", app.page())
                elif url.path == "/api/live":
                    self._json(app.live(float(arg("since", "0")), int(arg("pv", "0"))))
                elif url.path == "/api/history":
                    self._json(app.nav_history(int(arg("days", "5"))))
                elif url.path == "/api/detail":
                    data = app.detail(arg("symbol", ""), arg("range", "1d"))
                    if data is None:
                        self._text(404, "看板上没有这个标的")
                    else:
                        self._json(data)
                else:
                    self._text(404, "没有这个地址")
            except BrokenPipeError:
                pass
            except FEED_ERRORS as e:
                # 多半是外面的接口没拿到；页面会显示这句话，过一会儿再要
                self._text(502, f"没拿到数据：{describe(e)}")
            except Exception as e:  # noqa: BLE001 出什么错都回 500，不让服务线程死掉
                self._text(500, describe(e))

        def log_message(self, *args: object) -> None:
            pass

    return Handler


def serve(root: Path = ROOT, port: int = 8765, open_browser: bool = True) -> None:
    """起服务，直到按 Ctrl+C。模拟账户还没建时抛 SignalError。"""
    from quant.paper import SignalError, load_settings

    if not (root / "paper" / "state.json").exists():
        raise SignalError("还没有模拟账户。先运行 quant signal。")
    config = root / "config" / "live.toml"
    if config.exists():
        watch = load_watch(config)
    else:
        watch = Watch()
        print(f"没找到 {config}，只看模拟账户里的 ETF。", flush=True)
    book = Book()
    http = Http()
    app = App(
        root,
        book,
        load_settings(root / "config" / "paper.toml").closed_days,
        watch=watch,
        http=http,
    )
    feed = Feed(book, app.tickers(), watch, http)
    app.set_feeds(feed.meta())
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    feed.start()
    app.restore()
    app.run_ticks()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"实时看板在 {url}，按 Ctrl+C 停止。只读行情和模拟账户，不下单。", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("停了。")
    finally:
        feed.stop()
        app.stop()
        httpd.server_close()
