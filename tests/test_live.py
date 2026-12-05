import json
import threading
import urllib.error
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer

import pytest
from test_paper import (
    DAYS,
    START,
    FakeYahoo,
    _page_data,
    make_frames,
    make_root,
    read_state,
    run_day,
)

from quant.live import App, Book, Feed, live_account, make_handler, phase
from quant.sessions import NEW_YORK
from quant.sources import (
    Coin,
    Group,
    Symbol,
    Watch,
    change_base,
    parse_btc,
    parse_candles,
    parse_chart,
    parse_coinbase_tick,
    parse_defi,
    parse_depth,
    parse_derivs,
    parse_eth,
    parse_global,
    parse_mood,
    parse_rss,
    parse_spark,
    parse_trades,
    pull_news,
)


class FakeHttp:
    """假的外部接口：按地址里的字样给固定的回答，记下都要过哪些地址。"""

    def __init__(self, answers: dict[str, object]) -> None:
        self.answers = answers
        self.urls: list[str] = []

    def get(self, url: str) -> object:
        self.urls.append(url)
        for part, answer in self.answers.items():
            if part in url:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise OSError(f"没有准备这个地址的回答：{url}")

    text = get

    def post(self, url: str, payload: object) -> object:
        return self.get(url)


def test_spark_takes_the_last_bar_that_has_a_price():
    raw = {
        "spark": {
            "result": [
                {
                    "symbol": "AAA",
                    "response": [
                        {
                            "meta": {
                                "regularMarketPrice": 10.0,
                                "regularMarketTime": 100,
                                "previousClose": 9.5,
                                "regularMarketDayHigh": 10.8,
                                "priceHint": 2,
                                "currentTradingPeriod": {
                                    "regular": {"start": 90, "end": 500}
                                },
                            },
                            "timestamp": [160, 220, 280],
                            "indicators": {"quote": [{"close": [10.5, 10.7, None]}]},
                        }
                    ],
                },
                # 没有分钟线（比如刚开机、还没成交）时退回收盘价
                {
                    "symbol": "BBB",
                    "response": [
                        {
                            "meta": {
                                "regularMarketPrice": 20.0,
                                "regularMarketTime": 100,
                            }
                        }
                    ],
                },
            ]
        }
    }
    got = parse_spark(raw)
    assert (got["AAA"]["price"], got["AAA"]["time"]) == (10.7, 220.0)
    assert got["AAA"]["spark"] == [10.5, 10.7]
    assert got["AAA"]["fields"] == {
        "prev_close": 9.5,
        "reg_price": 10.0,
        "reg_time": 100.0,
        "high": 10.8,
        "digits": 2.0,
        "reg_start": 90.0,
        "reg_end": 500.0,
    }
    assert (got["BBB"]["price"], got["BBB"]["time"]) == (20.0, 100.0)
    assert got["BBB"]["spark"] == []
    assert parse_spark({}) == {}


def test_change_is_measured_against_the_right_close():
    day = {"prev_close": 99.0, "reg_start": 1000.0, "reg_end": 2000.0}
    # 交易时段里：比上一个交易日的收盘
    assert (
        change_base({**day, "reg_price": 101.0, "reg_time": 1500.0, "time": 1520.0})
        == 99.0
    )
    # 盘后：比今天的收盘
    assert (
        change_base({**day, "reg_price": 101.0, "reg_time": 2000.0, "time": 2300.0})
        == 101.0
    )
    # 第二天盘前，Yahoo 的收盘价还是昨天那个：比昨天的收盘，不是前天的
    assert (
        change_base({**day, "reg_price": 101.0, "reg_time": 400.0, "time": 800.0})
        == 101.0
    )
    # 收盘后没有新的成交（指数）：还是比上一个交易日的收盘
    assert (
        change_base({**day, "reg_price": 101.0, "reg_time": 2000.0, "time": 2000.0})
        == 99.0
    )
    assert change_base({"prev_close": 5.0, "time": 1.0}) == 5.0


def test_book_keeps_the_newest_quote_and_rejects_bad_prices():
    book = Book()
    assert book.put("AAA", 10.0, 100.0, "a")
    assert not book.put("AAA", 9.0, 50.0, "b")  # 更早的一笔后到，不要
    assert not book.put("AAA", float("nan"), 200.0, "b")
    assert not book.put("AAA", -1.0, 200.0, "b")
    assert not book.put("AAA", None, 200.0, "b")
    assert book.quotes()["AAA"]["price"] == 10.0
    assert book.put("AAA", 11.0, 100.0, "b")
    assert book.quotes()["AAA"]["price"] == 11.0

    # 序列每 5 秒最多记一个点，since 只给之后的
    for t in (100.0, 101.0, 105.0, 106.0, 110.0):
        book.record("nav", t, t)
    assert [p[0] for p in book.series("nav")] == [100.0, 105.0, 110.0]
    assert [p[0] for p in book.series("nav", since=105.0)] == [110.0]

    # 页面拿收到的最后一个时间来要后面的点，同一个点不能再发一遍
    book.record("btc", 200.04, 1.0)
    book.record("btc", 205.07, 2.0)
    last = book.series("btc")[-1][0]
    assert book.series("btc", since=last) == []


def test_live_account_reprices_holdings_but_not_pending_orders():
    state = {
        "cash": 1000.0,
        "nav": 3000.0,
        "initial_cash": 2500.0,
        "shares": {"AAA": 10, "BBB": 5},
        "last_close": {"AAA": 100.0, "BBB": 200.0},
        "pending": {"BBB": 100},  # 还没成交，不该影响估值
    }
    flat = live_account(state, {})
    assert flat["nav"] == pytest.approx(3000.0)
    assert flat["change"] == pytest.approx(0.0)
    assert flat["rows"]["AAA"]["time"] is None

    live = live_account(state, {"AAA": {"price": 110.0, "time": 5.0}})
    assert live["nav"] == pytest.approx(1000 + 10 * 110 + 5 * 200)
    assert live["change"] == pytest.approx(3100 / 3000 - 1)
    assert live["ret"] == pytest.approx(3100 / 2500 - 1)
    assert live["rows"]["AAA"]["chg"] == pytest.approx(0.10)
    assert live["rows"]["AAA"]["weight"] == pytest.approx(1100 / 3100)
    assert live["rows"]["BBB"]["chg"] == pytest.approx(0.0)
    assert live["invested"] == pytest.approx(2100 / 3100)


def test_phase_follows_new_york_hours():
    def at(day: int, hour: int, minute: int = 0) -> str:
        return phase(datetime(2026, 11, day, hour, minute, tzinfo=NEW_YORK))

    assert at(24, 3, 59) == "closed"
    assert at(24, 4) == "pre"
    assert at(24, 9, 30) == "regular"
    assert at(24, 15, 59) == "regular"
    assert at(24, 16) == "post"
    assert at(24, 20) == "closed"
    assert at(26, 12) == "closed"  # 感恩节
    assert at(28, 12) == "closed"  # 周六


def test_feed_puts_quotes_from_both_sources_into_the_book():
    meta = {"regularMarketPrice": 12.0, "regularMarketTime": 300, "previousClose": 11.0}
    spark = {"spark": {"result": [{"symbol": "AAA", "response": [{"meta": meta}]}]}}
    http = FakeHttp(
        {
            "spark": spark,
            "/ticker": {"price": "60000.5", "time": "2026-11-24T12:00:00.123456789Z"},
            "/stats": {"open": "61000", "high": "62000", "low": "59000"},
        }
    )
    watch = Watch(
        coins=(Coin("BTC-USD", "比特币"),),
        groups=(Group("指数", tuple(Symbol(f"^I{i}", "某指数") for i in range(25))),),
    )
    book = Book()
    feed = Feed(book, ["AAA", "BBB"], watch, http)
    feed.pull_spark()
    feed.pull_coinbase(stats=True)
    feed._on_tick({"id": "AAA", "price": 12.5, "time": "400000"})
    feed._on_tick({"id": "ZZZ", "price": 1.0, "time": "400000"})  # 没订的不收

    # 账户里的 ETF 一批、用 1 分钟线；别的 25 个代码按 20 个一批分成两批、用 5 分钟线
    sparks = [u for u in http.urls if "spark" in u]
    assert len(sparks) == 3
    assert sum("AAA,BBB" in u and "interval=1m" in u for u in sparks) == 1
    assert sum("interval=5m" in u for u in sparks) == 2

    quotes = book.quotes()
    assert set(quotes) == {"AAA", "BTC-USD"}
    assert quotes["AAA"]["price"] == 12.5
    assert quotes["AAA"]["time"] == 400.0
    assert quotes["AAA"]["prev_close"] == 11.0
    assert quotes["BTC-USD"]["price"] == 60000.5
    assert quotes["BTC-USD"]["open_24h"] == 61000.0
    assert quotes["BTC-USD"]["time"] == pytest.approx(
        datetime.fromisoformat("2026-11-24T12:00:00.123456+00:00").timestamp()
    )

    # 推送来的一笔：价格之外的字段也记下
    feed.on_coin_tick(
        {
            "type": "ticker",
            "product_id": "BTC-USD",
            "price": "60100",
            "time": "2026-11-24T12:00:05Z",
            "open_24h": "61000",
            "best_bid": "60099.5",
            "best_ask": "60100.5",
            "volume_24h": "1234.5",
        }
    )
    feed.on_coin_tick({"type": "subscriptions"})  # 不是行情的消息不管
    feed.on_coin_tick({"type": "ticker", "product_id": "XXX-USD", "price": "1"})
    btc = book.quotes()["BTC-USD"]
    assert (btc["price"], btc["bid"], btc["ask"]) == (60100.0, 60099.5, 60100.5)
    assert "XXX-USD" not in book.quotes()
    assert book.feeds()["coin_stream"]["ok"]


def test_book_only_hands_out_panels_that_changed():
    book = Book()
    book.set_panel("mood", {"value": 13})
    book.set_panel("sparks", {"AAA": [1, 2]}, merge=True)
    panels, version = book.panels()
    assert set(panels) == {"mood", "sparks"}
    assert book.panels(version) == ({}, version)
    book.set_panel("sparks", {"BBB": [3, 4]}, merge=True)
    panels, newer = book.panels(version)
    assert panels == {"sparks": {"AAA": [1, 2], "BBB": [3, 4]}}
    assert newer > version


def test_market_and_chain_answers_are_turned_into_page_data():
    tick = parse_coinbase_tick(
        {"type": "ticker", "product_id": "ETH-USD", "price": "1700", "time": "bad"}
    )
    assert tick is not None and tick[0] == "ETH-USD" and tick[1] == 1700.0
    assert parse_coinbase_tick({"type": "heartbeat"}) is None

    # Coinbase 的 K 线新的在前，[时间, 低, 高, 开, 收, 量]
    assert parse_candles([[200, 9, 12, 10, 11, 5], [100, 8, 10, 9, 10, 4]], 5) == [
        [100, 9, 10, 8, 10, 4],
        [200, 10, 12, 9, 11, 5],
    ]
    depth = parse_depth(
        {
            "error": [],
            "result": {
                "XXBTZUSD": {
                    "bids": [["99.5", "1.5", 1], ["99.0", "2", 1]],
                    "asks": [["100.5", "0.5", 1]],
                }
            },
        }
    )
    assert depth == {"bids": [[99.5, 1.5], [99.0, 2.0]], "asks": [[100.5, 0.5]]}
    with pytest.raises(ValueError):
        parse_depth({"error": ["EQuery:Unknown asset pair"]})
    # 挂的是卖单被吃掉，是主动买
    trades = parse_trades(
        [
            {
                "time": "2026-11-24T12:00:00Z",
                "price": "100",
                "size": "0.5",
                "side": "sell",
            }
        ]
    )
    assert trades[0][1:] == [100.0, 0.5, "buy"]

    chart = parse_chart(
        {
            "chart": {
                "result": [
                    {
                        "meta": {"longName": "某 ETF", "fiftyTwoWeekHigh": 120},
                        "timestamp": [100, 200, 300],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [10, None, 11],
                                    "high": [12, None, 13],
                                    "low": [9, None, 10],
                                    "close": [11, None, 12],
                                    "volume": [1000, None, None],
                                }
                            ]
                        },
                    }
                ]
            }
        }
    )
    assert chart["candles"] == [[100, 10, 12, 9, 11, 1000], [300, 11, 13, 10, 12, 0]]
    assert chart["meta"] == {"name": "某 ETF", "high_52w": 120}

    row = parse_derivs(
        {
            "lastFundingRate": "0.0001",
            "markPrice": "101",
            "indexPrice": "100",
            "nextFundingTime": 2000000,
        },
        {"openInterest": "500"},
        [{"longAccount": "0.7"}],
        None,  # Bybit 没拿到，只给 Binance 的
    )
    assert set(row) == {"binance"}
    assert row["binance"]["funding"] == 0.0001
    assert row["binance"]["basis"] == pytest.approx(0.01)
    assert (row["binance"]["oi"], row["binance"]["long"]) == (500.0, 0.7)
    assert row["binance"]["next"] == 2000.0
    assert parse_derivs(None, None, None, None) == {}

    mood = parse_mood(
        {
            "data": [
                {
                    "value": "13",
                    "value_classification": "Extreme Fear",
                    "timestamp": "9",
                },
                {"value": "40", "value_classification": "Fear", "timestamp": "8"},
            ]
        }
    )
    assert (mood["value"], mood["label"], mood["history"]) == (13, "极度恐惧", [40, 13])

    world = parse_global(
        {
            "data": {
                "total_market_cap": {"usd": 2e12},
                "total_volume": {"usd": 7e10},
                "market_cap_percentage": {"btc": 57.5, "eth": 9.8},
                "market_cap_change_percentage_24h_usd": -5.0,
            }
        },
        [
            {
                "market_cap_rank": 1,
                "symbol": "btc",
                "name": "Bitcoin",
                "current_price": 6e4,
                "price_change_percentage_24h_in_currency": -2.5,
            }
        ],
    )
    assert world["mcap"] == 2e12 and world["btc_share"] == pytest.approx(0.575)
    assert world["mcap_chg"] == pytest.approx(-0.05)
    assert world["top"][0]["sym"] == "BTC" and world["top"][0]["h24"] == pytest.approx(
        -0.025
    )
    assert world["top"][0]["h1"] is None

    btc = parse_btc(
        {"fastestFee": 3, "halfHourFee": 2, "hourFee": 1},
        {"count": 5000, "vsize": 2_500_000},
        [
            {
                "height": 839_999,
                "timestamp": 50,
                "tx_count": 3000,
                "size": 1_500_000,
                "extras": {
                    "medianFee": 2.5,
                    "reward": 312_500_000,
                    "pool": {"name": "某矿池"},
                },
            }
        ],
    )
    assert btc["fees"]["fast"] == 3 and btc["mempool"]["count"] == 5000
    assert btc["halving"] == {"left": 1, "height": 840_000}
    assert btc["blocks"][0]["reward"] == 3.125 and btc["blocks"][0]["pool"] == "某矿池"
    assert parse_btc(None, None, None) == {}

    eth = parse_eth(
        [
            {"id": 2, "result": hex(3_000_000_000)},
            {
                "id": 1,
                "result": {
                    "oldestBlock": hex(100),
                    "baseFeePerGas": [
                        hex(1_000_000_000),
                        hex(2_000_000_000),
                        hex(4_000_000_000),
                    ],
                    "gasUsedRatio": [0.4, 0.6],
                    "reward": [[hex(500_000_000)], [hex(1_500_000_000)]],
                },
            },
        ]
    )
    assert eth["block"] == 101 and eth["base"] == 4.0 and eth["tip"] == 1.0
    assert eth["used"] == pytest.approx(0.5) and eth["blob"] == 3.0

    defi = parse_defi(
        [{"name": "小链", "tvl": 1.0}, {"name": "大链", "tvl": 9.0}],
        {
            "peggedAssets": [
                {
                    "symbol": "AAA",
                    "name": "A",
                    "circulating": {"peggedUSD": 110.0},
                    "circulatingPrevWeek": {"peggedUSD": 100.0},
                },
                {"symbol": "BBB", "name": "B", "circulating": {}},
            ]
        },
    )
    assert defi["tvl"] == 10.0 and defi["chains"][0]["name"] == "大链"
    assert defi["stable"] == 110.0 and defi["stable_chg"] == pytest.approx(0.10)
    assert (
        defi["stables"][0]["chg"] == pytest.approx(0.10)
        and defi["stables"][1]["chg"] is None
    )


def test_news_keeps_only_real_links_and_survives_a_broken_feed():
    rss = """<?xml version="1.0"?><rss version="2.0"><channel>
      <item><title>  First   headline </title><link>https://example.com/a</link>
        <pubDate>Tue, 24 Nov 2026 12:00:00 GMT</pubDate></item>
      <item><title>Script</title><link>javascript:alert(1)</link></item>
      <item><title></title><link>https://example.com/empty</link></item>
      <item><title>No date</title><link>http://example.com/b</link></item>
    </channel></rss>"""
    items = parse_rss(rss, "来源甲")
    assert [i["title"] for i in items] == ["First headline", "No date"]
    assert (
        items[0]["t"] == datetime.fromisoformat("2026-11-24T12:00:00+00:00").timestamp()
    )
    assert items[1]["t"] is None

    http = FakeHttp(
        {"good": rss, "broken": "<rss><channel><item>", "down": OSError("x")}
    )
    news = pull_news(
        http, [("甲", "https://good"), ("乙", "https://broken"), ("丙", "https://down")]
    )
    assert [i["src"] for i in news["items"]] == ["甲", "甲"]
    assert news["failed"] == ["乙", "丙"]


def _get(url: str, host: str | None = None) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"Host": host} if host else {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server_reprices_the_account_and_never_writes_to_it(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    for d in DAYS[START : START + 30]:
        run_day(root, yahoo, d)
    state_path = root / "paper" / "state.json"
    before = state_path.read_bytes()
    state = read_state(root)
    held = next(t for t, n in state["shares"].items() if n > 0)

    candles = [[200, 9, 12, 10, 11, 5], [100, 8, 10, 9, 10, 4]]
    http = FakeHttp(
        {
            "/candles": candles,
            "/trades": [
                {
                    "time": "2026-11-24T12:00:00Z",
                    "price": "6e4",
                    "size": "1",
                    "side": "buy",
                }
            ],
            "kraken": OSError("深度拿不到"),
            "finance/chart": {
                "chart": {
                    "result": [
                        {
                            "meta": {},
                            "timestamp": [100],
                            "indicators": {
                                "quote": [
                                    {"open": [1], "high": [2], "low": [1], "close": [2]}
                                ]
                            },
                        }
                    ]
                }
            },
        }
    )
    watch = Watch(
        coins=(Coin("BTC-USD", "比特币", kraken="XBTUSD", etf="AAA"),),
        groups=(Group("利率", (Symbol("^TNX", "10 年"),), kind="yield"),),
        overview=("^TNX", "BTC-USD"),
    )
    book = Book()
    feeds = [{"name": "quotes", "label": "行情", "every": 20.0}]
    app = App(root, book, watch=watch, http=http)
    assert app.tickers() == list(state["shares"])
    # 数据源的名单是读过账户之后才给的（要先知道有哪些标的），页面得跟着重做
    app.set_feeds(feeds)
    book.put(held, state["last_close"][held] * 1.02, 1000.0, "test")
    book.put("BTC-USD", 60000.0, 1000.0, "test")
    book.extra("BTC-USD", open_24h=50000.0)
    book.put("^TNX", 4.9, 1000.0, "test")
    book.extra("^TNX", prev_close=4.8)
    book.set_panel("mood", {"value": 13})
    app.tick(now=1000.0)
    app.tick(now=1005.0)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        status, body = _get(base + "/")
        assert status == 200
        page = _page_data(body.decode("utf-8"))
        assert page["live"]["poll_ms"] > 0
        assert page["live"]["coins"] == [
            {
                "id": "BTC-USD",
                "name": "比特币",
                "perp": "",
                "kraken": "XBTUSD",
                "etf": "AAA",
            }
        ]
        assert page["live"]["groups"] == [
            {
                "name": "利率",
                "kind": "yield",
                "symbols": [{"id": "^TNX", "name": "10 年"}],
            }
        ]
        assert page["live"]["feeds"] == feeds
        # 实时页上的单和静态页一样，都是账户里记的那几笔
        assert {r["ticker"]: r["qty"] for r in page["positions"] if r["qty"]} == state[
            "pending"
        ]

        status, body = _get(base + "/api/live")
        assert status == 200
        live = json.loads(body)
        expected = (
            state["nav"] + state["shares"][held] * state["last_close"][held] * 0.02
        )
        assert live["account"]["nav"] == pytest.approx(expected)
        assert live["account"]["rows"][held]["chg"] == pytest.approx(0.02)
        assert live["state_key"] == page["live"]["state_key"]
        assert [p[0] for p in live["nav_series"]] == [1000.0, 1005.0]
        assert live["coins"] == {"BTC-USD": {"p": 60000.0, "t": 1000.0, "o": 50000.0}}
        assert live["quotes"]["^TNX"] == {"p": 4.9, "t": 1000.0, "b": 4.8}
        assert held in live["quotes"] and "BTC-USD" not in live["quotes"]
        assert live["panels"] == {"mood": {"value": 13}}

        # 第二次只要这之后的点，没变过的慢数据不再发一遍
        _, body = _get(base + f"/api/live?since=1000&pv={live['pv']}")
        again = json.loads(body)
        assert [p[0] for p in again["nav_series"]] == [1005.0]
        assert again["panels"] == {}

        # 详情：加密货币给 K 线和成交，深度拿不到就空着；实时那档用服务自己记的点
        status, body = _get(base + "/api/detail?symbol=BTC-USD&range=1w")
        detail = json.loads(body)
        assert status == 200 and detail["range"] == "1w"
        assert detail["candles"][0] == [100, 9, 10, 8, 10, 4]
        assert detail["trades"][0][3] == "sell" and detail["depth"] is None
        assert any("granularity=3600" in u for u in http.urls)
        _, body = _get(base + "/api/detail?symbol=BTC-USD&range=live")
        assert [p[1] for p in json.loads(body)["series"]] == [60000.0, 60000.0]
        _, body = _get(base + f"/api/detail?symbol={held}&range=5y")
        assert json.loads(body)["candles"] == [[100, 1, 2, 1, 2, 0]]
        # 短时间内再要同一个东西，不再去问外面
        asked = len(http.urls)
        _get(base + f"/api/detail?symbol={held}&range=5y")
        assert len(http.urls) == asked
        # 看板上没有的标的不给查，免得变成谁都能用的转发器
        assert _get(base + "/api/detail?symbol=TSLA")[0] == 404

        assert _get(base + "/nothing")[0] == 404
        # 别的网站借浏览器来读（Host 不是本机）要挡掉
        assert _get(base + "/api/live", host="evil.example")[0] == 403
    finally:
        httpd.shutdown()
        httpd.server_close()

    assert state_path.read_bytes() == before

    # 跑过下一天的信号，页面换成新的一天，state_key 跟着变
    run_day(root, yahoo, DAYS[START + 30])
    again = app.live()
    assert again["state_key"] != live["state_key"]
    assert _page_data(app.page().decode("utf-8"))["asof"] == str(DAYS[START + 30])


def test_landing_tab_puts_todays_work_before_market_background():
    """落地页先是今天要做的事、账户、风险、信号变化、自己交易的标的，行情参考在后面。"""
    from quant import dashboard

    text = dashboard.TEMPLATE.read_text(encoding="utf-8")
    view = text[text.index('id="v-overview"') : text.index('id="v-account"')]
    order = ["ov-todo", "ov-account", "ov-risk", "ov-signals", "ov-own", "ref-sec"]
    spots = [view.index(f'id="{name}"') for name in order]
    assert spots == sorted(spots)
    # 指数、涨跌榜、市场温度都在“市场参考”那一节里面
    ref = view[view.index('id="ref-sec"') :]
    for name in ("ov-cards", "ov-movers", "ov-mood"):
        assert f'id="{name}"' in ref
    # 标签：每天要看的四页在前，参考的五页在后，中间有分隔
    tabs = text[text.index("const TABS = [") :].split("];", 1)[0]
    names = [part.split('"')[1] for part in tabs.split("[")[2:]]
    assert names == [
        "overview",
        "account",
        "risk",
        "log",
        "markets",
        "crypto",
        "chain",
        "news",
        "sources",
    ]
    assert 'id === "markets" ? `<span class="tab-sep"' in text
