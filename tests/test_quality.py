import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_ops import levels, ny
from test_paper import (
    DAYS,
    START,
    TICKERS,
    FakeYahoo,
    _page_data,
    make_frames,
    make_root,
    read_state,
    run_day,
)

from quant import data, health, history, quality
from quant.daily import run_daily
from quant.paper import load_market


def market_of(root: Path):
    universe = data.load_universe("test", root / "config" / "universe.toml")
    return load_market(universe, root / "data" / "daily")


def stored(root: Path, ticker: str) -> pd.DataFrame:
    return pd.read_parquet(root / "data" / "daily" / f"{ticker}.parquet")


def rewrite(root: Path, ticker: str, df: pd.DataFrame) -> None:
    df.to_parquet(root / "data" / "daily" / f"{ticker}.parquet")


def same_as_ours(root: Path, wrong: dict[tuple[str, str], float] | None = None):
    """假的第二来源：收盘价和本地一样，wrong 里的（标的, 日期）乘上给定的倍数。"""
    wrong = wrong or {}

    def fetch(ticker: str, start: date, end: date) -> dict[str, float]:
        df = stored(root, ticker)
        df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        return {
            str(d.date()): round(float(c) * wrong.get((ticker, str(d.date())), 1.0), 2)
            for d, c in df["close"].items()
        }

    return fetch


def by_key(result: dict) -> dict[str, dict]:
    return {c["key"]: c for c in result["checks"]}


def test_clean_data_passes_and_says_what_was_checked(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    history.record_days(root, read_state(root), market_of(root))

    # 没核对过第二来源：那一项是“还没核对”，不算问题
    result = quality.for_root(root)
    assert {k: c["level"] for k, c in by_key(result).items()} == {
        "bars": "ok",
        "second": "idle",
        "spike": "ok",
        "revision": "ok",
    }
    assert result["ok"] and result["headline"]["level"] == "ok"
    assert not (root / "paper" / quality.REPORT).exists()  # 不联网的这种不存盘

    # 核对了：四项都过，结果存盘，之后不联网也读得到
    result = quality.for_root(root, same_as_ours(root))
    assert by_key(result)["second"]["level"] == "ok"
    assert all(r["checked"] == quality.RECENT for r in result["second"]["rows"])
    assert quality.for_root(root)["second"] == result["second"]
    # 核对之后本地数据又变了：不联网也看得出来，用的是存着的第二来源收盘价
    df = stored(root, "CCC")
    df.iloc[-1, :5] *= 1.01
    rewrite(root, "CCC", df)
    again = quality.for_root(root)
    assert by_key(again)["second"]["level"] == "warn"
    assert [r["ticker"] for r in again["second"]["rows"] if r["diffs"]] == ["CCC"]
    df.iloc[-1, :5] /= 1.01
    rewrite(root, "CCC", df)
    row = result["bars"][0]
    assert row["ticker"] == TICKERS[0] and row["rows"] == START + 1
    assert row["gaps"] == row["extra"] == row["bad_values"] == row["factor"] == 0
    assert 0.005 < row["usual_move"] < 0.02  # 造数据时日波动 1.1%


def test_broken_bars_are_found():
    frames = {t: f.iloc[: START + 1].copy() for t, f in make_frames().items()}
    days = quality.calendar(frames)
    assert len(days) == START + 1

    def kinds(ticker: str, df: pd.DataFrame) -> set[str]:
        return {p["kind"] for p in quality.check_bars(ticker, df, days)["problems"]}

    good = frames["AAA"]
    assert kinds("AAA", good) == set()
    # 缺一天
    row = quality.check_bars("AAA", good.drop(index=good.index[-10]), days)
    assert row["gaps"] == 1 and row["problems"][0]["date"] == str(DAYS[START - 9])
    # 多出一个别人都没有的日子（周六）
    last = pd.Timestamp(DAYS[START])
    saturday = last + pd.Timedelta(days=5 - last.weekday())
    assert saturday.weekday() == 5
    extra = pd.concat([good, good.iloc[[-1]].set_axis([saturday])])
    assert kinds("AAA", extra) == {"extra"}
    # 日期乱了、有重复
    assert "order" in kinds("AAA", pd.concat([good.iloc[5:], good.iloc[:6]]))
    # 价格不是正数、有空值
    bad = good.copy()
    bad.iloc[-3, bad.columns.get_loc("close")] = 0.0
    bad.iloc[-5, bad.columns.get_loc("adj_close")] = np.nan
    assert quality.check_bars("AAA", bad, days)["bad_values"] == 2
    # 复权价比收盘价还高
    off = good.copy()
    off.iloc[-4, off.columns.get_loc("adj_close")] *= 1.3
    assert "factor" in kinds("AAA", off)
    # 最近几天收盘价一动不动
    stuck = good.copy()
    stuck.iloc[-quality.FLAT_DAYS :, :5] = stuck.iloc[-quality.FLAT_DAYS, :5].to_numpy()
    assert kinds("AAA", stuck) == {"flat"}
    still = good.copy()
    still.iloc[-3:, :5] = still.iloc[-3, :5].to_numpy()
    assert kinds("AAA", still) == set()  # 三天一样历史上有过，不报


def test_spike_is_a_multiple_of_the_usual_move():
    # 每天正好涨跌 1%，平时的涨跌就是 1%
    n = 200
    steps = np.where(np.arange(n) % 2 == 0, 1.01, 1 / 1.01)
    idx = pd.bdate_range("2023-01-02", periods=n)
    prices = pd.Series(100 * np.cumprod(steps), index=idx)
    ratio = quality.spike_ratio(prices)
    assert ratio.iloc[: quality.SPIKE_MIN_DAYS].isna().all()  # 天数不够不算
    assert ratio.iloc[-1] == pytest.approx(1.0, rel=0.02)

    def last_ratio(move: float) -> float:
        bumped = prices.copy()
        bumped.iloc[-1] = bumped.iloc[-2] * (1 + move)
        return float(quality.spike_ratio(bumped).iloc[-1])

    assert last_ratio(0.07) == pytest.approx(7.0, rel=0.02)  # 不到 8 倍
    assert last_ratio(-0.09) == pytest.approx(9.0, rel=0.02)  # 过了
    # 平均只用之前的数据：最后一天自己再大，也不会把自己的倍数拉低
    assert last_ratio(0.5) == pytest.approx(50.0, rel=0.02)


def test_a_spike_needs_a_second_source_or_a_person(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    day = str(DAYS[START])
    df = stored(root, "DDD")
    df.iloc[-1, :5] *= 1.25  # 最后一天涨 25%，平时一天 1.7%
    rewrite(root, "DDD", df)

    # 第二来源没拿到：要人去核对
    spike = by_key(quality.for_root(root))["spike"]
    assert spike["level"] == "warn" and "DDD" in spike["detail"]
    # 第二来源那天的收盘价一样：是真行情，不报
    result = quality.for_root(root, same_as_ours(root))
    assert by_key(result)["spike"]["level"] == "ok"
    found = next(r for r in result["bars"] if r["ticker"] == "DDD")["spikes"]
    assert found[0]["date"] == day and found[0]["confirmed"]
    assert found[0]["times"] > quality.SPIKE
    # 第二来源说不是这个价：两项都报
    result = quality.for_root(root, same_as_ours(root, {("DDD", day): 0.8}))
    assert by_key(result)["spike"]["level"] == "warn"
    assert by_key(result)["second"]["level"] == "warn"
    assert result["headline"]["level"] == "warn" and not result["ok"]
    # 五个交易日之前的尖峰不再看
    old = stored(root, "AAA")
    old.iloc[-(quality.RECENT + 1), :5] *= 1.25
    old.iloc[-quality.RECENT :, :5] *= 1.25
    rewrite(root, "AAA", old)
    assert (
        next(r for r in quality.for_root(root)["bars"] if r["ticker"] == "AAA")[
            "spikes"
        ]
        == []
    )


def test_accept_silences_what_was_seen_but_not_broken_bars(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    day = str(DAYS[START])
    df = stored(root, "DDD")
    df.iloc[-1, :5] *= 1.25
    rewrite(root, "DDD", df)
    quality.for_root(root, same_as_ours(root, {("DDD", day): 0.8}))  # 存盘
    state, market = read_state(root), market_of(root)

    added = quality.accept(root, state, market)
    assert sorted(added) == [f"second|DDD|{day}", f"spike|DDD|{day}"]
    result = quality.for_root(root)
    assert result["ok"] and "看过了" in by_key(result)["second"]["title"]
    assert quality.accept(root, state, market) == []  # 再认一次，没有新的

    # 缺天不是“看一眼就行”的问题，认可不掉
    rewrite(root, "AAA", stored(root, "AAA").drop(index=pd.Timestamp(DAYS[START - 3])))
    assert quality.accept(root, state, market) == []
    assert by_key(quality.for_root(root))["bars"]["level"] == "warn"


def test_second_source_parsing_and_partial_failures(tmp_path):
    raw = {
        "data": {
            "tradesTable": {
                "rows": [
                    {"date": "11/24/2026", "close": "$33.76", "volume": "1"},
                    {"date": "11/23/2026", "close": "1,234.50", "volume": "1"},
                    {"date": "bad", "close": "x"},
                ]
            }
        }
    }
    assert quality.parse_second(raw) == {"2026-11-24": 33.76, "2026-11-23": 1234.5}
    assert quality.parse_second({"data": None, "status": {"rCode": 400}}) == {}
    url = quality.second_url("SPY", "etf", date(2026, 11, 18), date(2026, 11, 24))
    assert "/quote/SPY/historical" in url and "fromdate=2026-11-18" in url
    assert "assetclass=etf" in url and "todate=2026-11-24" in url

    root = make_root(tmp_path)
    run_day(root, FakeYahoo(make_frames()), DAYS[START])
    good = same_as_ours(root)

    def patchy(ticker: str, start: date, end: date) -> dict[str, float]:
        if ticker == "AAA":
            raise OSError("断了")
        return {} if ticker == "BBB" else good(ticker, start, end)

    result = quality.for_root(root, patchy)
    status = {r["ticker"]: r["status"] for r in result["second"]["rows"]}
    assert status == {"AAA": "error", "BBB": "missing", "CCC": "ok", "DDD": "ok"}
    second = by_key(result)["second"]
    assert second["level"] == "ok" and "AAA、BBB 没拿到" in second["detail"]

    # 全都没拿到：不算问题，但要说没核对
    def dead(ticker: str, start: date, end: date) -> dict[str, float]:
        raise OSError("断了")

    result = quality.for_root(root, dead)
    assert by_key(result)["second"]["level"] == "idle" and result["ok"]

    # 存着的核对结果是前一天的：数据往前走了就不再用
    quality.for_root(root, good)
    run_day(root, FakeYahoo(make_frames()), DAYS[START + 1])
    assert quality.for_root(root)["second"] is None


def test_revised_history_shows_up_against_the_journal(tmp_path):
    root = make_root(tmp_path)
    frames = make_frames()
    yahoo = FakeYahoo(frames)
    for d in DAYS[START : START + 6]:
        run_day(root, yahoo, d)
        history.record_days(root, read_state(root), market_of(root))
    state = read_state(root)
    clean = quality.revisions(history.read_journal(root), state, market_of(root))
    assert clean["days"] == 6 and clean["changes"] == [] and clean["orders"] == []

    # 数据源把两天前 CCC 的收盘价改了 3%
    target = pd.Timestamp(DAYS[START + 3])
    df = stored(root, "CCC")
    df.loc[target, ["close", "adj_close"]] *= 1.03
    rewrite(root, "CCC", df)
    revised = quality.revisions(history.read_journal(root), state, market_of(root))
    closes = [c for c in revised["changes"] if c["field"] == "close"]
    assert [(c["date"], c["ticker"]) for c in closes] == [(str(target.date()), "CCC")]
    assert closes[0]["now"] == pytest.approx(closes[0]["was"] * 1.03, rel=1e-4)
    # 改的那天之前的记录不受影响（信号只用当天及之前的数据）
    assert min(c["date"] for c in revised["changes"]) == str(target.date())
    assert {c["ticker"] for c in revised["changes"]} == {"CCC"}

    result = quality.for_root(root)
    check = by_key(result)["revision"]
    assert check["level"] == "warn" and "被改过" in check["title"]

    # 看过了就不再报；数据再被改一次，又报
    assert quality.accept(root, state, market_of(root))
    assert by_key(quality.for_root(root))["revision"]["level"] == "ok"
    df.loc[target, ["close", "adj_close"]] *= 1.03
    rewrite(root, "CCC", df)
    assert by_key(quality.for_root(root))["revision"]["level"] == "warn"


def test_a_list_that_would_differ_now_is_the_loudest_finding(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    for d in DAYS[START : START + 3]:
        run_day(root, yahoo, d)
        history.record_days(root, read_state(root), market_of(root))
    # 当时记的清单和现在重算的不一样（这里直接改记录来造这个情况）
    path = root / "paper" / history.JOURNAL
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    rows[1]["orders"] = {"DDD": 999}
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    result = quality.for_root(root)
    found = result["revisions"]["orders"]
    assert [o["date"] for o in found] == [rows[1]["date"]]
    assert found[0]["was"] == {"DDD": 999} and found[0]["now"] != {"DDD": 999}
    check = by_key(result)["revision"]
    assert check["level"] == "warn" and "清单会不一样" in check["title"]


def test_daily_checks_data_alerts_once_and_records_it(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    sent: list[tuple[str, str]] = []
    wrong: dict[tuple[str, str], float] = {}

    def send(title: str, body: str) -> list[str]:
        sent.append((title, body))
        return ["test"]

    def go(d: date, hour: int = 18) -> dict:
        yahoo.through = d
        code = run_daily(
            ny(d, hour),
            root,
            yahoo,
            send,
            echo=lambda _: None,
            second=same_as_ours(root, wrong),
        )
        assert code == 0
        return health.read_runs(root)[-1]

    def data_alerts() -> list[str]:
        return [title for title, _ in sent if title.startswith("量化数据")]

    row = go(DAYS[START])
    assert row["data_ok"] and data_alerts() == []
    journal = history.read_journal(root)[-1]
    # 第一天还没有可比的每日记录
    assert journal["data"] == {
        "bars": "ok",
        "second": "ok",
        "spike": "ok",
        "revision": "idle",
    }
    page = _page_data((root / "paper" / "dashboard.html").read_text(encoding="utf-8"))
    assert page["quality"]["ok"] and page["journal"]["rows"][-1]["data"]
    assert levels(page["health"])["data"] == "ok"

    # 第二天两个来源对不上：提醒一次，信号照出
    day = DAYS[START + 1]
    wrong[("BBB", str(day))] = 1.02
    row = go(day)
    assert row["ok"] and not row["data_ok"] and "data:second" in row["alerts"]
    assert len(data_alerts()) == 1 and "对不上" in data_alerts()[0]
    assert read_state(root)["asof"] == str(day)  # 只报不拦
    assert history.read_journal(root)[-1]["data"] == {
        "bars": "ok",
        "second": "warn",
        "spike": "ok",
        "revision": "ok",
    }
    page = _page_data((root / "paper" / "dashboard.html").read_text(encoding="utf-8"))
    assert levels(page["health"])["data"] == "warn"
    # 当天再跑、还没好：不重复发
    assert "data:second" not in go(day, hour=21)["alerts"]
    assert len(data_alerts()) == 1

    # 好了之后再出问题，会再发
    wrong.clear()
    assert go(DAYS[START + 2])["data_ok"]
    wrong[("AAA", str(DAYS[START + 3]))] = 0.97
    assert "data:second" in go(DAYS[START + 3])["alerts"]
    assert len(data_alerts()) == 2


def test_daily_without_a_second_source_still_runs(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    yahoo.through = DAYS[START]
    # 默认的取数在测试里被换成断网的（conftest），等于第二来源整个不通
    assert (
        run_daily(ny(DAYS[START], 18), root, yahoo, lambda *_: [], echo=lambda _: None)
        == 0
    )
    row = health.read_runs(root)[-1]
    assert row["ok"] and row["data_ok"]
    assert not [a for a in row["alerts"] if a.startswith("data:")]
    assert history.read_journal(root)[-1]["data"]["second"] == "idle"


def test_live_quotes_far_from_the_close_are_flagged(tmp_path):
    from quant.live import App, Book

    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    held = None
    for d in DAYS[START : START + 60]:
        run_day(root, yahoo, d)
        state = read_state(root)
        held = next((t for t, q in state["shares"].items() if q), None)
        if held:
            break
    assert held is not None
    usual = quality.usual_moves(quality.for_root(root))
    close = state["last_close"][held]
    calm = {held: {"price": close * (1 + 2 * usual[held]), "time": 1.0}}
    wild = {held: {"price": close * (1 + 12 * usual[held]), "time": 1.0}}
    assert quality.quote_issues(state, calm, usual) == []
    notes = quality.quote_issues(state, wild, usual)
    assert len(notes) == 1 and held in notes[0] and "12 倍" in notes[0]
    # 没持仓的标的报价再离谱也不影响净值，不报
    other = next(t for t, q in state["shares"].items() if not q)
    far = {other: {"price": state["last_close"][other] * 3, "time": 1.0}}
    assert quality.quote_issues(state, far, usual) == []

    book = Book()
    app = App(root, book, home=tmp_path)
    now = ny(d, 18).timestamp()
    assert levels(app.live(now=now)["health"])["data"] == "ok"
    book.put(held, wild[held]["price"], now, "test")
    rows = app.live(now=now)["health"]
    item = next(r for r in rows if r["key"] == "data")
    assert item["level"] == "warn" and item["title"] == "现价可疑"
    assert held in item["detail"]
