import json
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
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

from quant import costs, dashboard, data
from quant.paper import load_market
from quant.sessions import NEW_YORK

FIXED, TIERED = costs.PLANS


def market_of(root: Path):
    universe = data.load_universe("test", root / "config" / "universe.toml")
    return load_market(universe, root / "data" / "daily")


def at(d: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(d, time(hour, minute), tzinfo=NEW_YORK)


def raw_quote(bid: str, ask: str, status: str = "Open") -> dict:
    return {
        "data": {
            "marketStatus": status,
            "primaryData": {"bidPrice": bid, "askPrice": ask},
        }
    }


def test_commission_has_a_floor_a_cap_and_a_fee_on_sales():
    assert (FIXED.per_share, FIXED.minimum) == (0.005, 1.00)
    assert (TIERED.per_share, TIERED.minimum) == (0.0035, 0.35)
    # 小单子收每笔最低
    assert float(costs.commission(56, 29.03, FIXED)) == pytest.approx(1.00)
    assert float(costs.commission(56, 29.03, TIERED)) == pytest.approx(0.35)
    # 大单子按股数
    assert float(costs.commission(1000, 50.0, FIXED)) == pytest.approx(5.00)
    assert float(costs.commission(1000, 50.0, TIERED)) == pytest.approx(3.50)
    # 不超过成交金额的 1%：10 股每股 0.2 美元，成交 2 美元，最多收 2 美分
    assert float(costs.commission(10, 0.20, FIXED)) == pytest.approx(0.02)
    # 卖出另加证监会的费
    sale = 1000 * 50.0 * costs.SEC_FEE
    assert float(costs.commission(-1000, 50.0, FIXED)) == pytest.approx(5.00 + sale)
    # 没成交不收；数组也行
    assert float(costs.commission(0, 50.0, FIXED)) == 0.0
    got = costs.commission(np.array([0.0, 56.0, 1000.0]), np.array([50.0] * 3), FIXED)
    assert got.tolist() == pytest.approx([0.0, 1.00, 5.00])
    # 同样大的一笔，占成交金额的比例：小单子高得多
    small = float(costs.commission(3, 100.0, FIXED)) / 300
    large = float(costs.commission(300, 100.0, FIXED)) / 30000
    assert small == pytest.approx(1 / 300) and large == pytest.approx(0.00005)


def test_quote_parsing_keeps_only_usable_quotes():
    assert costs.parse_quote(raw_quote("$700.38", "$700.43")) == {
        "bid": 700.38,
        "ask": 700.43,
    }
    assert costs.parse_quote(raw_quote("$1,200.10", "$1,200.30"))["ask"] == 1200.3
    assert costs.parse_quote(raw_quote("N/A", "N/A")) is None  # 没有报价
    assert costs.parse_quote(raw_quote("$700.38", "$700.43", "Closed")) is None
    assert costs.parse_quote(raw_quote("$700.43", "$700.38")) is None  # 倒挂
    assert costs.parse_quote(raw_quote("$700.40", "$700.40")) is None  # 买卖同价
    assert costs.parse_quote(raw_quote("$10.00", "$10.50")) is None  # 宽得不像真的
    assert costs.parse_quote({"data": None}) is None
    url = costs.quote_url("SPY", "etf")
    assert url.endswith("/quote/SPY/info?assetclass=etf")


def test_sampling_only_in_the_regular_session_after_the_open():
    day = DAYS[START]
    assert not costs.should_sample(at(day, 9, 0))  # 盘前
    assert not costs.should_sample(at(day, 9, 30 + costs.OPEN_SKIP_MINUTES - 1))
    assert costs.should_sample(at(day, 9, 30 + costs.OPEN_SKIP_MINUTES))
    assert costs.should_sample(at(day, 15, 59))
    assert not costs.should_sample(at(day, 16, 0))  # 收盘之后
    saturday = date(2023, 5, 27)
    assert saturday.weekday() == 5 and not costs.should_sample(at(saturday, 11))
    assert not costs.should_sample(at(date(2023, 7, 4), 11))  # 独立日
    assert not costs.should_sample(at(day, 11), frozenset({day}))  # 临时休市


def test_samples_are_stored_and_summarized(tmp_path):
    root = make_root(tmp_path)
    empty = costs.spread_stats(root, TICKERS)
    assert empty["samples"] == 0 and empty["rows"]["AAA"]["half_bps"] is None

    quotes = {"AAA": (99.99, 100.01), "BBB": (49.95, 50.05), "CCC": None}

    def fetch(ticker: str) -> dict | None:
        if ticker == "DDD":
            raise OSError("断了")
        q = quotes[ticker]
        return None if q is None else {"bid": q[0], "ask": q[1]}

    got = costs.take_sample(root, TICKERS, fetch, now=1000.0)
    assert sorted(r["ticker"] for r in got) == ["AAA", "BBB"]  # 拿不到的跳过
    quotes["AAA"] = (99.97, 100.03)
    costs.take_sample(root, TICKERS, fetch, now=1300.0)
    quotes["AAA"] = (99.95, 100.05)
    costs.take_sample(root, TICKERS, fetch, now=1600.0)
    # 文件里混进一行坏的、一行倒挂的，都不算
    path = root / "paper" / costs.SPREADS
    path.write_text(
        path.read_text("utf-8") + "oops\n1700,AAA,100.05,99.95\n", encoding="utf-8"
    )

    stats = costs.spread_stats(root, TICKERS)
    assert stats["samples"] == 6 and stats["rounds"] == 3
    assert (stats["first"], stats["last"]) == (1000, 1600)
    aaa = stats["rows"]["AAA"]
    # 三次的半个价差是 1、3、5 个基点，中位数 3
    assert aaa["n"] == 3 and aaa["half_bps"] == pytest.approx(3.0, abs=0.01)
    assert 3.0 < aaa["wide_bps"] <= 5.0 and not aaa["enough"]
    assert stats["rows"]["BBB"]["half_bps"] == pytest.approx(10.0, abs=0.01)
    assert stats["rows"]["CCC"]["n"] == 0 and stats["rows"]["DDD"]["n"] == 0


def test_replay_trades_like_the_paper_account_and_never_looks_ahead(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    run_day(root, yahoo, DAYS[START + 1])
    state = read_state(root)
    market = market_of(root)
    start = pd.Timestamp(DAYS[START])

    out = costs.replay(market, start, state["initial_cash"])
    filled = out["filled"]
    # 建账户那天定的单，第二天成交：和模拟账户记下的一样
    first = {f["ticker"]: f["shares"] for f in state["history"][1]["fills"]}
    assert first, "测试数据第一天应该有单"
    assert {t: int(q) for t, q in filled.iloc[1].items() if q} == first
    assert (filled.iloc[0] == 0).all()  # 第一天只定单，不成交
    assert (filled == filled.round()).all().all()  # 整数份

    # 后面的价格被改掉，前面的成交不能变
    run_day(root, yahoo, DAYS[START + 40])
    long = costs.replay(market_of(root), start, state["initial_cash"])["filled"]
    for t in TICKERS:
        path = root / "data" / "daily" / f"{t}.parquet"
        df = pd.read_parquet(path)
        df.loc[df.index > pd.Timestamp(DAYS[START + 20])] *= 1.5
        df.to_parquet(path)
    changed = costs.replay(market_of(root), start, state["initial_cash"])["filled"]
    # 第 d 天成交的是第 d-1 天定的单，所以到第 21 天为止都不该变
    assert changed.iloc[:22].equals(long.iloc[:22])
    assert not changed.equals(long)


def test_small_accounts_pay_more_per_dollar_traded(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START + 200])
    market = market_of(root)
    start = pd.Timestamp(DAYS[300])

    small = costs.replay(market, start, 20_000)
    large = costs.replay(market, start, 2_000_000)
    assert small["trades"] > 50 and large["trades"] >= small["trades"]
    assert small["median_value"] < large["median_value"]
    for key in ("fixed", "tiered"):
        assert small["fees"][key]["bps"] > 3 * large["fees"][key]["bps"]
    # 固定费率每笔最低收得多，小账户上比阶梯贵
    assert small["fees"]["fixed"]["bps"] > small["fees"]["tiered"]["bps"]
    assert small["fees"]["fixed"]["at_minimum"] > 0.9
    # 手算一遍：每笔的佣金加起来，除以成交金额
    filled = small["filled"].to_numpy()
    price = market.close.loc[small["filled"].index, TICKERS].to_numpy()
    fee = costs.commission(filled, price, costs.PLANS[0]).sum()
    value = (np.abs(filled) * price).sum()
    assert small["fees"]["fixed"]["bps"] == pytest.approx(fee / value * 1e4, abs=0.01)
    assert small["traded"] == pytest.approx(value)


def test_report_compares_the_assumption_with_fees_and_spreads(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    for d in DAYS[START : START + 3]:
        run_day(root, yahoo, d)
    page = dashboard.page_data(root)
    c = page["costs"]
    assert c["assumed_bps"] == 5 and c["capital"] == 100_000
    assert [p["key"] for p in c["plans"]] == ["fixed", "tiered"]
    assert c["fees_checked"] and c["fees_source"].startswith("https://")
    # 模拟账户已经成交的：账上按假设扣的，和按费率会扣的
    state = read_state(root)
    fills = [f for h in state["history"] for f in h["fills"]]
    assert c["fills"]["n"] == len(fills) > 0
    assert c["fills"]["assumed"] == pytest.approx(
        sum(f["cost"] for f in fills), abs=0.01
    )
    assert c["fills"]["fixed"] >= len(fills) * 1.00 - 0.01
    # 还没采到价差：只按佣金算，并且说明白
    assert c["spread"]["samples"] == 0 and c["spread"]["half_bps"] is None
    assert c["all_in"]["cross"] is None and "还没采到" in c["verdict"]["detail"]
    assert [z["capital"] for z in c["sizes"]] == list(costs.SIZES)
    bps = [z["fixed"] for z in c["sizes"]]
    assert bps == sorted(bps, reverse=True)  # 账户越大越便宜
    mine = next(z for z in c["sizes"] if z["capital"] == c["capital"])
    assert mine["fixed"] == c["replay"]["fees"]["fixed"]["bps"]
    assert {r["ticker"] for r in c["rows"]} == set(TICKERS)
    # 成本更高，回测的年化不会更好
    assert c["cagr"]["measured_bps"] == pytest.approx(
        max(c["all_in"]["close"].values()), abs=0.01
    )
    if c["cagr"]["measured_bps"] > c["assumed_bps"]:
        assert c["cagr"]["measured"] <= c["cagr"]["assumed"] + 1e-9
        assert c["verdict"]["level"] == "warn"

    # 采到价差之后：盘中吃对手价要再加半个价差
    costs.take_sample(
        root, TICKERS, lambda t: {"bid": 99.98, "ask": 100.02}, now=1000.0
    )
    c2 = dashboard.page_data(root)["costs"]
    assert c2["spread"]["samples"] == 4 and c2["spread"]["covered"] == 4
    assert c2["spread"]["half_bps"] == pytest.approx(2.0, abs=0.01)
    for key, base in c2["all_in"]["close"].items():
        assert c2["all_in"]["cross"][key] == pytest.approx(base + 2.0, abs=0.02)
    assert c2["cagr"]["measured_bps"] == pytest.approx(
        c["cagr"]["measured_bps"] + 2.0, abs=0.02
    )
    # 静态页里带着
    text = dashboard.build(root).read_text(encoding="utf-8")
    assert _page_data(text)["costs"]["spread"]["samples"] == 4


def test_live_server_samples_spreads_every_few_minutes(tmp_path, monkeypatch):
    from quant.live import App, Book

    root = make_root(tmp_path)
    day = DAYS[START]
    run_day(root, FakeYahoo(make_frames()), day)
    calls: list[str] = []

    def fetch(ticker: str) -> dict:
        calls.append(ticker)
        return {"bid": 99.99, "ask": 100.01}

    monkeypatch.setattr(costs, "fetch_quote", fetch)
    app = App(root, Book(), home=tmp_path)
    app.tickers()  # 读进账户
    before = (root / "paper" / "state.json").read_bytes()

    assert not app.sample_spreads(at(day, 9, 35).timestamp(), wait=True)  # 刚开盘
    assert not app.sample_spreads(at(day, 18, 0).timestamp(), wait=True)  # 收盘后
    assert calls == []
    assert app.sample_spreads(at(day, 11, 0).timestamp(), wait=True)
    assert sorted(calls) == sorted(TICKERS)
    assert not app.sample_spreads(
        at(day, 11, 3).timestamp(), wait=True
    )  # 还没到 5 分钟
    assert app.sample_spreads(at(day, 11, 5).timestamp(), wait=True)
    stats = costs.spread_stats(root, TICKERS)
    assert stats["rounds"] == 2 and stats["samples"] == 2 * len(TICKERS)
    # 重启之后接着上次的时间算，不会马上再采一次
    again = App(root, Book(), home=tmp_path)
    again.tickers()
    assert not again.sample_spreads(at(day, 11, 7).timestamp(), wait=True)
    assert again.sample_spreads(at(day, 11, 10).timestamp(), wait=True)
    # 只多写了价差这一个文件，账户没动
    assert (root / "paper" / "state.json").read_bytes() == before
    assert json.loads(before)["asof"] == str(day)
