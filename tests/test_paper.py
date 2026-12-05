import json
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant import data
from quant.paper import (
    RECON_LIMIT,
    SignalError,
    load_market,
    reconcile,
    run_signal,
)
from quant.sessions import (
    NEW_YORK,
    is_session,
    last_finished_session,
    sessions_between,
)

UNIVERSE_TOML = """
[test.classes.equity]
tickers = ["AAA", "CCC"]

[test.classes.bond]
tickers = ["BBB"]

[test.classes.commodity]
tickers = ["DDD"]
"""
TICKERS = ["AAA", "CCC", "BBB", "DDD"]
DAYS = sessions_between(date(2021, 1, 4), date(2024, 6, 28))
START = 600  # 模拟账户在第 600 个交易日建立，之前的历史够算信号


def make_frames(seed: int = 7) -> dict[str, pd.DataFrame]:
    """造四只标的的日线。AAA 每季度分红，BBB 每月分红，收盘价在除息日掉下去，复权价不掉。"""
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(DAYS, name="date")
    drift = {"AAA": 0.0007, "CCC": -0.0002, "BBB": 0.0003, "DDD": 0.0005}
    vol = {"AAA": 0.011, "CCC": 0.014, "BBB": 0.004, "DDD": 0.017}
    payout = {
        "AAA": (63, 0.004),
        "BBB": (21, 0.003),
    }  # 每隔多少天分一次，每次占价格多少
    frames = {}
    for t in TICKERS:
        total = 100 * np.cumprod(1 + rng.normal(drift[t], vol[t], len(idx)))
        factor = np.ones(len(idx))  # 复权价 / 收盘价
        if t in payout:
            every, rate = payout[t]
            for i in range(len(idx) - 1, 0, -1):
                factor[i - 1] = factor[i] * (1 - rate if i % every == 0 else 1.0)
        close = total / factor
        frames[t] = pd.DataFrame(
            {
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "adj_close": total,
                "volume": 1000,
            },
            index=idx,
        )
    return frames


class FakeYahoo:
    """假的数据源。through 是它“目前有”的最后一天；复权价按那天为基准重算，和 Yahoo 的做法一样。"""

    def __init__(self, frames: dict[str, pd.DataFrame]):
        self.frames = frames
        self.through: date = DAYS[-1]
        self.holes: set[tuple[str, date]] = set()
        self.calls: list[tuple[str, str]] = []

    def __call__(self, ticker: str, start: str) -> pd.DataFrame:
        self.calls.append((ticker, start))
        df = self.frames[ticker]
        df = df[df.index <= pd.Timestamp(self.through)].copy()
        df["adj_close"] = df["adj_close"] / (
            df["adj_close"].iloc[-1] / df["close"].iloc[-1]
        )
        df = df[df.index >= pd.Timestamp(start)]
        drop = [pd.Timestamp(d) for t, d in self.holes if t == ticker]
        return df.drop(index=[d for d in drop if d in df.index])


def after_close(d: date) -> datetime:
    return datetime.combine(d, time(18, 0), tzinfo=NEW_YORK)


def make_root(tmp_path: Path, initial_cash: float = 100_000) -> Path:
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "universe.toml").write_text(UNIVERSE_TOML, encoding="utf-8")
    (tmp_path / "config" / "paper.toml").write_text(
        f'universe = "test"\ninitial_cash = {initial_cash}\ncost_bps = 5\nclosed_days = []\n',
        encoding="utf-8",
    )
    return tmp_path


def run_day(root: Path, yahoo: FakeYahoo, d: date):
    yahoo.through = d
    return run_signal(after_close(d), root, yahoo)


def read_state(root: Path) -> dict:
    return json.loads((root / "paper" / "state.json").read_text(encoding="utf-8"))


def test_same_day_rerun_does_not_fill_twice(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    out = run_day(root, yahoo, DAYS[START + 1])

    state_bytes = (root / "paper" / "state.json").read_bytes()
    list_bytes = out.path.read_bytes()
    state = read_state(root)
    # 第二天确实成交了，否则这个测试什么也没测
    assert state["history"][-1]["fills"]
    assert sum(state["shares"].values()) > 0

    calls = len(yahoo.calls)
    again = run_day(root, yahoo, DAYS[START + 1])
    assert again.path == out.path
    assert (root / "paper" / "state.json").read_bytes() == state_bytes
    assert out.path.read_bytes() == list_bytes
    assert len(yahoo.calls) == calls  # 数据已是最新，不再联网

    # 第二天盘中再跑：最近收盘的还是前一天，同样不动
    morning = datetime.combine(DAYS[START + 2], time(10, 0), tzinfo=NEW_YORK)
    yahoo.through = DAYS[START + 2]  # 数据源里已经有一根没走完的当日线
    run_signal(morning, root, yahoo)
    assert (root / "paper" / "state.json").read_bytes() == state_bytes
    assert not (root / "paper" / "orders" / f"{DAYS[START + 2]}.md").exists()


def test_refuses_when_latest_day_is_missing(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    state_bytes = (root / "paper" / "state.json").read_bytes()

    # 收盘后运行，但数据源还停在前一天
    yahoo.through = DAYS[START]
    with pytest.raises(SignalError, match=str(DAYS[START + 1])):
        run_signal(after_close(DAYS[START + 1]), root, yahoo)
    assert (root / "paper" / "state.json").read_bytes() == state_bytes
    assert not (root / "paper" / "orders" / f"{DAYS[START + 1]}.md").exists()

    # 数据到了以后正常出清单
    out = run_day(root, yahoo, DAYS[START + 1])
    assert out.path.exists()


def test_refuses_when_one_ticker_misses_a_day_in_the_middle(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    state_bytes = (root / "paper" / "state.json").read_bytes()

    # 隔了三天才运行，其中 BBB 中间缺一天。不能拿前一天的价格顶上。
    yahoo.holes.add(("BBB", DAYS[START + 2]))
    yahoo.through = DAYS[START + 3]
    with pytest.raises(SignalError, match=f"BBB 缺 {DAYS[START + 2]}"):
        run_signal(after_close(DAYS[START + 3]), root, yahoo)
    assert (root / "paper" / "state.json").read_bytes() == state_bytes
    assert not (root / "paper" / "orders" / f"{DAYS[START + 3]}.md").exists()


def test_paper_account_matches_backtest(tmp_path):
    """每天跑一次，连跑 150 个交易日，模拟账户和回测引擎的净值差一直在 0.1% 以内。

    造的行情换手很高（150 天成交约 4 倍净值），比真实的基线难对。
    """
    initial_cash = 100_000
    root = make_root(tmp_path, initial_cash)
    yahoo = FakeYahoo(make_frames())
    for d in DAYS[START : START + 150]:
        out = run_day(root, yahoo, d)

    state = read_state(root)
    universe = data.load_universe("test", root / "config" / "universe.toml")
    recon = reconcile(state, load_market(universe, root / "data" / "daily"))
    assert recon is not None
    assert abs(recon.worst) < RECON_LIMIT
    assert "对账没过" not in out.path.read_text(encoding="utf-8")

    # 这段时间里确实有持仓、有交易、有分红，对账才有意义
    history = state["history"]
    assert sum(1 for h in history if h["fills"]) > 20
    assert sum(sum(h["dividends"].values()) for h in history) > 0
    assert abs(state["nav"] / initial_cash - 1) > 0.005


def test_dividends_are_what_keeps_the_account_in_line(tmp_path, monkeypatch):
    """分红不入账的话，对账会报出来。说明对账真的能发现记账错误。"""
    monkeypatch.setattr("quant.paper.DIVIDEND_EPS", 1.0)  # 等于永远不认分红
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    for d in DAYS[START : START + 150]:
        out = run_day(root, yahoo, d)
    assert "对账没过" in out.path.read_text(encoding="utf-8")


def test_catching_up_gives_same_account_as_running_daily(tmp_path):
    daily = make_root(tmp_path / "daily")
    lazy = make_root(tmp_path / "lazy")
    yahoo_a, yahoo_b = FakeYahoo(make_frames()), FakeYahoo(make_frames())
    for d in DAYS[START : START + 30]:
        run_day(daily, yahoo_a, d)
    run_day(lazy, yahoo_b, DAYS[START])
    run_day(lazy, yahoo_b, DAYS[START + 12])
    out = run_day(lazy, yahoo_b, DAYS[START + 29])

    a, b = read_state(daily), read_state(lazy)
    assert a["shares"] == b["shares"]
    assert a["pending"] == b["pending"]
    assert a["nav"] == pytest.approx(b["nav"], rel=1e-9)
    assert "有 16 个交易日没有运行" in out.path.read_text(encoding="utf-8")


def test_list_says_it_is_a_simulation(tmp_path):
    root = make_root(tmp_path)
    out = run_day(root, FakeYahoo(make_frames()), DAYS[START])
    text = out.path.read_text(encoding="utf-8")
    assert "这是模拟，不是下单建议" in text
    assert out.path.name == f"{DAYS[START]}.md"


def test_update_appends_only_missing_days_and_drops_unfinished_bar(tmp_path):
    frames = make_frames()
    yahoo = FakeYahoo({"DDD": frames["DDD"]})  # DDD 不分红，复权价不会改写
    yahoo.through = DAYS[START]
    data.update(["DDD"], pd.Timestamp(DAYS[START]), tmp_path, yahoo)
    before = pd.read_parquet(tmp_path / "DDD.parquet")
    assert before.index[-1] == pd.Timestamp(DAYS[START])

    # 数据源已经有后天的线（当它是没走完的），只要到明天为止
    yahoo.through = DAYS[START + 2]
    yahoo.calls.clear()
    done = data.update(["DDD"], pd.Timestamp(DAYS[START + 1]), tmp_path, yahoo)
    after = pd.read_parquet(tmp_path / "DDD.parquet")
    assert done["DDD"] == "补 1 天"
    assert after.index[-1] == pd.Timestamp(DAYS[START + 1])
    pd.testing.assert_frame_equal(after.iloc[:-1], before)
    # 只请求了最近十来天，没有重拉全部历史
    assert len(yahoo.calls) == 1
    assert pd.Timestamp(yahoo.calls[0][1]) > pd.Timestamp(DAYS[START - 10])


def test_update_refetches_whole_history_after_a_dividend(tmp_path):
    frames = make_frames()
    yahoo = FakeYahoo({"BBB": frames["BBB"]})
    ex_day = next(i for i in range(START, START + 30) if i % 21 == 0)
    yahoo.through = DAYS[ex_day - 1]
    data.update(["BBB"], pd.Timestamp(DAYS[ex_day - 1]), tmp_path, yahoo)
    before = pd.read_parquet(tmp_path / "BBB.parquet")

    yahoo.through = DAYS[ex_day]
    done = data.update(["BBB"], pd.Timestamp(DAYS[ex_day]), tmp_path, yahoo)
    after = pd.read_parquet(tmp_path / "BBB.parquet")
    assert "整段重拉" in done["BBB"]
    # 除息后之前的复权价整体下调，日收益不变
    assert after["adj_close"].iloc[0] < before["adj_close"].iloc[0]
    np.testing.assert_allclose(
        after["adj_close"].pct_change().iloc[1:-1],
        before["adj_close"].pct_change().iloc[1:],
        atol=1e-12,
    )


def test_sessions_calendar():
    assert not is_session(date(2026, 11, 26))  # 感恩节
    assert not is_session(date(2026, 4, 3))  # 耶稣受难日
    assert not is_session(date(2026, 7, 3))  # 独立日落在周六，周五休
    assert not is_session(date(2027, 1, 1))
    assert is_session(date(2021, 12, 31))  # 2022 年元旦在周六，前一天照常开市
    assert not is_session(date(2026, 11, 21))  # 周六
    assert is_session(date(2026, 11, 20))
    assert not is_session(date(2026, 11, 20), closed={date(2026, 11, 20)})

    monday_morning = datetime(2026, 11, 23, 8, 54, tzinfo=NEW_YORK)
    monday_evening = datetime(2026, 11, 23, 17, 30, tzinfo=NEW_YORK)
    just_closed = datetime(2026, 11, 23, 16, 5, tzinfo=NEW_YORK)
    assert last_finished_session(monday_morning) == date(2026, 11, 20)
    assert last_finished_session(just_closed) == date(2026, 11, 20)
    assert last_finished_session(monday_evening) == date(2026, 11, 23)
    # 感恩节当天晚上：最近收盘的是周三
    thanksgiving = datetime(2026, 11, 26, 20, 0, tzinfo=NEW_YORK)
    assert last_finished_session(thanksgiving) == date(2026, 11, 25)


def _page_data(html: str) -> dict:
    blob = html.split('<script id="data" type="application/json">')[1].split(
        "</script>"
    )[0]
    return json.loads(blob.replace("<\\/", "</"))


def test_dashboard_shows_the_same_orders_as_the_account(tmp_path):
    from quant.dashboard import build

    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    for d in DAYS[START : START + 30]:
        run_day(root, yahoo, d)
    before = (root / "paper" / "state.json").read_bytes()

    page = _page_data(build(root).read_text(encoding="utf-8"))
    state = read_state(root)

    # 页面只读：模拟账户的文件一个字节都不变
    assert (root / "paper" / "state.json").read_bytes() == before
    assert "这是模拟，不是下单建议" in page["disclaimer"]
    assert page["asof"] == state["asof"]
    assert page["account"]["nav"] == pytest.approx(state["nav"], abs=0.01)
    orders = {r["ticker"]: r["qty"] for r in page["positions"] if r["qty"]}
    assert orders == state["pending"]
    # 净值曲线和账户的历史一天对一天，回测重跑的那条和对账用的是同一个数
    assert page["history"]["dates"] == [h["date"] for h in state["history"]]
    recon = reconcile(state, load_market(*_market_args(root)))
    assert page["history"]["backtest"][-1] == pytest.approx(
        recon.backtest_nav, abs=0.01
    )
    assert page["recon"]["diff"] == pytest.approx(recon.diff, abs=1e-7)
    assert len(page["fills"]) == sum(len(h["fills"]) for h in state["history"])


def test_dashboard_does_not_use_data_after_the_account_date(tmp_path):
    """数据比模拟账户新（比如刚 download 过）时，页面上的数不能变。"""
    from quant.dashboard import build

    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    for d in DAYS[START : START + 5]:
        run_day(root, yahoo, d)
    first = _page_data(build(root).read_text(encoding="utf-8"))

    yahoo.through = DAYS[START + 12]
    data.update(TICKERS, pd.Timestamp(DAYS[START + 12]), root / "data" / "daily", yahoo)
    second = _page_data(build(root).read_text(encoding="utf-8"))
    for key in ("asof", "account", "positions", "history", "signals", "long_run"):
        assert first[key] == second[key], key


def test_dashboard_needs_an_account(tmp_path):
    from quant.dashboard import build

    with pytest.raises(SignalError):
        build(make_root(tmp_path))


def _market_args(root: Path):
    universe = data.load_universe("test", root / "config" / "universe.toml")
    return universe, root / "data" / "daily"
