import json
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import pytest
from test_ops import ny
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

from quant import data, health, history
from quant.daily import run_daily
from quant.paper import load_market
from quant.sessions import NEW_YORK


def market_of(root: Path):
    universe = data.load_universe("test", root / "config" / "universe.toml")
    return load_market(universe, root / "data" / "daily")


def stamp(d: date, hour: int, minute: int = 0, second: int = 0) -> float:
    return datetime.combine(d, time(hour, minute, second), tzinfo=NEW_YORK).timestamp()


def test_journal_gets_one_row_per_day_and_never_rewrites(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    assert history.record_days(root, read_state(root), market_of(root)) == [
        str(DAYS[START])
    ]
    # 同一天再记一次：什么都不加
    assert history.record_days(root, read_state(root), market_of(root)) == []

    # 隔了几天才跑：中间漏的日子补上，标成补记；最新那天不标
    run_day(root, yahoo, DAYS[START + 4])
    state = read_state(root)
    added = history.record_days(root, state, market_of(root))
    assert added == [str(d) for d in DAYS[START + 1 : START + 5]]
    rows = history.read_journal(root)
    assert [r["date"] for r in rows] == [h["date"] for h in state["history"]]
    assert [r["late"] for r in rows] == [False, True, True, True, False]
    for r, h in zip(rows, state["history"], strict=True):
        assert r["nav"] == pytest.approx(h["nav"], abs=0.01)
        assert r["cash"] == pytest.approx(h["cash"], abs=0.01)
        assert r["fills"] == len(h["fills"])
    # 某天清单上的单，就是下一个交易日成交的那些
    for r, nxt in zip(rows, state["history"][1:], strict=False):
        assert r["orders"] == {f["ticker"]: f["shares"] for f in nxt["fills"]}
    assert rows[-1]["orders"] == {t: q for t, q in state["pending"].items() if q}
    # 每只标的当天的收盘价、份数、信号都在
    last = rows[-1]["tickers"]
    market = market_of(root)
    day = pd.Timestamp(state["asof"])
    for t, held in state["shares"].items():
        assert last[t]["shares"] == held
        assert last[t]["close"] == pytest.approx(market.close.loc[day, t], abs=1e-4)
        assert last[t]["target"] == pytest.approx(
            market.targets.weight.loc[day, t], abs=1e-6
        )

    # 记下的不再改：文件前面的内容原样还在
    before = (root / "paper" / history.JOURNAL).read_text(encoding="utf-8")
    run_day(root, yahoo, DAYS[START + 5])
    history.record_days(root, read_state(root), market_of(root))
    after = (root / "paper" / history.JOURNAL).read_text(encoding="utf-8")
    assert after.startswith(before) and len(after.splitlines()) == 6


def test_journal_keeps_what_was_known_when_the_data_is_revised(tmp_path):
    root = make_root(tmp_path)
    frames = make_frames()
    yahoo = FakeYahoo(frames)
    run_day(root, yahoo, DAYS[START])
    run_day(root, yahoo, DAYS[START + 30])
    state = read_state(root)
    history.record_days(root, state, market_of(root))
    recorded = history.read_journal(root)[-1]

    # 数据源过后把历史改了：一年前的价格整体挪了一截
    for t in frames:
        path = root / "data" / "daily" / f"{t}.parquet"
        df = pd.read_parquet(path)
        df.loc[df.index[START - 250 : START - 200], ["close", "adj_close"]] *= 1.2
        df.to_parquet(path)
    redone = history.snapshot(state, market_of(root))
    changed = [
        t
        for t in recorded["tickers"]
        if redone["tickers"][t]["forecast"] != recorded["tickers"][t]["forecast"]
    ]
    assert changed, "改了历史价格，重算的信号应该变"
    # 记录里还是当时的
    assert history.record_days(root, state, market_of(root)) == []
    assert history.read_journal(root)[-1] == recorded


def test_snapshot_of_a_past_day_does_not_use_later_data(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    run_day(root, yahoo, DAYS[START + 20])
    early = read_state(root)
    early_market = market_of(root)
    then = history.snapshot(early, early_market)
    run_day(root, yahoo, DAYS[START + 40])
    state = read_state(root)
    past = next(s for s in history.past_states(state) if s["asof"] == early["asof"])
    assert past["shares"] == early["shares"] and past["pending"] == early["pending"]
    assert history.snapshot(past, market_of(root)) == then
    *_, newest = history.past_states(state)
    assert newest["shares"] == state["shares"] and newest["pending"] == state["pending"]


def test_backups_keep_one_file_per_day_and_drop_the_oldest(tmp_path):
    root = make_root(tmp_path)
    assert history.backup_state(root) is None
    yahoo = FakeYahoo(make_frames())
    for d in DAYS[START : START + 4]:
        run_day(root, yahoo, d)
        path = history.backup_state(root, keep=3)
        assert path.name == f"state-{d}.json"
        assert path.read_bytes() == (root / "paper" / "state.json").read_bytes()
        history.backup_state(root, keep=3)  # 同一天再备份一次，不多出文件
    names = sorted(p.name for p in (root / "paper" / history.BACKUPS).iterdir())
    assert names == [f"state-{d}.json" for d in DAYS[START + 1 : START + 4]]


def test_intraday_log_writes_a_point_a_minute(tmp_path):
    log = history.IntradayLog(tmp_path)
    d = date(2024, 3, 5)
    assert log.add(stamp(d, 10, 0, 0), 100_000.0)
    assert not log.add(stamp(d, 10, 0, 30), 100_010.0)  # 不到一分钟
    assert log.add(stamp(d, 10, 1, 0), 100_020.0)
    # 休市时净值没变不记，变了才记
    assert not log.add(stamp(d, 21, 0, 0), 100_020.0, quiet=True)
    assert log.add(stamp(d, 21, 5, 0), 100_021.5, quiet=True)
    # 第二天另起一个文件，按纽约日期分
    nxt = date(2024, 3, 6)
    assert log.add(stamp(nxt, 9, 30, 0), 100_050.0)
    assert log.days() == ["2024-03-05", "2024-03-06"]
    assert [v for _, v in log.read(1)] == [100_050.0]
    assert [v for _, v in log.read(5)] == [100_000.0, 100_020.0, 100_021.5, 100_050.0]
    # 文件里混进一行坏的不影响读
    with (tmp_path / "paper" / "intraday" / "2024-03-06.csv").open("a") as f:
        f.write("坏掉的一行\n")
    assert len(log.read(5)) == 4
    # 重新打开（服务重启）：接着记，不重复
    again = history.IntradayLog(tmp_path)
    assert again.add(stamp(nxt, 9, 31, 0), 100_060.0)
    assert len(again.read(1)) == 2


def test_live_nav_survives_a_restart(tmp_path):
    from quant.live import App, Book

    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    run_day(root, yahoo, DAYS[START + 30])
    state_before = (root / "paper" / "state.json").read_bytes()
    state = read_state(root)
    held = next(t for t, n in state["shares"].items() if n)
    d = DAYS[START + 31]

    book = Book()
    app = App(root, book, home=tmp_path)
    for i in range(0, 600, 5):  # 十分钟，5 秒一拍，价格慢慢涨
        now = stamp(d, 10, 0, 0) + i
        book.put(held, state["last_close"][held] * (1 + i / 60_000), now, "test")
        app.tick(now)
    in_memory = book.series("nav")
    assert len(in_memory) == 120
    on_disk = app.log.read(1)
    assert len(on_disk) == 10 and on_disk[-1][1] > on_disk[0][1]
    assert (root / "paper" / "state.json").read_bytes() == state_before  # 账户没动

    # 服务重启：新的内存，把落盘的点放回去
    book2 = Book()
    app2 = App(root, book2, home=tmp_path)
    assert app2.restore(now=stamp(d, 10, 30)) == 10
    assert [v for _, v in book2.series("nav")] == [v for _, v in on_disk]
    # 太久以前的不放回去
    book3 = Book()
    assert App(root, book3, home=tmp_path).restore(now=stamp(d, 10, 0) + 3 * 86400) == 0
    # 给页面的历史：抽样后头尾都在
    out = app2.nav_history(5)
    assert out["nav"][0] == on_disk[0] and out["nav"][-1] == on_disk[-1]
    assert app2.nav_history(10_000)["days"] == 400 and app2.nav_history(0)["days"] == 1


def test_daily_writes_the_journal_a_backup_and_a_page_that_shows_them(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())

    def go(d: date, hour: int = 18) -> dict:
        yahoo.through = d
        assert (
            run_daily(
                ny(d, hour), root, yahoo, lambda *_: ["test"], echo=lambda _: None
            )
            == 0
        )
        return health.read_runs(root)[-1]

    assert go(DAYS[START])["journal"] == [str(DAYS[START])]
    assert go(DAYS[START], hour=21)["journal"] == []  # 当天第二次跑，不重复记
    # 隔两天再跑，补上漏的
    row = go(DAYS[START + 3])
    assert row["journal"] == [str(d) for d in DAYS[START + 1 : START + 4]]
    assert [r["date"] for r in history.read_journal(root)] == [
        str(d) for d in DAYS[START : START + 4]
    ]
    assert (root / "paper" / "backups" / f"state-{DAYS[START + 3]}.json").exists()

    page = _page_data((root / "paper" / "dashboard.html").read_text(encoding="utf-8"))
    assert page["journal"]["days"] == 4 and page["journal"]["first"] == str(DAYS[START])
    assert [r["date"] for r in page["journal"]["rows"]] == [
        str(d) for d in DAYS[START : START + 4]
    ]
    assert "tickers" not in page["journal"]["rows"][-1]  # 每只标的的细节不进页面
    # 页面上的运行记录带着刚跑完的这一次
    assert len(page["runs"]) == 3 and page["runs"][-1]["time"] == row["time"]
    assert page["store"]["backups"] == 2 and page["store"]["journal_bytes"] > 0

    # 没跑成的那次：不记每日记录，不动账户
    yahoo.through = DAYS[START + 3]  # 数据没到齐
    before = (root / "paper" / history.JOURNAL).read_bytes()
    assert (
        run_daily(
            ny(DAYS[START + 4], 18), root, yahoo, lambda *_: [], echo=lambda _: None
        )
        == 1
    )
    assert (root / "paper" / history.JOURNAL).read_bytes() == before
    assert "journal" not in health.read_runs(root)[-1]


def test_history_endpoint_and_reload_after_a_run(tmp_path):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    from quant.live import App, Book, make_handler

    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    app = App(root, Book(), home=tmp_path)
    app.log.add(stamp(DAYS[START + 1], 10), 100_000.0)
    app.log.add(stamp(DAYS[START + 1], 10, 1), 100_003.0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{url}/api/history?days=5") as res:
            body = json.loads(res.read())
        assert [v for _, v in body["nav"]] == [100_000.0, 100_003.0]
        html = urllib.request.urlopen(url).read().decode("utf-8")
        assert 'id="v-log"' in html and '["log", "记录"]' in html
    finally:
        server.shutdown()
        server.server_close()

    # 又跑了一次 quant daily（哪怕账户没变），开着的页面要重新载入才看得到新的运行记录
    key = app.live()["state_key"]
    yahoo.through = DAYS[START]
    run_daily(ny(DAYS[START], 21), root, yahoo, lambda *_: [], echo=lambda _: None)
    assert app.live()["state_key"] != key
