import plistlib
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from test_paper import (
    DAYS,
    START,
    FakeYahoo,
    after_close,
    make_frames,
    make_root,
    read_state,
    run_day,
)

from quant import health, notify, schedule
from quant.daily import run_daily
from quant.sessions import NEW_YORK


def ny(d: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(d, time(hour, minute), tzinfo=NEW_YORK)


def levels(rows: list[dict]) -> dict[str, str]:
    return {r["key"]: r["level"] for r in rows}


def test_health_says_when_the_signal_should_have_run():
    monday, tuesday = date(2026, 11, 23), date(2026, 11, 24)
    state = {"asof": str(monday), "pending": {"AAA": 5, "BBB": 0}}

    # 周一收盘后跑过了，周二盘中：一切正常，清单上有单要看
    rows = health.checks(state, None, [], None, (), ny(tuesday, 11))
    assert levels(rows) == {
        "signal": "ok",
        "run": "idle",
        "recon": "idle",
        "orders": "todo",
        "schedule": "idle",
    }
    orders = next(r for r in rows if r["key"] == "orders")
    assert "买 AAA 5 份" in orders["detail"] and "11-24" in orders["detail"]
    assert "BBB" not in orders["detail"]

    # 周二收盘、数据到齐后一小会儿：该跑了，但还不算出问题；旧清单不再当成要做的事
    rows = health.checks(state, None, [], None, (), ny(tuesday, 18))
    assert levels(rows)["signal"] == "todo" and levels(rows)["orders"] == "idle"

    # 过了大半夜还没跑，或者落下不止一天：要留意
    rows = health.checks(state, None, [], None, (), ny(tuesday, 23, 30))
    assert levels(rows)["signal"] == "warn"
    rows = health.checks(state, None, [], None, (), ny(date(2026, 11, 27), 18))
    signal = next(r for r in rows if r["key"] == "signal")
    # 11-26 是感恩节，不算落下的交易日
    assert signal["level"] == "warn" and "落后 3 个交易日" in signal["title"]

    assert levels(health.checks(None, None, [], None, (), ny(tuesday, 11))) == {
        "signal": "fail"
    }


def test_health_reports_runs_reconciliation_and_schedule():
    day = date(2026, 11, 24)
    state = {"asof": str(day), "pending": {}}
    good = {"time": "2026-11-24T23:10:00+00:00", "ok": True, "asof": str(day)}
    bad = {"time": "2026-11-25T02:10:00+00:00", "ok": False, "error": "断网了"}
    recon = {"ok": True, "diff": 0.00001, "limit": 0.001}
    plan = {"times": ["04:10", "07:10"]}

    rows = health.checks(state, recon, [bad, good], plan, (), ny(day, 19))
    assert set(levels(rows).values()) == {"ok"}
    assert "04:10、07:10" in next(r for r in rows if r["key"] == "schedule")["detail"]

    rows = health.checks(state, recon, [good, bad], plan, (), ny(day, 19))
    run = next(r for r in rows if r["key"] == "run")
    assert run["level"] == "warn" and "断网了" in run["detail"]
    rows = health.checks(state, recon, [good, bad, bad], plan, (), ny(day, 19))
    run = next(r for r in rows if r["key"] == "run")
    assert run["level"] == "fail" and "连续 2 次" in run["title"]

    off = {"ok": False, "diff": -0.004, "limit": 0.001}
    rows = health.checks(state, off, [good], plan, (), ny(day, 19))
    assert levels(rows)["recon"] == "fail"


def test_daily_records_each_run_and_alerts_once_per_list(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    sent: list[tuple[str, str]] = []

    def send(title: str, body: str) -> list[str]:
        sent.append((title, body))
        return ["test"]

    def go(d: date, hour: int = 18) -> int:
        yahoo.through = d
        return run_daily(ny(d, hour), root, yahoo, send, echo=lambda _: None)

    # 一直跑到清单上有单的那天
    day = None
    for d in DAYS[START : START + 40]:
        assert go(d) == 0
        if any(read_state(root)["pending"].values()):
            day = d
            break
    assert day is not None
    state = read_state(root)
    runs = health.read_runs(root)
    assert runs[-1]["ok"] and runs[-1]["asof"] == str(day)
    assert runs[-1]["orders"] == sum(1 for q in state["pending"].values() if q)
    assert runs[-1]["alerts"] == ["orders"]
    title, body = sent[-1]
    assert "笔单" in title and "模拟，不下单" in body
    ticker, qty = next((t, q) for t, q in state["pending"].items() if q)
    assert f"{'买' if qty > 0 else '卖'} {ticker} {abs(qty)} 份" in body
    assert (root / "paper" / "dashboard.html").exists()

    # 同一天再跑一次（定时任务每天跑两次）：不重复成交，也不重复提醒
    count = len(sent)
    before = (root / "paper" / "state.json").read_bytes()
    assert go(day, hour=21) == 0
    assert len(sent) == count
    assert (root / "paper" / "state.json").read_bytes() == before
    assert health.read_runs(root)[-1]["alerts"] == []
    rows = health.for_root(root, state, None, (), ny(day, 21), home=tmp_path)
    assert levels(rows)["signal"] == "ok" and levels(rows)["run"] == "ok"


def test_daily_alerts_on_the_second_failure_and_leaves_the_account_alone(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    before = (root / "paper" / "state.json").read_bytes()
    sent: list[tuple[str, str]] = []

    def send(title: str, body: str) -> list[str]:
        sent.append((title, body))
        return []

    def offline(ticker: str, start: str):
        raise OSError("连不上")

    day = DAYS[START + 1]
    quiet = {"echo": lambda _: None}
    # 第一次没成：记下来，不出声
    assert run_daily(ny(day, 18), root, offline, send, **quiet) == 1
    assert sent == []
    # 同一个交易日第二次还没成：提醒，而且只提醒这一次
    assert run_daily(ny(day, 21), root, offline, send, **quiet) == 1
    assert len(sent) == 1 and "没跑成" in sent[0][0] and "连不上" in sent[0][1]
    assert run_daily(ny(day, 22), root, offline, send, **quiet) == 1
    assert len(sent) == 1
    assert (root / "paper" / "state.json").read_bytes() == before

    runs = health.read_runs(root)
    assert [r["ok"] for r in runs] == [False, False, False]
    assert [r["alerts"] for r in runs] == [[], ["fail"], []]
    rows = health.for_root(root, read_state(root), None, (), ny(day, 22), home=tmp_path)
    assert levels(rows)["run"] == "fail" and levels(rows)["signal"] == "todo"

    # 网好了再跑：补上，记录转成成功
    yahoo.through = day
    assert run_daily(after_close(day), root, yahoo, send, **quiet) == 0
    assert health.read_runs(root)[-1]["ok"]


def test_notify_passes_text_as_arguments_and_survives_a_dead_channel(tmp_path):
    calls: list[list[str]] = []
    posts: list[tuple[str, dict]] = []

    def run(command: list[str], **_: object) -> None:
        calls.append(command)

    def post(url: str, payload: dict) -> None:
        posts.append((url, payload))

    title, body = '清单 "两笔"', '买 AAA 5 份\'; do shell script "x"'
    both = notify.Channels(macos=True, ntfy="https://ntfy.example/my-topic")
    sent = notify.send(title, body, both, run, post, platform="darwin")
    assert sent == ["macos", "ntfy"]
    # 标题和正文是单独的参数，没有拼进脚本
    assert calls[0][0] == "osascript" and calls[0][-2:] == [title, body]
    assert not any(body in part for part in calls[0][:-2])
    assert posts == [
        (
            "https://ntfy.example/",
            {"topic": "my-topic", "title": title, "message": body},
        )
    ]

    def broken(*_: object, **__: object) -> None:
        raise OSError("发不出去")

    assert notify.send(title, body, both, broken, broken, platform="darwin") == []
    # 不是 macOS 就不调通知中心；地址不像样的 ntfy 不发
    odd = notify.Channels(macos=True, ntfy="ftp://nowhere")
    assert notify.send(title, body, odd, run, post, platform="linux") == []
    assert len(calls) == 1 and len(posts) == 1

    assert notify.load(tmp_path / "none.toml") == notify.Channels()
    (tmp_path / "notify.toml").write_text('macos = false\nntfy = "https://a/b"\n')
    assert notify.load(tmp_path / "notify.toml") == notify.Channels(
        False, "https://a/b"
    )


def test_schedule_writes_a_launchd_file_and_removes_it(tmp_path):
    # 纽约 18:10 和 21:10，换成比 UTC 快 5 小时的地方：冬令时是第二天 04:10、07:10，夏令时早一个小时
    east5 = ZoneInfo("Asia/Tashkent")
    assert schedule.local_times(ny(date(2026, 11, 24), 12), east5) == [(4, 10), (7, 10)]
    assert schedule.local_times(ny(date(2026, 7, 1), 12), east5) == [(3, 10), (6, 10)]

    root, home = tmp_path / "quant", tmp_path / "home"
    root.mkdir()
    commands: list[list[str]] = []

    def run(command: list[str], **_: object) -> SimpleNamespace:
        commands.append(command)
        return SimpleNamespace(returncode=0, stderr=b"")

    assert schedule.status(home) is None
    plan = schedule.install(root, home, run, uv="/opt/bin/uv", platform="darwin")
    raw = plistlib.loads(schedule.plist_path(home).read_bytes())
    assert raw["ProgramArguments"] == [
        "/opt/bin/uv",
        "run",
        "--project",
        str(root),
        "quant",
        "daily",
    ]
    assert len(raw["StartCalendarInterval"]) == 2
    assert raw["StandardOutPath"].endswith("paper/logs/daily.log")
    assert plan == schedule.status(home) and len(plan["times"]) == 2
    assert [c[1] for c in commands] == ["bootout", "bootstrap"]

    assert schedule.remove(home, run) is True
    assert schedule.status(home) is None
    assert schedule.remove(home, run) is False

    def refuse(command: list[str], **_: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=5, stderr=b"Bootstrap failed")

    try:
        schedule.install(root, home, refuse, uv="/opt/bin/uv", platform="darwin")
    except schedule.ScheduleError as e:
        assert "Bootstrap failed" in str(e)
    else:
        raise AssertionError("系统拒绝时应该报错")
    try:
        schedule.install(root, home, run, uv="/opt/bin/uv", platform="linux")
    except schedule.ScheduleError as e:
        assert "macOS" in str(e)
    else:
        raise AssertionError("不是 macOS 应该报错")


def test_health_is_in_the_page_and_in_the_live_feed(tmp_path):
    from test_paper import _page_data

    from quant import dashboard
    from quant.live import App, Book

    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    day = DAYS[START]
    run_day(root, yahoo, day)
    page = _page_data(dashboard.build(root).read_text(encoding="utf-8"))
    assert {r["key"] for r in page["health"]} >= {"signal", "run", "recon", "orders"}

    app = App(root, Book(), home=tmp_path)
    fresh = app.live(now=ny(day, 18).timestamp())["health"]
    assert levels(fresh)["signal"] == "ok" and levels(fresh)["schedule"] == "idle"
    # 页面开着不动，过了下一个交易日的收盘，状态自己变成“该跑了”
    nxt = DAYS[START + 1]
    later = app.live(now=(ny(nxt, 17) + timedelta(minutes=5)).timestamp())["health"]
    assert levels(later)["signal"] == "todo"
