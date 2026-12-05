"""每天收盘后跑一次的整套动作：出信号、写看板、体检、该提醒的提醒、记一行运行记录。

quant daily 手动跑和定时任务跑是同一个东西。它只动模拟账户，不接券商，不下单。

什么时候提醒（少而响，平时不出声）：
- 清单上有单：发一条，写明买卖什么、哪天收盘成交。同一天的清单只发一次。
- 对账没过：发一条。
- 风险过线（预期波动、回撤、用到保证金）：过线那天发一条，一直在线外不重复发；回到线内之后再过线会再发。
- 数据有问题（日线缺天、尖峰没有第二来源印证、两个来源对不上、和当时记的不一样）：规则同上。
  只提醒不拦，当天的信号照出。
- 运行没成：第一次不发（多半是断网，后面还会再跑一次），同一个交易日第二次还没成才发。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from quant import dashboard, data, health, history, notify, quality, sessions
from quant.data import ROOT
from quant.paper import SignalError, load_settings, run_signal

ALERTS = health.ALERTS
KEEP_ALERTS = 60
_sent = health.read_alerts


def alert(
    root: Path,
    key: str,
    title: str,
    body: str,
    send: Callable[[str, str], list[str]],
    now: datetime,
) -> list[str] | None:
    """同一个 key 只发一次。发过了返回 None；这次发了，返回发成功的通道。"""
    sent = _sent(root)
    if key in sent:
        return None
    channels = send(title, body)
    sent[key] = now.astimezone(UTC).isoformat(timespec="seconds")
    recent = dict(list(sent.items())[-KEEP_ALERTS:])
    path = root / "paper" / ALERTS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recent, ensure_ascii=False, indent=1), encoding="utf-8")
    return channels


def clear(root: Path, key: str) -> None:
    """把一条提醒的“发过了”记号去掉，下次再出现时会重新发。"""
    sent = _sent(root)
    if key in sent:
        del sent[key]
        (root / "paper" / ALERTS).write_text(
            json.dumps(sent, ensure_ascii=False, indent=1), encoding="utf-8"
        )


def _record(root: Path, row: dict) -> None:
    path = root / "paper" / health.RUNS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_daily(
    now: datetime | None = None,
    root: Path = ROOT,
    fetcher: Callable = data.fetch,
    send: Callable[[str, str], list[str]] | None = None,
    echo: Callable[[str], None] = print,
    second: Callable | bool = True,
) -> int:
    """跑成了返回 0，没成返回 1。不管成没成都记一行运行记录。

    second 是拿第二来源收盘价的函数；True 用 quality.fetch_second，False 不联网核对。
    """
    if second is True:
        second = quality.fetch_second
    now = now or datetime.now(sessions.NEW_YORK)
    if send is None:
        channels = notify.load(root / "config" / "notify.toml")

        def send(title: str, body: str) -> list[str]:
            return notify.send(title, body, channels)

    closed = load_settings(root / "config" / "paper.toml").closed_days
    target = sessions.last_finished_session(now, closed)
    row: dict = {
        "time": now.astimezone(UTC).isoformat(timespec="seconds"),
        "target": str(target),
        "ok": False,
        "alerts": [],
    }
    error = ""
    try:
        outcome = run_signal(now, root, fetcher)
        # 数据质量：联网和第二来源对一遍收盘价，结果存盘，下面生成页面时读它
        checked = quality.for_root(root, second or None, now)
        page = dashboard.page_data(root)
        dashboard.build(root, page)
        # 落盘：每日记录补到今天，账户文件留一份备份
        row["journal"] = history.after_run(
            root,
            page["risk"]["drawdown"]["backtest_worst"],
            now,
            {c["key"]: c["level"] for c in checked["checks"]},
        )
    except SignalError as e:
        error = str(e)
    except Exception as e:  # noqa: BLE001 定时任务里出什么错都要记下来、该提醒就提醒，不能悄悄死掉
        error = f"{type(e).__name__}: {e}"

    if error:
        row["error"] = error[:500]
        earlier = [r for r in health.read_runs(root) if r.get("target") == str(target)]
        if earlier and not any(r.get("ok") for r in earlier):
            done = alert(
                root,
                f"fail:{target}",
                "量化：每日信号没跑成",
                f"{health.label(target)}的信号试了 {len(earlier) + 1} 次都没成。"
                f"模拟账户没动。原因：{error[:200]}",
                send,
                now,
            )
            if done is not None:
                row["alerts"].append("fail")
        _record(root, row)
        echo(f"没跑成，模拟账户没动。{error}")
        return 1

    state = json.loads((root / "paper" / "state.json").read_text(encoding="utf-8"))
    asof = date.fromisoformat(state["asof"])
    pending = {t: q for t, q in state["pending"].items() if q}
    recon = page["recon"]
    row.update(
        ok=True,
        asof=state["asof"],
        nav=round(state["nav"], 2),
        orders=len(pending),
        recon_ok=None if recon is None else recon["ok"],
        risk_ok=all(f["level"] == "ok" for f in page["risk"]["flags"]),
        data_ok=checked["ok"],
    )
    for line in outcome.summary:
        echo(line)
    if recon is not None and not recon["ok"]:
        done = alert(
            root,
            f"recon:{asof}",
            "量化：对账没过",
            f"{recon['note']}。先查原因，再看清单。",
            send,
            now,
        )
        if done is not None:
            row["alerts"].append("recon")
    for flag in page["risk"]["flags"]:
        if flag["level"] == "ok":
            clear(root, f"risk:{flag['key']}")
            continue
        done = alert(
            root,
            f"risk:{flag['key']}",
            f"量化：{flag['title']}",
            f"{flag['detail']}。细节在看板的“风险与归因”那一页。",
            send,
            now,
        )
        if done is not None:
            row["alerts"].append(f"risk:{flag['key']}")
    for check in checked["checks"]:
        if check["level"] != "warn":
            clear(root, f"data:{check['key']}")
            continue
        done = alert(
            root,
            f"data:{check['key']}",
            f"量化数据：{check['title']}",
            f"{check['detail']}。细节在看板“记录”那一页的数据质量。",
            send,
            now,
        )
        if done is not None:
            row["alerts"].append(f"data:{check['key']}")
    if pending:
        fill = sessions.next_session(asof, closed)
        done = alert(
            root,
            f"orders:{asof}",
            f"量化模拟账户：{len(pending)} 笔单",
            f"{health.orders_text(pending)}。{health.label(fill)}收盘成交。这是模拟，不下单。",
            send,
            now,
        )
        if done is not None:
            row["alerts"].append("orders")
            echo(f"发了提醒：{'、'.join(done) if done else '没有通道发成功'}")
    _record(root, row)
    # 页面上“记录”那一页要带上这一次的运行和刚补的每日记录，所以最后再写一遍
    dashboard.build(root, dashboard.attach_records(root, page))
    if row["journal"]:
        echo(f"每日记录补了 {len(row['journal'])} 天：{'、'.join(row['journal'])}")
    echo(f"清单在 {outcome.path}")
    return 0
