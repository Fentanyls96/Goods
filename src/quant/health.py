"""每日体检：信号跑没跑、上次运行成没成、对账过没过、风险过没过线、数据对不对、清单上有没有单、定时任务装没装。

只读：读模拟账户、运行记录和定时任务的文件，不改任何东西。
做法学 Rob Carver 的对账报告：每项检查通过了都明着写出来，哪一项不对一眼能看到。

每项的 level：ok 正常，todo 有事要做，warn 要留意，fail 出问题了，idle 还没有或者不适用。
"""

from __future__ import annotations

import json
from collections.abc import Collection
from datetime import date, datetime, timedelta
from pathlib import Path

from quant import schedule, sessions
from quant.quality import headline

RUNS = "runs.jsonl"  # paper/ 下面，quant daily 每跑一次记一行
ALERTS = "alerts.json"  # paper/ 下面，记发过哪些提醒
LATE_HOURS = 6.0  # 收盘数据到齐后这么久还没跑，就从“该跑了”变成“落后了”
WEEKDAYS = "一二三四五六日"


def label(d: date) -> str:
    return f"{d:%m-%d}（周{WEEKDAYS[d.weekday()]}）"


def read_runs(root: Path, limit: int = 60) -> list[dict]:
    """最近几次 quant daily 的记录，旧的在前。文件不在、某一行坏了都不算错。"""
    path = root / "paper" / RUNS
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def read_alerts(root: Path) -> dict[str, str]:
    """发过哪些提醒：名字 -> 什么时候发的。quant daily 用它避免重复发。"""
    path = root / "paper" / ALERTS
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}


def item(key: str, level: str, title: str, detail: str = "") -> dict:
    return {"key": key, "level": level, "title": title, "detail": detail}


def orders_text(pending: dict[str, int]) -> str:
    return "，".join(
        f"{'买' if qty > 0 else '卖'} {ticker} {abs(qty)} 份"
        for ticker, qty in pending.items()
    )


def checks(
    state: dict | None,
    recon: dict | None,
    runs: list[dict],
    plan: dict | None,
    closed: Collection[date],
    now: datetime,
    risk: dict | None = None,
    quality: dict | None = None,
    quote_notes: Collection[str] = (),
) -> list[dict]:
    """state 是模拟账户，recon 是看板算好的对账结果，runs 是运行记录，plan 是定时任务，
    risk 是看板算好的风险报告（quant.risk.risk_report），quality 是数据质量报告
    （quant.quality.report），没有就不出那一项。quote_notes 是实时页上现价可疑的那几句。"""
    if state is None:
        return [item("signal", "fail", "还没有模拟账户", "先运行 uv run quant daily")]
    out = []
    expected = sessions.last_finished_session(now, closed)
    asof = date.fromisoformat(state["asof"])
    behind = len(sessions.sessions_between(asof + timedelta(days=1), expected, closed))
    ready = datetime.combine(expected, sessions.READY_TIME, tzinfo=sessions.NEW_YORK)
    hours = (now - ready).total_seconds() / 3600

    if behind == 0:
        nxt = sessions.next_session(asof, closed)
        out.append(
            item(
                "signal",
                "ok",
                f"信号已跑到 {label(asof)}",
                f"下一次在 {label(nxt)}收盘后",
            )
        )
    elif behind == 1 and hours < LATE_HOURS:
        out.append(
            item(
                "signal",
                "todo",
                f"{label(expected)}的信号该跑了",
                "收盘数据已经到齐。运行 uv run quant daily",
            )
        )
    else:
        out.append(
            item(
                "signal",
                "warn",
                f"信号落后 {behind} 个交易日",
                f"账户记到 {label(asof)}，应该到 {label(expected)}。"
                "运行 uv run quant daily，会按每天都跑过补算",
            )
        )

    if not runs:
        out.append(item("run", "idle", "还没有运行记录", "quant daily 跑过一次就有了"))
    else:
        last = runs[-1]
        when = datetime.fromisoformat(last["time"]).astimezone()
        if last.get("ok"):
            out.append(
                item(
                    "run",
                    "ok",
                    "上次运行成功",
                    f"{when:%m-%d %H:%M}，数据到 {last.get('asof', '')}",
                )
            )
        else:
            failed = 0
            for r in reversed(runs):
                if r.get("ok"):
                    break
                failed += 1
            out.append(
                item(
                    "run",
                    "fail" if failed > 1 else "warn",
                    "上次运行没成" if failed == 1 else f"连续 {failed} 次运行没成",
                    f"{when:%m-%d %H:%M}，{last.get('error', '')}"[:240],
                )
            )

    if recon is None:
        out.append(item("recon", "idle", "对账还没开始", "过了第一个成交日才有可比的"))
    elif recon["ok"]:
        out.append(
            item(
                "recon",
                "ok",
                "对账通过",
                recon.get("note") or f"和回测差 {recon['diff'] * 100:+.4f}%",
            )
        )
    else:
        out.append(
            item(
                "recon",
                "fail",
                "对账没过",
                (
                    recon.get("note")
                    or f"和回测差 {recon['diff'] * 100:+.3f}%，超过 {recon['limit'] * 100:.1f}%"
                )
                + "。先查原因，再看清单",
            )
        )

    if risk is not None:
        over = [f for f in risk["flags"] if f["level"] != "ok"]
        if over:
            out.append(
                item(
                    "risk",
                    "warn",
                    "、".join(f["title"] for f in over),
                    "；".join(f["detail"] for f in over),
                )
            )
        else:
            out.append(item("risk", "ok", "风险在线内", risk["summary"]))

    if quality is not None:
        out.append(headline(quality["checks"], list(quote_notes)))

    pending = {t: q for t, q in state["pending"].items() if q}
    if behind:
        out.append(
            item("orders", "idle", f"清单还是 {label(asof)}的", "跑完信号之后再看")
        )
    elif pending:
        fill = sessions.next_session(asof, closed)
        out.append(
            item(
                "orders",
                "todo",
                f"清单上 {len(pending)} 笔单（模拟）",
                f"{orders_text(pending)}；{label(fill)}收盘成交",
            )
        )
    else:
        floor = state.get("min_trade", 0.0)
        out.append(
            item(
                "orders",
                "ok",
                "清单上没有单",
                "所有标的都在不动区间里"
                + (f"，或者要调的不到 {floor:,.0f} 美元" if floor else ""),
            )
        )

    if plan is None:
        out.append(
            item(
                "schedule",
                "idle",
                "没装定时任务",
                "现在要自己每天运行。装：uv run quant schedule install",
            )
        )
    else:
        out.append(
            item(
                "schedule",
                "ok",
                "定时任务已装",
                f"每天 {'、'.join(plan['times'])}（本机时间）自动运行",
            )
        )
    return out


def for_root(
    root: Path,
    state: dict | None,
    recon: dict | None,
    closed: Collection[date],
    now: datetime | None = None,
    home: Path | None = None,
    risk: dict | None = None,
    quality: dict | None = None,
    quote_notes: Collection[str] = (),
) -> list[dict]:
    now = now or datetime.now(sessions.NEW_YORK)
    return checks(
        state,
        recon,
        read_runs(root),
        schedule.status(home),
        closed,
        now,
        risk,
        quality,
        quote_notes,
    )
