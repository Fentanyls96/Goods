"""历史落盘：把每天知道什么、决定了什么记下来，过后查得到。

三样东西，都在 paper/ 下面，都只往后加：

- journal.jsonl：每个交易日一行。那天收盘后的净值、现金、每只标的的收盘价、份数、信号、波动率、
  目标仓位、清单上的单，加上预期波动、回撤、对账、当天盈亏的拆分。
  为什么要记：信号和仓位过后都能用数据重算，但数据源会改历史（复权价每次分红都会整体变），
  重算出来的不一定是当时看到的。这一行是当时的原话。漏跑的日子过后补记，标 late。
- intraday/<纽约日期>.csv：实时看板按现价估的净值，一分钟一个点。服务重启后曲线还在。
- backups/state-<日期>.json：模拟账户文件每天留一份，留最近 KEEP_BACKUPS 份。
  state.json 是唯一的账本，写坏了或者误删了能从这里找回来。

做法参考的是 Rob Carver 的 pysystemtrade：仓位、资金、每天的报告都落库，另有每天的备份。
我们的量小，用文本文件就够了，不用数据库。

没有记的：行情、链上、新闻这些看板上的东西。它们不进任何决定，过后也能从源头再拿。
"""

from __future__ import annotations

import json
import math
import shutil
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from quant import data, risk, sessions
from quant.paper import Market, load_market, reconcile

JOURNAL = "journal.jsonl"
INTRADAY = "intraday"
BACKUPS = "backups"
KEEP_BACKUPS = 60
INTRADAY_EVERY = 60.0  # 实时净值多久落一个点（秒）
NAV_EPS = 0.005  # 休市时净值变了这么多美元才落点


def _round(x: float | None, digits: int = 6) -> float | None:
    if x is None or math.isnan(x):
        return None
    return round(float(x), digits)


# ---------- 每日记录 ----------


def past_states(state: dict) -> Iterator[dict]:
    """从成交记录重放出每个交易日收盘后的账户，旧的在前，最后一个就是现在的账户。

    某天清单上的单，就是下一个交易日成交的那些（清单上的单第二天全部成交）。
    """
    hist = state["history"]
    shares = dict.fromkeys(state["shares"], 0)
    for i, h in enumerate(hist):
        for f in h["fills"]:
            shares[f["ticker"]] += f["shares"]
        if i + 1 < len(hist):
            pending = {f["ticker"]: f["shares"] for f in hist[i + 1]["fills"]}
        else:
            pending = dict(state["pending"])
        yield {
            **state,
            "asof": h["date"],
            "cash": h["cash"],
            "nav": h["nav"],
            "shares": dict(shares),
            "pending": pending,
            "history": hist[: i + 1],
        }


def snapshot(state: dict, market: Market, backtest_worst: float | None = None) -> dict:
    """账户记到的那天收盘后的一行记录。只用那天及之前的数据。"""
    day = pd.Timestamp(state["asof"])
    market = market.until(day)
    report = risk.risk_report(state, market, backtest_worst)
    today_pnl = risk.attribution(state, market)["windows"][0]
    recon = reconcile(state, market)
    hist = state["history"]
    today = hist[-1]
    tickers = {}
    for row in report["rows"]:
        t = row["ticker"]
        tickers[t] = {
            "close": _round(market.close.loc[day, t], 4),
            "shares": row["shares"],
            "w": row["w"],
            "forecast": _round(market.targets.forecast.loc[day, t], 2),
            "vol": row["vol"],
            "target": row["w_target"],
            "band": _round(market.targets.band.loc[day, t]),
        }
    return {
        "date": state["asof"],
        "late": bool(today["late"]),
        "nav": _round(state["nav"], 2),
        "cash": _round(state["cash"], 2),
        "change": today_pnl["change"] if len(hist) > 1 else 0.0,
        "pnl": {k: today_pnl[k] for k in risk.PARTS} if len(hist) > 1 else None,
        "gross": report["now"]["gross"],
        "target_gross": report["target"]["gross"],
        "vol": report["now"]["vol"],
        "drawdown": report["drawdown"]["now"],
        "flags": {f["key"]: f["level"] for f in report["flags"]},
        "recon": None if recon is None else _round(recon.diff, 8),
        "orders": {t: q for t, q in state["pending"].items() if q},
        "fills": len(today["fills"]),
        "cost": _round(today["cost"], 4),
        "dividends": _round(sum(today["dividends"].values()), 4),
        "tickers": tickers,
    }


def read_journal(root: Path) -> list[dict]:
    """每日记录，旧的在前。文件不在、某一行坏了都不算错；同一天有多行时用最后一行。"""
    path = root / "paper" / JOURNAL
    if not path.exists():
        return []
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            rows[row["date"]] = row
        except ValueError, KeyError, TypeError:
            continue
    return [rows[d] for d in sorted(rows)]


def record_days(
    root: Path,
    state: dict,
    market: Market,
    backtest_worst: float | None = None,
    now: datetime | None = None,
    data_checks: dict[str, str] | None = None,
) -> list[str]:
    """把账户里有、记录里还没有的交易日补上。返回这次记了哪几天。已经记过的不改。

    data_checks 是这次运行的数据质量结论（哪一项什么级别），只记在最新那一天上：
    补记的日子当时没查过。
    """
    have = {row["date"] for row in read_journal(root)}
    stamp = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")
    added = []
    lines = []
    last = state["asof"]
    for past in past_states(state):
        if past["asof"] in have:
            continue
        row = snapshot(past, market, backtest_worst)
        row["recorded"] = stamp
        # 不是当天收盘后记的：信号和波动率是补记时用现有数据算的，不一定是当时看到的
        row["late"] = bool(row["late"] or past["asof"] != last)
        row["data"] = data_checks if past["asof"] == last else None
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        added.append(past["asof"])
    if lines:
        path = root / "paper" / JOURNAL
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return added


# ---------- 账户文件的备份 ----------


def backup_state(root: Path, keep: int = KEEP_BACKUPS) -> Path | None:
    """把 state.json 按账户日期留一份。同一天重复跑会覆盖那一份。只留最近 keep 份。"""
    source = root / "paper" / "state.json"
    if not source.exists():
        return None
    asof = json.loads(source.read_text(encoding="utf-8"))["asof"]
    folder = root / "paper" / BACKUPS
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"state-{asof}.json"
    tmp = target.with_name(target.name + ".tmp")
    shutil.copyfile(source, tmp)
    tmp.replace(target)
    for old in sorted(folder.glob("state-*.json"))[:-keep]:
        old.unlink()
    return target


# ---------- 实时净值 ----------


class IntradayLog:
    """按现价估的净值，一分钟一个点，按纽约日期分文件。几个线程会同时用，过一把锁。"""

    def __init__(self, root: Path, every: float = INTRADAY_EVERY) -> None:
        self.folder = root / "paper" / INTRADAY
        self.every = every
        self._lock = threading.Lock()
        # 接着上次落盘的最后一个点往下记，重启时不会多记一个
        points = self.read(1)
        self._last: tuple[float, float] | None = (
            (points[-1][0], points[-1][1]) if points else None
        )

    def add(self, when: float, nav: float, quiet: bool = False) -> bool:
        """记一个点。离上一个点不到 every 秒的不记；quiet（休市）时净值没变的也不记。"""
        with self._lock:
            if self._last is not None:
                if when - self._last[0] < self.every - 0.5:
                    return False
                if quiet and abs(nav - self._last[1]) < NAV_EPS:
                    return False
            day = datetime.fromtimestamp(when, sessions.NEW_YORK).date()
            self.folder.mkdir(parents=True, exist_ok=True)
            with (self.folder / f"{day}.csv").open("a", encoding="utf-8") as f:
                f.write(f"{when:.0f},{nav:.2f}\n")
            self._last = (when, nav)
            return True

    def days(self) -> list[str]:
        if not self.folder.exists():
            return []
        return sorted(p.stem for p in self.folder.glob("????-??-??.csv"))

    def read(self, days: int = 1) -> list[list[float]]:
        """最近 days 个有记录的日子里的点，旧的在前。坏掉的行跳过。"""
        out: list[list[float]] = []
        for day in self.days()[-days:] if days > 0 else []:
            for line in (self.folder / f"{day}.csv").read_text("utf-8").splitlines():
                try:
                    when, nav = line.split(",")
                    out.append([float(when), float(nav)])
                except ValueError:
                    continue
        out.sort(key=lambda p: p[0])
        return out


# ---------- 汇总 ----------


def after_run(
    root: Path,
    backtest_worst: float | None = None,
    now: datetime | None = None,
    data_checks: dict[str, str] | None = None,
) -> list[str]:
    """每次出完信号之后做的两件事：补每日记录、备份账户文件。返回这次记了哪几天。"""
    state = json.loads((root / "paper" / "state.json").read_text(encoding="utf-8"))
    universe = data.load_universe(state["universe"], root / "config" / "universe.toml")
    market = load_market(universe, root / "data" / "daily")
    added = record_days(root, state, market, backtest_worst, now, data_checks)
    backup_state(root)
    return added


def summary(root: Path) -> dict:
    """落盘的东西有多少，给看板上“记录”那一页用。"""
    paper = root / "paper"

    def size(paths: list[Path]) -> int:
        return sum(p.stat().st_size for p in paths if p.exists())

    intraday = sorted((paper / INTRADAY).glob("????-??-??.csv"))
    backups = sorted((paper / BACKUPS).glob("state-*.json"))
    return {
        "journal_bytes": size([paper / JOURNAL]),
        "intraday_days": len(intraday),
        "intraday_first": intraday[0].stem if intraday else None,
        "intraday_bytes": size(intraday),
        "backups": len(backups),
        "backups_first": backups[0].stem.removeprefix("state-") if backups else None,
        "backups_bytes": size(backups),
        "keep_backups": KEEP_BACKUPS,
    }
