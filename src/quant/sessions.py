"""纽交所交易日历，按规则算，不联网。

只管整天休市的固定假日。临时休市（比如国葬日）规则算不出来，
要在 config/paper.toml 的 closed_days 里手工加。提前收盘的日子照常算交易日。
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
# 16:00 收盘后留一个小时，等 Yahoo 的当日收盘价定下来
READY_TIME = time(17, 0)

MON, THU, SAT, SUN = 0, 3, 5, 6


def _easter(year: int) -> date:
    """公历复活节（Meeus/Jones/Butcher 算法）。"""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (a + 11 * h) // 319
    r = (2 * e + 2 * i - h + m - k + 32) % 7
    month = (h - m + r + 90) // 25
    day = (h - m + r + month + 19) % 32
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(d: date) -> date:
    """落在周六的假日提前到周五休，落在周日的顺延到周一休。"""
    if d.weekday() == SAT:
        return d - timedelta(days=1)
    if d.weekday() == SUN:
        return d + timedelta(days=1)
    return d


def holidays(year: int) -> set[date]:
    out = {
        _nth_weekday(year, 1, MON, 3),  # 马丁·路德·金日
        _nth_weekday(year, 2, MON, 3),  # 总统日
        _easter(year) - timedelta(days=2),  # 耶稣受难日
        _last_weekday(year, 5, MON),  # 阵亡将士纪念日
        _observed(date(year, 7, 4)),  # 独立日
        _nth_weekday(year, 9, MON, 1),  # 劳动节
        _nth_weekday(year, 11, THU, 4),  # 感恩节
        _observed(date(year, 12, 25)),  # 圣诞节
    }
    # 元旦落在周六时纽交所不补休（不会让上一年 12 月 31 日休市）
    new_year = date(year, 1, 1)
    if new_year.weekday() != SAT:
        out.add(_observed(new_year))
    if year >= 2022:
        out.add(_observed(date(year, 6, 19)))  # 六月节，2022 年起休市
    return out


def is_session(d: date, closed: Collection[date] = ()) -> bool:
    return d.weekday() < SAT and d not in holidays(d.year) and d not in closed


def prev_session(d: date, closed: Collection[date] = ()) -> date:
    d -= timedelta(days=1)
    while not is_session(d, closed):
        d -= timedelta(days=1)
    return d


def next_session(d: date, closed: Collection[date] = ()) -> date:
    d += timedelta(days=1)
    while not is_session(d, closed):
        d += timedelta(days=1)
    return d


def sessions_between(
    start: date, end: date, closed: Collection[date] = ()
) -> list[date]:
    """start 到 end（两头都含）之间的交易日。"""
    out = []
    d = start
    while d <= end:
        if is_session(d, closed):
            out.append(d)
        d += timedelta(days=1)
    return out


def last_finished_session(
    now: datetime | None = None, closed: Collection[date] = ()
) -> date:
    """现在这个时刻，最近一个已经收盘、数据应该到齐的交易日。"""
    now = now or datetime.now(NEW_YORK)
    if now.tzinfo is None:
        raise ValueError("now 必须带时区")
    local = now.astimezone(NEW_YORK)
    d = local.date()
    if is_session(d, closed) and local.time() >= READY_TIME:
        return d
    return prev_session(d, closed)
