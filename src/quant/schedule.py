"""定时任务：让 macOS 每天美股收盘后自己运行 quant daily。

用的是系统自带的 launchd：在 ~/Library/LaunchAgents/ 下放一个文件。电脑当时在睡，醒来会补跑一次；
关机错过的不补，但 quant daily 下次运行时会把落下的交易日补算上。
每天跑两次：第一次没成（比如断网）第二次再试；同一天重复跑不会重复成交。
"""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, time, tzinfo
from pathlib import Path

from quant import sessions

LABEL = "local.quant.daily"
# 纽约时间什么时候跑。收盘是 16:00，数据 17:00 前后定下来
RUN_AT = (time(18, 10), time(21, 10))


class ScheduleError(RuntimeError):
    pass


def plist_path(home: Path | None = None) -> Path:
    return (home or Path.home()) / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def local_times(
    now: datetime | None = None, local: tzinfo | None = None
) -> list[tuple[int, int]]:
    """把纽约的运行时刻换成本机时间。

    launchd 只认本机时间。纽约换夏令时后会差一个小时，但两种情况下都还在收盘之后。
    """
    now = now or datetime.now(sessions.NEW_YORK)
    out = []
    for at in RUN_AT:
        moment = datetime.combine(
            now.astimezone(sessions.NEW_YORK).date(), at, tzinfo=sessions.NEW_YORK
        )
        there = moment.astimezone(local)
        out.append((there.hour, there.minute))
    return out


def build_plist(root: Path, uv: str, times: list[tuple[int, int]]) -> bytes:
    log = str(root / "paper" / "logs" / "daily.log")
    return plistlib.dumps(
        {
            "Label": LABEL,
            "ProgramArguments": [uv, "run", "--project", str(root), "quant", "daily"],
            "WorkingDirectory": str(root),
            "StartCalendarInterval": [{"Hour": h, "Minute": m} for h, m in times],
            "StandardOutPath": log,
            "StandardErrorPath": log,
            "EnvironmentVariables": {
                "PATH": f"{Path(uv).parent}:/usr/local/bin:/usr/bin:/bin"
            },
        }
    )


def status(home: Path | None = None) -> dict | None:
    """装了就返回每天几点跑（本机时间），没装返回 None。只看文件，不问系统。"""
    path = plist_path(home)
    if not path.exists():
        return None
    try:
        raw = plistlib.loads(path.read_bytes())
    except ValueError, plistlib.InvalidFileException:
        return None
    return {
        "path": str(path),
        "times": [
            f"{t['Hour']:02d}:{t['Minute']:02d}"
            for t in raw.get("StartCalendarInterval", [])
        ],
    }


def _domain() -> str:
    return f"gui/{os.getuid()}"


def loaded(run: Callable[..., object] = subprocess.run) -> bool:
    """系统现在有没有在管这个任务。"""
    result = run(
        ["launchctl", "print", f"{_domain()}/{LABEL}"],
        capture_output=True,
        check=False,
    )
    return getattr(result, "returncode", 1) == 0


def install(
    root: Path,
    home: Path | None = None,
    run: Callable[..., object] = subprocess.run,
    uv: str | None = None,
    platform: str = sys.platform,
) -> dict:
    if platform != "darwin":
        raise ScheduleError(
            "自动装定时任务只支持 macOS。别的系统请自己用 cron 运行 quant daily。"
        )
    uv = uv or shutil.which("uv")
    if not uv:
        raise ScheduleError("找不到 uv 这个命令。")
    path = plist_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    (root / "paper" / "logs").mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_plist(root, uv, local_times()))
    # 先卸掉旧的（没有就会报错，不用管），再装新的
    run(
        ["launchctl", "bootout", f"{_domain()}/{LABEL}"],
        capture_output=True,
        check=False,
    )
    result = run(
        ["launchctl", "bootstrap", _domain(), str(path)],
        capture_output=True,
        check=False,
    )
    if getattr(result, "returncode", 1) != 0:
        detail = getattr(result, "stderr", b"") or b""
        raise ScheduleError(
            f"系统没接受这个定时任务：{detail.decode('utf-8', 'replace').strip()}"
        )
    return status(home) or {}


def remove(
    home: Path | None = None, run: Callable[..., object] = subprocess.run
) -> bool:
    """卸掉定时任务。本来就没装返回 False。"""
    path = plist_path(home)
    if not path.exists():
        return False
    run(
        ["launchctl", "bootout", f"{_domain()}/{LABEL}"],
        capture_output=True,
        check=False,
    )
    path.unlink()
    return True
