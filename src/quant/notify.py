"""提醒：出了要人看的事才发，平时不出声。

两个通道：
- 这台 Mac 的通知中心（默认开）。
- ntfy 的推送（默认关）：在 config/notify.toml 里填一个主题地址，手机上装 ntfy 订阅同一个主题。
  主题地址谁知道谁就能看到提醒，所以要起一个别人猜不到的名字。提醒里只有模拟账户的清单和出错信息。
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# 标题和正文当参数传给脚本，不拼进脚本里，里面有引号也不会出事
APPLESCRIPT = (
    "on run argv",
    "display notification (item 2 of argv) with title (item 1 of argv)",
    "end run",
)
SEND_ERRORS = (OSError, ValueError, subprocess.SubprocessError)


@dataclass(frozen=True)
class Channels:
    macos: bool = True
    ntfy: str = ""


def load(path: Path) -> Channels:
    if not path.exists():
        return Channels()
    with path.open("rb") as f:
        raw = tomllib.load(f)
    return Channels(macos=bool(raw.get("macos", True)), ntfy=str(raw.get("ntfy", "")))


def ntfy_request(address: str, title: str, body: str) -> tuple[str, dict]:
    """ntfy 的 JSON 发法：发到服务器根地址，主题写在内容里。"""
    url = urllib.parse.urlsplit(address)
    topic = url.path.strip("/")
    if url.scheme not in ("https", "http") or not url.netloc or not topic:
        raise ValueError(f"ntfy 地址不对：{address}")
    return (
        f"{url.scheme}://{url.netloc}/",
        {"topic": topic, "title": title, "message": body},
    )


def _post(url: str, payload: dict) -> object:
    from quant.sources import Http

    return Http().post(url, payload)


def send(
    title: str,
    body: str,
    channels: Channels,
    run: Callable[..., object] = subprocess.run,
    post: Callable[[str, dict], object] = _post,
    platform: str = sys.platform,
) -> list[str]:
    """发一条提醒。返回发成功的通道；某个通道失败不影响别的，也不抛错。"""
    sent = []
    if channels.macos and platform == "darwin":
        command = ["osascript"]
        for line in APPLESCRIPT:
            command += ["-e", line]
        try:
            run([*command, title, body], check=True, timeout=10, capture_output=True)
            sent.append("macos")
        except SEND_ERRORS:
            pass
    if channels.ntfy:
        try:
            post(*ntfy_request(channels.ntfy, title, body))
            sent.append("ntfy")
        except SEND_ERRORS:
            pass
    return sent
