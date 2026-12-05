"""个人量化交易系统：取数、信号、回测。"""

from __future__ import annotations

import argparse
import sys

MARKS = {"ok": "✓", "todo": "→", "warn": "!", "fail": "✗", "idle": "–"}


def _check() -> int:
    """打印体检结果。有要留意或出问题的项返回 1。"""
    import json

    from quant import dashboard, health
    from quant.data import ROOT
    from quant.paper import SignalError, load_settings

    closed = load_settings(ROOT / "config" / "paper.toml").closed_days
    path = ROOT / "paper" / "state.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    recon = risk = checked = None
    if state is not None:
        try:
            page = dashboard.page_data(ROOT)
            recon, risk, checked = page["recon"], page["risk"], page["quality"]
        except SignalError as e:
            print(f"! 对账、风险和数据算不出来：{e}")
    rows = health.for_root(ROOT, state, recon, closed, risk=risk, quality=checked)
    for row in rows:
        print(
            f"{MARKS[row['level']]} {row['title']}"
            + (f"：{row['detail']}" if row["detail"] else "")
        )
    return 1 if any(row["level"] in ("warn", "fail") for row in rows) else 0


def _data(accept: bool) -> int:
    """数据质量：联网和第二来源对一遍，逐项打印。--accept 把报出来的问题记成看过了。"""
    import json

    from quant import dashboard, data, quality
    from quant.data import ROOT
    from quant.paper import load_market

    path = ROOT / "paper" / "state.json"
    if not path.exists():
        print("还没有模拟账户。先运行 uv run quant daily", file=sys.stderr)
        return 1
    if accept:
        state = json.loads(path.read_text(encoding="utf-8"))
        universe = data.load_universe(state["universe"])
        market = load_market(universe, ROOT / "data" / "daily")
        added = quality.accept(ROOT, state, market)
        if not added:
            print("现在没有等着确认的问题。")
            return 0
        print(f"记下了，这 {len(added)} 处以后不再报：")
        for name in added[:20]:
            print(f"  {name}")
        dashboard.build(ROOT)
        return 0
    result = quality.for_root(ROOT, quality.fetch_second)
    for row in result["checks"]:
        print(
            f"{MARKS[row['level']]} {row['title']}"
            + (f"：{row['detail']}" if row["detail"] else "")
        )
    for p in result["problems"]:
        print(f"    {p['ticker']} {p['date'] or ''} {p['text']}")
    for c in result["revisions"]["changes"]:
        if not c["seen"]:
            print(
                f"    {c['date']} {c['ticker']} {quality.FIELD_NAMES[c['field']]}"
                f"：当时记的 {c['was']}，现在算出来 {c['now']}"
            )
    for o in result["revisions"]["orders"]:
        if not o["seen"]:
            print(
                f"    {o['date']} 清单：当时 {o['was'] or '没有单'}，现在算出来 {o['now'] or '没有单'}"
            )
    dashboard.build(ROOT)
    return 0 if result["ok"] else 1


def _costs(sample: bool) -> int:
    """成交成本：假设的和按公开费率、采到的价差算出来的。--sample 现在采一次买卖价差。"""
    import json
    from datetime import datetime

    from quant import costs, dashboard, sessions
    from quant.data import ROOT
    from quant.paper import load_settings

    path = ROOT / "paper" / "state.json"
    if not path.exists():
        print("还没有模拟账户。先运行 uv run quant daily", file=sys.stderr)
        return 1
    if sample:
        closed = load_settings(ROOT / "config" / "paper.toml").closed_days
        if not costs.should_sample(datetime.now(sessions.NEW_YORK), closed):
            print(
                f"现在不采：只在纽约时间 9:{30 + costs.OPEN_SKIP_MINUTES} 到 16:00 的交易时段里采，"
                "盘前盘后和刚开盘的价差不代表平时。"
            )
        else:
            tickers = list(json.loads(path.read_text(encoding="utf-8"))["shares"])
            got = costs.take_sample(ROOT, tickers)
            print(f"采到 {len(got)} / {len(tickers)} 只标的的买卖报价。")
    page = dashboard.page_data(ROOT)
    c = page["costs"]
    if c["verdict"] is None:
        print("历史不够长，回测还跑不起来，成本算不了。")
        return 1
    print(
        f"{MARKS[c['verdict']['level']]} {c['verdict']['title']}：{c['verdict']['detail']}"
    )
    r = c["replay"]
    print(
        f"  {c['capital']:,.0f} 美元的账户按这套规则，一年约 {r['per_year']:.0f} 笔，"
        f"一笔的中位数 {r['median_value']:,.0f} 美元，一年成交金额是账户的 {r['turnover']:.1f} 倍。"
    )
    for plan in c["plans"]:
        fee = r["fees"][plan["key"]]
        print(
            f"  {plan['name']}：合 {fee['bps']:.1f} 基点，一年占账户 {fee['drag'] * 100:.2f}%，"
            f"{fee['at_minimum'] * 100:.0f}% 的单子收的是每笔最低 {plan['minimum']:.2f} 美元。"
        )
    print(
        f"  假设的 {c['assumed_bps']:g} 基点：一年占账户 {r['assumed_drag'] * 100:.2f}%。"
    )
    s = c["spread"]
    if s["samples"]:
        print(
            f"  半个买卖价差：{s['half_bps']:.2f} 基点（按成交金额加权，{s['samples']} 个报价，"
            f"{s['rounds']} 次，{s['days']} 天）。"
        )
    else:
        print(
            "  买卖价差还没采到。交易时段里运行 uv run quant costs --sample，或者开着 quant serve。"
        )
    g = c["cagr"]
    print(
        f"  回测年化：按 {g['assumed_bps']:g} 基点是 {g['assumed'] * 100:.2f}%，"
        f"按 {g['measured_bps']:.1f} 基点是 {g['measured'] * 100:.2f}%。"
    )
    dashboard.build(ROOT, page)
    return 0


def _schedule(action: str) -> int:
    from quant import schedule
    from quant.data import ROOT

    try:
        if action == "install":
            plan = schedule.install(ROOT)
            print(
                f"装好了。每天 {'、'.join(plan['times'])}（本机时间）自动运行 quant daily。"
            )
            print(
                f"文件在 {plan['path']}，运行输出记在 {ROOT / 'paper' / 'logs' / 'daily.log'}。"
            )
            print("卸掉：uv run quant schedule remove")
        elif action == "remove":
            print("卸掉了。" if schedule.remove() else "本来就没装。")
        else:
            plan = schedule.status()
            if plan is None:
                print("没装。装：uv run quant schedule install")
            else:
                state = (
                    "系统在管"
                    if schedule.loaded()
                    else "文件在，但系统没在管，重装一次"
                )
                print(f"已装，每天 {'、'.join(plan['times'])}（本机时间）。{state}。")
    except schedule.ScheduleError as e:
        print(f"没弄成。{e}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="quant")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="拉日线数据存成 Parquet")
    dl.add_argument("--universe", default="with_btc")
    dl.add_argument("--start", default="2000-01-01")

    bt = sub.add_parser("backtest", help="跑基线回测并写报告")
    bt.add_argument("--universe", default="baseline")

    sub.add_parser("robustness", help="跑稳健性检查并写报告")
    sub.add_parser("rotation", help="跑月度动量轮动回测并写报告")
    sub.add_parser(
        "tradesize", help="碎单研究：换几种调仓规则，按真实佣金回测，写报告并记账"
    )

    sub.add_parser(
        "signal", help="收盘后补数据、更新模拟账户、写当天的清单（不接券商，不下单）"
    )

    sub.add_parser(
        "daily",
        help="每天收盘后的整套动作：出信号、写看板、体检、该提醒就提醒（定时任务跑的就是它）",
    )
    sub.add_parser(
        "check",
        help="体检：信号跑没跑、对账过没过、风险过没过线、数据对不对、清单上有没有单",
    )
    dq = sub.add_parser(
        "data",
        help="数据质量：日线齐不齐、有没有尖峰、和第二来源对不对得上、和当时记的一不一样",
    )
    dq.add_argument(
        "--accept",
        action="store_true",
        help="核对过了，把现在报出来的尖峰、对不上、被改过的记成看过了，以后不再报",
    )
    cost = sub.add_parser(
        "costs",
        help="成交成本：假设的 5 基点，和按公开佣金费率、采到的买卖价差算出来的比",
    )
    cost.add_argument(
        "--sample", action="store_true", help="先采一次买卖价差（只在交易时段里采）"
    )
    plan = sub.add_parser("schedule", help="让 macOS 每天收盘后自动运行 quant daily")
    plan.add_argument("action", choices=["install", "remove", "status"])
    sub.add_parser("notify-test", help="发一条测试提醒，看通知能不能收到")

    dash = sub.add_parser(
        "dashboard", help="把模拟账户写成一个网页（paper/dashboard.html），只读本地文件"
    )
    dash.add_argument("--open", action="store_true", help="写完后用浏览器打开")

    live = sub.add_parser(
        "serve", help="起本机的实时看板：页面每两秒更新价格和净值（只读，不下单）"
    )
    live.add_argument("--port", type=int, default=8765)
    live.add_argument("--no-open", action="store_true", help="不自动打开浏览器")

    args = parser.parse_args()
    if args.command == "download":
        from quant.data import download, load_universe

        # GMOM 不进标的池，只在轮动报告里当真实基金的参照
        tickers = load_universe(args.universe).tickers + ["^IRX", "GMOM"]
        for ticker, rows in download(tickers, start=args.start).items():
            print(f"{ticker}: {rows} 行")
    elif args.command == "backtest":
        from quant.report import build

        print(f"报告写到 {build(args.universe)}")
    elif args.command == "robustness":
        from quant.robustness import build

        build()
    elif args.command == "rotation":
        from quant.rotation_report import build

        build()
    elif args.command == "tradesize":
        from quant.tradesize import build

        print(f"报告写到 {build()}")
    elif args.command == "signal":
        from quant.paper import SignalError, run_signal

        try:
            outcome = run_signal()
        except SignalError as e:
            print(f"没有出清单，模拟账户没动。{e}", file=sys.stderr)
            raise SystemExit(1) from None
        for line in outcome.summary:
            print(line)
        print(f"清单写到 {outcome.path}")

        from quant import dashboard, history, quality
        from quant.data import ROOT

        checked = quality.for_root(ROOT, quality.fetch_second)
        page = dashboard.page_data(ROOT)
        added = history.after_run(
            ROOT,
            page["risk"]["drawdown"]["backtest_worst"],
            data_checks={c["key"]: c["level"] for c in checked["checks"]},
        )
        if added:
            print(f"每日记录补了 {len(added)} 天：{'、'.join(added)}")
        print(f"看板写到 {dashboard.build(ROOT, dashboard.attach_records(ROOT, page))}")
    elif args.command == "daily":
        from quant.daily import run_daily

        raise SystemExit(run_daily())
    elif args.command == "check":
        raise SystemExit(_check())
    elif args.command == "data":
        raise SystemExit(_data(args.accept))
    elif args.command == "costs":
        raise SystemExit(_costs(args.sample))
    elif args.command == "schedule":
        raise SystemExit(_schedule(args.action))
    elif args.command == "notify-test":
        from quant import notify
        from quant.data import ROOT

        sent = notify.send(
            "量化：测试提醒",
            "能看到这条，说明提醒是通的。",
            notify.load(ROOT / "config" / "notify.toml"),
        )
        print(f"发出去了：{'、'.join(sent)}" if sent else "没有一个通道发成功。")
        raise SystemExit(0 if sent else 1)
    elif args.command == "dashboard":
        from quant.dashboard import build
        from quant.paper import SignalError

        try:
            path = build()
        except SignalError as e:
            print(f"没有写看板。{e}", file=sys.stderr)
            raise SystemExit(1) from None
        print(f"看板写到 {path}")
        if args.open:
            import webbrowser

            webbrowser.open(path.as_uri())
    elif args.command == "serve":
        from quant.live import serve
        from quant.paper import SignalError

        try:
            serve(port=args.port, open_browser=not args.no_open)
        except SignalError as e:
            print(f"没有起服务。{e}", file=sys.stderr)
            raise SystemExit(1) from None
        except OSError as e:
            print(f"没有起服务，端口 {args.port} 用不了：{e}", file=sys.stderr)
            raise SystemExit(1) from None
