"""模拟账户的看板页面。只读本地文件，不联网，不改模拟账户，不下单。

把 paper/state.json 和 data/daily/ 里的数据整理成一份 JSON，嵌进 dashboard.html 模板，
写成 paper/dashboard.html。页面是单个文件，双击就能在浏览器里打开。

页面上的数和每日清单（paper/orders/<日期>.md）出自同一批函数：
目标仓位用 strategy.target_weights，要下的单直接读 state.json 里的 pending。
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quant import costs, data, health, history, quality, risk, sessions, stats
from quant.backtest import run, static_mix
from quant.data import ROOT
from quant.paper import (
    DISCLAIMER,
    RECON_LIMIT,
    RECON_WINDOW,
    WEEKDAYS,
    Market,
    SignalError,
    _reason,
    load_market,
    load_settings,
    reconcile,
)

TEMPLATE = Path(__file__).with_name("dashboard.html")
SIGNAL_DAYS = 60  # 信号热力图往回看多少个交易日
RECENT_FILLS = 40  # 成交记录最多列多少笔
CLASS_NAMES = {
    "equity": "股票",
    "bond": "债券",
    "commodity": "商品",
    "real_estate": "房地产",
    "crypto": "加密货币",
}
# 对照组：名字 -> 固定比例。标的池里没有这些标的时跳过。
BENCHMARKS = {
    "60/40（SPY/IEF）": {"SPY": 0.6, "IEF": 0.4},
    "只拿 SPY": {"SPY": 1.0},
}


def _num(x: float, digits: int = 6) -> float | None:
    """JSON 里不能有 NaN；空值写成 null。"""
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else round(x, digits)


def _label(d: pd.Timestamp | date) -> str:
    return f"{d:%Y-%m-%d}（周{WEEKDAYS[d.weekday()]}）"


def positions(state: dict, market: Market) -> list[dict]:
    """每只标的一行：现有仓位、目标仓位、不动区间、要下的单、信号、波动率。"""
    day = pd.Timestamp(state["asof"])
    idx = market.close.index
    before = idx[idx.get_loc(day) - 1]
    nav = state["nav"]
    close = market.close.loc[day]
    weight, band, forecast = (
        market.targets.weight,
        market.targets.band.loc[day],
        market.targets.forecast,
    )
    rows = []
    for t in market.universe.tickers:
        held = state["shares"][t]
        current = held * close[t] / nav
        target = float(weight.loc[day, t])
        low, high = max(target - band[t], 0.0), target + band[t]
        qty = state["pending"].get(t, 0)
        cls = market.universe.asset_class[t]
        rows.append(
            {
                "ticker": t,
                "cls": CLASS_NAMES.get(cls, cls),
                "close": _num(close[t], 4),
                "shares": held,
                "current": _num(current),
                "target": _num(target),
                "target_prev": _num(weight.loc[before, t]),
                "low": _num(low),
                "high": _num(high),
                "qty": qty,
                "amount": _num(qty * close[t], 2),
                "reason": _reason(
                    current,
                    low,
                    high,
                    qty,
                    float(forecast.loc[day, t]),
                    nav,
                    state.get("min_trade", 0.0),
                ),
                "forecast": _num(forecast.loc[day, t], 2),
                "forecast_prev": _num(forecast.loc[before, t], 2),
                "vol": _num(market.ann_vol.loc[day, t], 4),
                "vol_prev": _num(market.ann_vol.loc[before, t], 4),
            }
        )
    return rows


def nav_history(state: dict, market: Market) -> dict:
    """模拟账户每天的净值，和回测引擎从第一个成交日重跑出来的净值。"""
    hist = state["history"]
    dates = [h["date"] for h in hist]
    replay: list[float | None] = [None] * len(hist)
    if len(hist) >= 2:
        start = pd.Timestamp(dates[1])
        result = run(market.adj, market.targets, state["cost_bps"], start=start)
        backtest = state["initial_cash"] * (1.0 + result.returns).cumprod()
        replay = [_num(state["initial_cash"], 2)] + [
            _num(backtest.get(pd.Timestamp(d), float("nan")), 2) for d in dates[1:]
        ]
    return {
        "dates": dates,
        "paper": [_num(h["nav"], 2) for h in hist],
        "backtest": replay,
        "cash_share": [_num(h["cash"] / h["nav"], 4) for h in hist],
    }


def recent_fills(state: dict) -> list[dict]:
    out = []
    for h in reversed(state["history"]):
        for f in h["fills"]:
            out.append(
                {
                    "date": h["date"],
                    "ticker": f["ticker"],
                    "shares": f["shares"],
                    "price": _num(f["price"], 4),
                    "amount": _num(f["amount"], 2),
                    "cost": _num(f["cost"], 2),
                }
            )
            if len(out) == RECENT_FILLS:
                return out
    return out


def signal_history(state: dict, market: Market) -> dict:
    day = pd.Timestamp(state["asof"])
    window = market.targets.forecast.loc[:day].tail(SIGNAL_DAYS)
    return {
        "dates": [str(d.date()) for d in window.index],
        "rows": [
            {"ticker": t, "values": [_num(v, 1) for v in window[t]]}
            for t in market.universe.tickers
        ],
    }


def long_run(
    market: Market,
    cost_bps: float,
    data_dir: Path,
    min_trade: float = 0.0,
    capital: float = 0.0,
) -> dict | None:
    """这套规则在全部历史上的回测，和两个对照组。每周取一个点画图，指标按日算。"""
    # 起点和 report.start_date 一个规矩：加密货币以外的标的都有信号之后。
    # 加密货币的 ETF 2024 年才上市，等它们的话前面十几年就没了；它们上市前不占仓位。
    forecast = market.targets.forecast
    core = [t for t in forecast.columns if market.universe.asset_class[t] != "crypto"]
    ready = forecast[core].notna().all(axis=1)
    if not ready.any():
        return None
    first = market.adj.index.get_loc(ready.idxmax())
    if first + 2 >= len(market.adj.index):
        return None
    start = market.adj.index[first + 1]

    curves = {
        "趋势基线（模拟账户用的规则）": run(
            market.adj,
            market.targets,
            cost_bps,
            start=start,
            min_trade=min_trade,
            capital=capital,
        ).returns
    }
    for name, mix in BENCHMARKS.items():
        if all(t in market.adj.columns for t in mix):
            curves[name] = static_mix(market.adj, mix, start)
    try:
        rf = data.load_risk_free(market.adj.index, data_dir)
        rf_note = "夏普按超过 13 周美国国债收益的部分算。"
    except FileNotFoundError:
        rf = pd.Series(0.0, index=market.adj.index)
        rf_note = "没有无风险利率数据，夏普按总收益算。"

    week = None
    series = []
    for name, returns in curves.items():
        eq = stats.equity(returns).resample("W-FRI").last().dropna()
        dd = stats.drawdown(returns).resample("W-FRI").min().reindex(eq.index)
        week = eq.index
        m = stats.summarize(returns, rf)
        series.append(
            {
                "name": name,
                "equity": [_num(v, 4) for v in eq],
                "drawdown": [_num(v, 4) for v in dd],
                "stats": {
                    k: _num(m[k], 4)
                    for k in ("cagr", "vol", "sharpe", "max_drawdown", "worst_year")
                },
            }
        )
    late = {
        t: str(forecast[t].first_valid_index().date())
        for t in forecast.columns
        if t not in core and forecast[t].notna().any()
    }
    if late:
        rf_note += (
            " 加密货币的 ETF 上市晚，有信号之后才进组合："
            + "、".join(f"{t} 从 {d}" for t, d in late.items())
            + "。"
        )
    return {
        "start": str(start.date()),
        "end": str(market.adj.index[-1].date()),
        "dates": [str(d.date()) for d in week],
        "series": series,
        "cost_bps": cost_bps,
        "note": rf_note,
    }


def payload(
    state: dict, market: Market, closed: frozenset[date], data_dir: Path
) -> dict:
    day = pd.Timestamp(state["asof"])
    today = state["history"][-1]
    nav, cash = state["nav"], state["cash"]
    rows = positions(state, market)
    buy = sum(max(r["amount"], 0.0) for r in rows)
    sell = sum(max(-r["amount"], 0.0) for r in rows)
    rate = state["cost_bps"] / 1e4

    skipped = 0
    for h in reversed(state["history"][:-1]):
        if not h["late"]:
            break
        skipped += 1

    recon = reconcile(state, market)
    history = long_run(
        market,
        state["cost_bps"],
        data_dir,
        state.get("min_trade", 0.0),
        state["initial_cash"],
    )
    # 回测里这套规则到过的最深回撤，风险那一页拿它当参照
    backtest_worst = history["series"][0]["stats"]["max_drawdown"] if history else None
    return {
        "disclaimer": DISCLAIMER,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "asof": state["asof"],
        "asof_label": _label(day),
        "fill_label": _label(sessions.next_session(day.date(), closed)),
        "start_date": state["start_date"],
        "universe": state["universe"],
        "cost_bps": state["cost_bps"],
        "min_trade": state.get("min_trade", 0.0),
        "skipped_days": skipped,
        "account": {
            "nav": _num(nav, 2),
            "cash": _num(cash, 2),
            "initial": _num(state["initial_cash"], 2),
            "ret": _num(nav / state["initial_cash"] - 1.0),
            "invested": _num(1.0 - cash / nav),
            "target_gross": _num(market.targets.weight.loc[day].sum()),
            "buy": _num(buy, 2),
            "sell": _num(sell, 2),
            "cash_after": _num(cash - (buy - sell) - (buy + sell) * rate, 2),
            "cost_today": _num(today["cost"], 2),
            "dividends_today": _num(sum(today["dividends"].values()), 2),
            "trading_days": len(state["history"]) - 1,
        },
        "recon": None
        if recon is None
        else {
            "diff": _num(recon.diff, 8),
            "change": _num(recon.change, 8),
            "worst": _num(recon.worst, 8),
            "worst_date": str(recon.worst_date.date()),
            "limit": RECON_LIMIT,
            "window": RECON_WINDOW,
            "drift": _num(recon.drift, 8),
            "gap": _num(recon.gap, 4),
            "exact_ok": recon.exact_ok,
            "ok": recon.ok,
            "note": recon.note,
        },
        "positions": rows,
        "history": nav_history(state, market),
        "fills": recent_fills(state),
        "signals": signal_history(state, market),
        "long_run": history,
        "risk": risk.risk_report(state, market, backtest_worst),
        "pnl": risk.attribution(state, market),
        "live": None,  # quant serve 提供页面时填上，页面据此决定要不要去要实时数据
    }


def render(page_data: dict) -> str:
    blob = json.dumps(page_data, ensure_ascii=False, separators=(",", ":"))
    # 防止数据里出现 </script> 把页面截断
    blob = blob.replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", blob)


def page_data(root: Path = ROOT) -> dict:
    """读模拟账户和本地数据，整理出页面要的全部数据。模拟账户还没建时抛 SignalError。"""
    state_path = root / "paper" / "state.json"
    if not state_path.exists():
        raise SignalError("还没有模拟账户。先运行 quant signal。")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    settings = load_settings(root / "config" / "paper.toml")
    universe = data.load_universe(state["universe"], root / "config" / "universe.toml")
    data_dir = root / "data" / "daily"
    market = load_market(universe, data_dir)
    if pd.Timestamp(state["asof"]) not in market.close.index:
        raise SignalError(f"数据里没有 {state['asof']} 这一天，先运行 quant signal。")
    # 数据质量要看全量数据（数据源改历史改的就是全量），用上次核对第二来源的结果，不联网
    checked = quality.report(root, state, market, quality.saved_second(root))
    # 模拟账户记到哪天，页面就只用到哪天的数据
    market = market.until(pd.Timestamp(state["asof"]))
    out = payload(state, market, settings.closed_days, data_dir)
    out["quality"] = checked
    # 成交成本：假设的和按公开费率、采到的价差算出来的
    long = out["long_run"]
    out["costs"] = costs.report(
        root,
        state,
        market,
        long["start"] if long else None,
        long["series"][0]["stats"]["cagr"] if long else None,
    )
    # 生成这一页时的体检结果；实时页会每两秒换成最新的
    out["health"] = health.for_root(
        root,
        state,
        out["recon"],
        settings.closed_days,
        risk=out["risk"],
        quality=checked,
    )
    return attach_records(root, out)


JOURNAL_KEYS = (
    "date",
    "late",
    "nav",
    "change",
    "pnl",
    "gross",
    "target_gross",
    "vol",
    "drawdown",
    "flags",
    "data",
    "recon",
    "orders",
    "fills",
    "cost",
)
JOURNAL_DAYS = 260  # 页面上带最近多少天的每日记录（一年左右）
RUN_ROWS = 40


def attach_records(root: Path, page: dict) -> dict:
    """把落盘的记录放进页面数据：每日记录、运行记录、发过的提醒、存了多少东西。"""
    journal = history.read_journal(root)
    page["journal"] = {
        "days": len(journal),
        "first": journal[0]["date"] if journal else None,
        "rows": [
            {k: row.get(k) for k in JOURNAL_KEYS} for row in journal[-JOURNAL_DAYS:]
        ],
    }
    page["runs"] = health.read_runs(root, RUN_ROWS)
    page["alerts"] = health.read_alerts(root)
    page["store"] = history.summary(root)
    return page


def build(root: Path = ROOT, page: dict | None = None) -> Path:
    """写 paper/dashboard.html：不联网的静态页。实时的那一版由 quant serve 提供。"""
    out = root / "paper" / "dashboard.html"
    text = render(page_data(root) if page is None else page)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)
    return out
