import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_ops import levels, ny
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

from quant import data, health, risk
from quant.daily import run_daily
from quant.paper import Market, load_market
from quant.strategy import ANNUAL_DAYS


def account(tmp_path: Path, days: int) -> tuple[Path, dict, Market]:
    """建一个模拟账户，往后跑 days 个交易日（中间几天不跑，让它补算）。"""
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    run_day(root, yahoo, DAYS[START + days // 2])
    run_day(root, yahoo, DAYS[START + days])
    state = read_state(root)
    universe = data.load_universe("test", root / "config" / "universe.toml")
    return root, state, load_market(universe, root / "data" / "daily")


def test_attribution_adds_up_to_the_nav_change(tmp_path):
    _, state, market = account(tmp_path, 120)
    pnl = risk.attribution(state, market)
    hist = state["history"]
    assert pnl["shares_ok"] and pnl["days"] == len(hist) - 1 == 120

    # 每个时间段：价格 + 分红 + 成本 = 净值变动，残差是 0
    for w in pnl["windows"]:
        assert abs(w["residual"]) < 1e-6, w
        assert w["price"] + w["dividends"] + w["cost"] == pytest.approx(
            w["change"], abs=0.02
        )
    by_key = {w["key"]: w for w in pnl["windows"]}
    assert by_key["all"]["change"] == pytest.approx(
        state["nav"] - state["initial_cash"], abs=0.01
    )
    assert by_key["day"]["change"] == pytest.approx(
        hist[-1]["nav"] - hist[-2]["nav"], abs=0.01
    )
    assert by_key["week"]["base"] == pytest.approx(hist[-6]["nav"], abs=0.01)
    month = hist[-1]["date"][:7]
    before = [h for h in hist if h["date"][:7] < month]
    assert by_key["month"]["base"] == pytest.approx(before[-1]["nav"], abs=0.01)

    # 按标的加起来也是净值变动；按类别加起来一样
    rows = pnl["rows"]
    assert rows and pnl["idle"] == len(state["shares"]) - len(rows)
    for key, w in by_key.items():
        assert sum(r["by"][key] for r in rows) == pytest.approx(w["change"], abs=0.05)
        assert sum(c["by"][key] for c in pnl["classes"]) == pytest.approx(
            w["change"], abs=0.05
        )
    # 价格盈亏 = 已实现 + 浮动；成本、分红和账户里记的一样
    for r in rows:
        assert r["realized"] + r["unrealized"] == pytest.approx(r["price"], abs=0.02)
        assert r["shares"] == state["shares"][r["ticker"]]
    assert pnl["costs"]["total"] == pytest.approx(
        sum(h["cost"] for h in hist), abs=0.01
    )
    assert sum(r["dividends"] for r in rows) == pytest.approx(
        sum(sum(h["dividends"].values()) for h in hist), abs=0.05
    )
    assert sum(r["dividends"] for r in rows) > 0  # 造的数据里 AAA、BBB 会分红
    # 每天一根柱子，加起来是总变动
    assert len(pnl["daily"]["dates"]) == 120
    assert sum(pnl["daily"]["total"]) == pytest.approx(by_key["all"]["change"], abs=0.7)
    for i in (0, 60, 119):
        assert sum(v[i] for v in pnl["daily"]["classes"].values()) == pytest.approx(
            pnl["daily"]["total"][i], abs=0.05
        )


def test_attribution_notices_a_missing_fill(tmp_path):
    _, state, market = account(tmp_path, 60)
    filled = next(h for h in state["history"] if h["fills"])
    filled["fills"] = filled["fills"][1:] or []
    if len(filled["fills"]) == 0:
        filled["cost"] = 0.0
    pnl = risk.attribution(state, market)
    worst = max(abs(w["residual"]) for w in pnl["windows"])
    assert not pnl["shares_ok"] or worst > 0.01


def test_portfolio_volatility_by_hand():
    idx = ["A", "B"]
    vol = np.array([0.20, 0.10])

    def cov(rho: float) -> pd.DataFrame:
        corr = np.array([[1.0, rho], [rho, 1.0]])
        return pd.DataFrame(corr * np.outer(vol, vol), index=idx, columns=idx)

    w = pd.Series([0.5, 0.5], index=idx)
    # 完全同涨同跌：组合波动就是各自的加起来
    same = risk.book(w, cov(1.0), 0.10)
    assert same["vol"] == pytest.approx(0.5 * 0.20 + 0.5 * 0.10)
    # 不相关：平方和开方
    apart = risk.book(w, cov(0.0), 0.10)
    assert apart["vol"] == pytest.approx(math.hypot(0.10, 0.05))
    assert apart["share"]["A"] == pytest.approx(0.8) and apart[
        "share"
    ].sum() == pytest.approx(1.0)
    assert apart["vol_ratio"] == pytest.approx(apart["vol"] / 0.10)
    assert apart["gross"] == pytest.approx(1.0)
    # 空仓：波动是 0，不报错
    empty = risk.book(pd.Series([0.0, 0.0], index=idx), cov(0.3), 0.10)
    assert empty["vol"] == 0 and empty["share"].sum() == 0


def test_risk_report_on_an_account(tmp_path):
    _, state, market = account(tmp_path, 120)
    day = pd.Timestamp(state["asof"])
    report = risk.risk_report(state, market, backtest_worst=-0.09)

    held = {t: n for t, n in state["shares"].items() if n}
    assert held, "跑了 120 天应该有持仓"
    w = pd.Series(
        {
            t: n * market.close.loc[day, t] / state["nav"]
            for t, n in state["shares"].items()
        }
    )
    assert report["now"]["gross"] == pytest.approx(w.sum(), abs=1e-5)
    # 预期波动：自己用协方差算一遍
    vol = market.ann_vol.loc[day]
    corr = market.adj.loc[:day].pct_change().tail(risk.CORR_DAYS).corr()
    by_hand = math.sqrt(float((w * vol) @ corr.loc[w.index, w.index] @ (w * vol)))
    assert report["now"]["vol"] == pytest.approx(by_hand, rel=1e-4)
    assert report["daily_move"] == pytest.approx(
        state["nav"] * by_hand / math.sqrt(ANNUAL_DAYS), rel=1e-3
    )
    rows = {r["ticker"]: r for r in report["rows"]}
    assert sum(r["share"] for r in rows.values()) == pytest.approx(1.0, abs=1e-4)
    assert sum(c["share"] for c in report["classes"]) == pytest.approx(1.0, abs=1e-4)
    for t in held:
        assert rows[t]["alone"] == pytest.approx(w[t] * vol[t], abs=1e-5)
    # 清单上的单算进“成交后”
    after = sum(
        (state["shares"][t] + state["pending"].get(t, 0)) * market.close.loc[day, t]
        for t in state["shares"]
    )
    assert report["after"]["gross"] == pytest.approx(after / state["nav"], abs=1e-5)
    assert report["has_orders"] == any(state["pending"].values())
    assert report["target"]["gross"] == pytest.approx(
        market.targets.weight.loc[day].sum(), abs=1e-5
    )
    # 相关系数矩阵：对称，对角线不填数由页面处理
    m = report["corr"]["matrix"]
    assert m[0][1] == m[1][0] and len(m) == len(report["corr"]["tickers"]) == 4
    # 历史模拟：今天的比例放回过去
    sim = report["sim"]
    path = (
        market.adj.loc[:day, list(held)]
        .pct_change()
        .dropna()
        .mul(w[list(held)])
        .sum(axis=1)
    )
    assert sim["days"] == len(path)
    assert sim["worst_day"]["ret"] == pytest.approx(path.min(), abs=1e-6)
    assert sim["worst_day"]["date"] == str(path.idxmin().date())
    assert sim["q01"] == pytest.approx(path.quantile(0.01), abs=1e-6)
    assert (
        sim["worst_month"]["ret"] <= sim["worst_day"]["ret"]
        or sim["worst_month"]["ret"] < 0
    )
    # 造的数据从 2021 年开始，三段大跌里只有 2022 那段有数据
    by_name = {s["name"]: s for s in report["scenarios"]}
    assert by_name["2008 金融危机"]["ret"] is None
    assert set(by_name["2008 金融危机"]["missing"]) == set(held)
    start, end = pd.Timestamp("2022-01-03"), pd.Timestamp("2022-10-12")
    expect = (1 + path.loc[start:end]).prod() - 1
    assert by_name["2022 股债一起跌"]["ret"] == pytest.approx(expect, abs=1e-6)
    # 回撤
    nav = pd.Series([h["nav"] for h in state["history"]])
    assert report["drawdown"]["now"] == pytest.approx(
        nav.iloc[-1] / nav.max() - 1, abs=1e-6
    )
    assert report["drawdown"]["worst"] == pytest.approx(
        (nav / nav.cummax() - 1).min(), abs=1e-6
    )
    assert {f["key"] for f in report["flags"]} == {"vol", "drawdown", "margin"}


def test_risk_does_not_look_past_the_account_date(tmp_path):
    root, state, market = account(tmp_path, 60)
    yahoo = FakeYahoo(make_frames())
    yahoo.through = DAYS[START + 90]
    data.update(
        list(state["shares"]),
        pd.Timestamp(DAYS[START + 90]),
        root / "data" / "daily",
        yahoo,
    )
    universe = data.load_universe("test", root / "config" / "universe.toml")
    longer = load_market(universe, root / "data" / "daily")
    assert longer.close.index[-1] > market.close.index[-1]
    a = risk.risk_report(state, market, -0.09)
    b = risk.risk_report(state, longer, -0.09)
    for key in ("now", "after", "target", "sim", "drawdown", "rows"):
        assert json.dumps(a[key], sort_keys=True) == json.dumps(
            b[key], sort_keys=True
        ), key
    assert risk.attribution(state, market) == risk.attribution(state, longer)


def test_an_empty_account_has_no_risk_and_no_pnl(tmp_path):
    root = make_root(tmp_path)
    run_day(root, FakeYahoo(make_frames()), DAYS[START])
    state = read_state(root)
    universe = data.load_universe("test", root / "config" / "universe.toml")
    market = load_market(universe, root / "data" / "daily")
    report = risk.risk_report(state, market)
    assert report["now"]["vol"] == 0 and report["sim"] is None
    assert all(f["level"] == "ok" for f in report["flags"])
    assert "-0.00" not in report["summary"]
    pnl = risk.attribution(state, market)
    assert pnl["rows"] == [] and pnl["days"] == 0 and pnl["daily"]["dates"] == []
    assert all(w["change"] == 0 for w in pnl["windows"])


def test_flags_and_the_health_item():
    now = {"vol": 0.20, "gross": 1.2}
    dd = {"now": -0.12, "backtest_worst": -0.09}
    over = {f["key"]: f for f in risk.flags(now, dd, cash=-500.0, target_vol=0.10)}
    assert {f["level"] for f in over.values()} == {"warn"}
    assert "15%" in over["vol"]["detail"] and "-9.0%" in over["drawdown"]["detail"]
    fine = risk.flags(
        {"vol": 0.149, "gross": 0.9},
        {"now": -0.089, "backtest_worst": -0.09},
        10.0,
        0.10,
    )
    assert {f["level"] for f in fine} == {"ok"}
    # 没有回测可比时，回撤这一条不报
    alone = risk.flags(
        {"vol": 0.01, "gross": 0.1}, {"now": -0.5, "backtest_worst": None}, 1.0, 0.10
    )
    assert {f["key"]: f["level"] for f in alone}["drawdown"] == "ok"
    assert risk.fmt_pct(-0.00001) == "0.00%" and risk.fmt_pct(-0.0123) == "-1.23%"

    state = {"asof": "2024-03-01", "pending": {}}
    moment = ny(date(2024, 3, 1), 18)
    bad = {"flags": list(over.values()), "summary": ""}
    rows = health.checks(state, None, [], None, (), moment, bad)
    item = next(r for r in rows if r["key"] == "risk")
    assert (
        item["level"] == "warn"
        and "预期波动过线" in item["title"]
        and "保证金" in item["title"]
    )
    good = {"flags": fine, "summary": "预期年化波动 3.0%，回撤 0.00%"}
    rows = health.checks(state, None, [], None, (), moment, good)
    assert levels(rows)["risk"] == "ok"
    assert "risk" not in levels(health.checks(state, None, [], None, (), moment))


def test_daily_alerts_once_when_a_risk_line_is_crossed(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    sent: list[str] = []

    def send(title: str, body: str) -> list[str]:
        sent.append(title)
        return ["test"]

    def go(d: date) -> list[str]:
        yahoo.through = d
        assert run_daily(ny(d, 18), root, yahoo, send, echo=lambda _: None) == 0
        return health.read_runs(root)[-1]["alerts"]

    # 先跑到有持仓
    i = START
    go(DAYS[i])
    while not any(read_state(root)["shares"].values()):
        i += 1
        go(DAYS[i])
    assert not any("波动" in t for t in sent)
    assert health.read_runs(root)[-1]["risk_ok"] is True

    # 把线压到 0：只要有持仓就过线。过线那天提醒一次，之后一直在线外不重复
    monkeypatch.setattr(risk, "VOL_LIMIT", 0.0)
    assert "risk:vol" in go(DAYS[i + 1])
    assert sum("预期波动过线" in t for t in sent) == 1
    assert health.read_runs(root)[-1]["risk_ok"] is False
    assert "risk:vol" not in go(DAYS[i + 2])
    assert sum("预期波动过线" in t for t in sent) == 1
    # 回到线内再过线，会再提醒
    monkeypatch.setattr(risk, "VOL_LIMIT", 99.0)
    assert "risk:vol" not in go(DAYS[i + 3])
    monkeypatch.setattr(risk, "VOL_LIMIT", 0.0)
    assert "risk:vol" in go(DAYS[i + 4])
    assert sum("预期波动过线" in t for t in sent) == 2


def test_risk_and_pnl_are_in_the_page_and_the_live_feed(tmp_path):
    from quant import dashboard
    from quant.live import App, Book

    root, state, _ = account(tmp_path, 40)
    html = dashboard.build(root).read_text(encoding="utf-8")
    page = _page_data(html)
    assert page["risk"]["asof"] == state["asof"] and page["pnl"]["shares_ok"]
    # 回测里到过的最深回撤拿来当参照
    assert page["risk"]["drawdown"]["backtest_worst"] == pytest.approx(
        page["long_run"]["series"][0]["stats"]["max_drawdown"], abs=1e-4
    )
    assert levels(page["health"])["risk"] == "ok"
    assert 'id="v-risk"' in html and '["risk", "风险与归因"]' in html

    app = App(root, Book(), home=tmp_path)
    feed = app.live(now=ny(date.fromisoformat(state["asof"]), 18).timestamp())
    assert levels(feed["health"])["risk"] == "ok"
