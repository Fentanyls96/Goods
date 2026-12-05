import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_ops import levels, ny
from test_paper import DAYS, START, TICKERS, FakeYahoo, make_frames, read_state, run_day

from quant import costs, dashboard, data, health, paper
from quant.backtest import apply_buffer, run
from quant.paper import SignalError, load_market, reconcile, shadow

FLOOR = 1000.0
UNIVERSE = """
[test.classes.equity]
tickers = ["AAA", "CCC"]

[test.classes.bond]
tickers = ["BBB"]

[test.classes.commodity]
tickers = ["DDD"]
"""


def make_root(tmp_path: Path, min_trade: float = FLOOR) -> Path:
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "universe.toml").write_text(UNIVERSE, encoding="utf-8")
    (tmp_path / "config" / "paper.toml").write_text(
        'universe = "test"\ninitial_cash = 100000\ncost_bps = 5\nclosed_days = []\n'
        + (f"min_trade = {min_trade}\n" if min_trade else ""),
        encoding="utf-8",
    )
    return tmp_path


def market_of(root: Path):
    universe = data.load_universe("test", root / "config" / "universe.toml")
    return load_market(universe, root / "data" / "daily")


def run_to(root: Path, last: int, first: int = START) -> dict:
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[first])
    run_day(root, yahoo, DAYS[last])  # 中间漏的日子会补算
    return read_state(root)


def test_backtest_skips_moves_smaller_than_the_minimum(tmp_path):
    root = make_root(tmp_path)
    run_to(root, START + 250)
    m = market_of(root)
    start = pd.Timestamp(DAYS[START - 200])
    plain = run(m.adj, m.targets, 5.0, start=start)
    same = run(m.adj, m.targets, 5.0, start=start, min_trade=0.0, capital=100_000)
    pd.testing.assert_series_equal(plain.returns, same.returns)
    with pytest.raises(ValueError, match="capital"):
        run(m.adj, m.targets, 5.0, start=start, min_trade=FLOOR)

    out = run(m.adj, m.targets, 5.0, start=start, min_trade=FLOOR, capital=100_000)
    assert 0 < (out.turnover > 0).sum() < (plain.turnover > 0).sum()

    # 逐天核对：哪只标的调了，前一天收盘后要调的金额就一定够 1000 美元
    ret = m.adj.pct_change(fill_method=None).fillna(0.0).loc[start:].to_numpy()
    tgt = m.targets.weight.shift(1).fillna(0.0).loc[start:].to_numpy()
    band = m.targets.band.shift(1).fillna(0.0).loc[start:].to_numpy()
    w = out.weights.to_numpy()
    nav = 100_000 * (1 + out.returns).cumprod().to_numpy()
    moved = 0
    for i in range(1, len(w)):
        day = float(w[i - 1] @ ret[i])
        drifted = w[i - 1] * (1 + ret[i]) / (1 + day)
        traded = ~np.isclose(w[i], drifted, atol=1e-12)
        wanted = np.abs(apply_buffer(w[i - 1], tgt[i], band[i]) - w[i - 1]) * nav[i - 1]
        assert (wanted[traded] >= FLOOR - 1e-6).all()
        # 够 1000 美元、当天也还在区间外的，就一定调了
        outside = ~np.isclose(apply_buffer(drifted, tgt[i], band[i]), drifted)
        assert traded[(wanted >= FLOOR + 1e-6) & outside].all()
        moved += int(traded.sum())
    assert moved > 20


def test_backtest_with_a_minimum_does_not_look_ahead(tmp_path):
    root = make_root(tmp_path)
    run_to(root, START + 250)
    m = market_of(root)
    start = pd.Timestamp(DAYS[START - 200])
    cut = pd.Timestamp(DAYS[START + 100])
    before = run(m.adj, m.targets, 5.0, start=start, min_trade=FLOOR, capital=1e5)
    for t in TICKERS:
        path = root / "data" / "daily" / f"{t}.parquet"
        df = pd.read_parquet(path)
        df.loc[df.index > cut] *= 1.3
        df.to_parquet(path)
    m2 = market_of(root)
    after = run(m2.adj, m2.targets, 5.0, start=start, min_trade=FLOOR, capital=1e5)
    pd.testing.assert_frame_equal(after.weights.loc[:cut], before.weights.loc[:cut])
    assert not after.returns.equals(before.returns)


def test_paper_account_leaves_small_orders_out(tmp_path):
    with_floor = run_to(make_root(tmp_path / "a"), START + 250)
    without = run_to(make_root(tmp_path / "b", min_trade=0), START + 250)
    assert with_floor["min_trade"] == FLOOR and without.get("min_trade", 0.0) == 0.0

    def fills(state: dict) -> list[dict]:
        return [f for h in state["history"] for f in h["fills"]]

    assert 0 < len(fills(with_floor)) < len(fills(without)) * 0.7
    small = [f for f in fills(without) if abs(f["amount"]) < FLOOR / 2]
    assert small, "没有门槛的账户应该有不少小单子"
    # 有门槛的账户：成交额可以因为取整和隔夜的价格变动略低于门槛，但不会有很小的单子
    assert min(abs(f["amount"]) for f in fills(with_floor)) > FLOOR / 2
    assert np.median([abs(f["amount"]) for f in fills(with_floor)]) > FLOOR


def test_orders_follow_the_rule_and_say_why_nothing_moves(tmp_path):
    root = make_root(tmp_path)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    blocked = None
    for d in DAYS[START + 1 : START + 120]:
        run_day(root, yahoo, d)
        state = read_state(root)
        page = dashboard.page_data(root)
        for r in page["positions"]:
            gap = max(r["low"] - r["current"], r["current"] - r["high"], 0.0)
            value = gap * state["nav"]
            if r["qty"]:
                assert value >= FLOOR - 1.0  # 清单上的单，要调的金额都够门槛
            elif value >= 50 and value < FLOOR - 1.0:
                blocked = (d, r)
        if blocked:
            break
    assert blocked, "应该碰到出了区间但不够 1000 美元的时候"
    d, row = blocked
    assert "不到 1,000 美元，不动" in row["reason"]
    assert page["min_trade"] == FLOOR
    sheet = (root / "paper" / "orders" / f"{d}.md").read_text(encoding="utf-8")
    assert "不到 1,000 美元的不下单" in sheet and row["reason"] in sheet
    rows = health.for_root(root, state, page["recon"], (), ny(d, 18), home=tmp_path)
    orders = next(r for r in rows if r["key"] == "orders")
    if not any(state["pending"].values()):
        assert "不到 1,000 美元" in orders["detail"]


def test_changing_the_minimum_needs_a_fresh_account(tmp_path):
    root = make_root(tmp_path, min_trade=0)
    yahoo = FakeYahoo(make_frames())
    run_day(root, yahoo, DAYS[START])
    before = (root / "paper" / "state.json").read_bytes()
    make = root / "config" / "paper.toml"
    make.write_text(make.read_text("utf-8") + "min_trade = 1000\n", encoding="utf-8")
    with pytest.raises(SignalError, match="min_trade"):
        run_day(root, yahoo, DAYS[START + 1])
    assert (root / "paper" / "state.json").read_bytes() == before


@pytest.mark.parametrize("floor", [0.0, FLOOR])
def test_independent_replay_matches_the_account_to_the_cent(tmp_path, floor):
    root = make_root(tmp_path, min_trade=floor)
    state = run_to(root, START + 250)
    m = market_of(root)
    assert sum(sum(h["dividends"].values()) for h in state["history"]) > 0
    navs, held = shadow(state, m)
    recorded = pd.Series({pd.Timestamp(h["date"]): h["nav"] for h in state["history"]})
    assert (navs - recorded).abs().max() < 0.01
    assert held == state["shares"]

    recon = reconcile(state, m)
    assert recon.exact_ok and recon.ok and recon.gap < 0.01
    assert "一分不差" in recon.note
    # 和不取整的回测比只是参照：差得不大，但不要求一分不差
    assert abs(recon.worst) < paper.RECON_LIMIT

    # 多了一份持仓
    more = {**state, "shares": {**state["shares"]}}
    ticker = next(t for t, q in state["shares"].items() if q)
    more["shares"][ticker] += 1
    bad = reconcile(more, m)
    assert not bad.exact_ok and not bad.ok and "份数不一样" in bad.note
    # 某一天的净值差了半美元（比如漏扣了一笔成本）
    hist = [dict(h) for h in state["history"]]
    hist[-5]["nav"] -= 0.5
    bad = reconcile({**state, "history": hist}, m)
    assert not bad.ok and "净值差 0.50 美元" in bad.note
    # 数据源改了历史价格：账户是按旧价格记的，重放用的是新价格
    path = root / "data" / "daily" / f"{ticker}.parquet"
    df = pd.read_parquet(path)
    df.loc[pd.Timestamp(DAYS[START + 100]), ["close", "adj_close"]] *= 1.01
    df.to_parquet(path)
    assert not reconcile(state, market_of(root)).exact_ok


def test_replay_is_written_separately_from_the_account_code(tmp_path, monkeypatch):
    root = make_root(tmp_path)
    state = run_to(root, START + 60)
    m = market_of(root)
    want = shadow(state, m)

    def boom(*_: object, **__: object):
        raise AssertionError("重放不该用到账户那套代码")

    for name in ("make_orders", "step", "advance", "implied_dividends", "new_state"):
        monkeypatch.setattr(paper, name, boom)
    navs, held = shadow(state, m)
    pd.testing.assert_series_equal(navs, want[0])
    assert held == want[1]


def test_failed_reconciliation_reaches_the_page_and_the_health_check(tmp_path):
    root = make_root(tmp_path)
    state = run_to(root, START + 30)
    page = dashboard.page_data(root)
    assert page["recon"]["ok"] and page["recon"]["exact_ok"]
    assert page["recon"]["gap"] < 0.01 and page["recon"]["window"] == 63
    rows = health.for_root(root, state, page["recon"], (), ny(DAYS[START + 30], 18))
    assert levels(rows)["recon"] == "ok"

    # 账户文件被动过
    ticker = next(t for t, q in state["shares"].items() if q)
    state["shares"][ticker] += 3
    (root / "paper" / "state.json").write_text(json.dumps(state), encoding="utf-8")
    page = dashboard.page_data(root)
    assert not page["recon"]["ok"] and "对不上" in page["recon"]["note"]
    rows = health.for_root(root, state, page["recon"], (), ny(DAYS[START + 30], 18))
    item = next(r for r in rows if r["key"] == "recon")
    assert item["level"] == "fail" and "对不上" in item["detail"]


def test_cost_replay_uses_the_accounts_minimum(tmp_path):
    root = make_root(tmp_path)
    state = run_to(root, START + 1)
    m = market_of(root)
    start = pd.Timestamp(DAYS[START])
    with_floor = costs.replay(m, start, state["initial_cash"], FLOOR)
    first = {f["ticker"]: f["shares"] for f in state["history"][1]["fills"]}
    got = {t: int(q) for t, q in with_floor["filled"].iloc[1].items() if q}
    assert got == first

    run_day(root, FakeYahoo(make_frames()), DAYS[START + 250])
    m = market_of(root)
    with_floor = costs.replay(m, start, 100_000, FLOOR)
    without = costs.replay(m, start, 100_000)
    assert with_floor["trades"] < without["trades"] * 0.7
    assert with_floor["fees"]["fixed"]["bps"] < without["fees"]["fixed"]["bps"]
    c = dashboard.page_data(root)["costs"]
    assert c["min_trade"] == FLOOR
    # 页面上的重放从长期回测的起点开始，用的是账户的门槛
    begin = pd.Timestamp(c["replay"]["start"])
    assert c["replay"]["per_year"] == costs.replay(m, begin, 100_000, FLOOR)["per_year"]
    assert c["replay"]["per_year"] < costs.replay(m, begin, 100_000)["per_year"]
