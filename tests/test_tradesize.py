from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_paper import DAYS, START, TICKERS, FakeYahoo, make_frames, make_root, run_day

from quant import data, tradesize
from quant.backtest import run
from quant.costs import PLANS, commission
from quant.paper import load_market
from quant.tradesize import Rule, simulate

FIXED = PLANS[0]
BEGIN = pd.Timestamp(DAYS[300])


@pytest.fixture(scope="module")
def market(tmp_path_factory):
    root = make_root(tmp_path_factory.mktemp("tradesize"))
    run_day(root, FakeYahoo(make_frames()), DAYS[START + 200])
    universe = data.load_universe("test", root / "config" / "universe.toml")
    return load_market(universe, root / "data" / "daily"), root


def test_baseline_rule_without_rounding_is_the_plain_backtest(market):
    m, _ = market
    ours = simulate(m, tradesize.RULES[0], BEGIN, cost_bps=5.0)
    plain = run(m.adj, m.targets, 5.0, start=BEGIN)
    assert tradesize.RULES[0] == Rule("base", "基线：调到边上，带宽 10%")
    pd.testing.assert_series_equal(ours.returns, plain.returns)
    pd.testing.assert_frame_equal(ours.weights, plain.weights)
    assert ours.value.sum(axis=1).to_numpy() == pytest.approx(plain.turnover.to_numpy())
    assert (ours.shares == 0).all().all()  # 不取整时没有份数


def test_rounded_trades_are_whole_shares_and_pay_the_published_fee(market):
    m, _ = market
    out = simulate(m, tradesize.RULES[0], BEGIN, 50_000, FIXED)
    shares = out.shares.to_numpy()
    assert (shares == np.round(shares)).all() and (shares != 0).any()
    assert (out.weights.to_numpy() >= -1e-12).all()  # 只做多，不会卖成负的
    # 每天的成本就是当天每笔的佣金加起来，除以账户大小
    price = m.close.loc[out.shares.index, TICKERS].to_numpy()
    fee = commission(shares, price, FIXED).sum(axis=1) / 50_000
    assert out.cost.to_numpy() == pytest.approx(fee)
    # 仓位的变动就是成交的份数乘价格
    day = int(np.argmax((shares != 0).sum(axis=1)))
    moved = np.abs(shares[day]) * price[day] / 50_000
    assert out.value.iloc[day].to_numpy() == pytest.approx(moved)
    # 同一条仓位路径，净收益比毛收益少的就是成本
    gap = (1 + out.gross_returns) * (1 - out.cost) - 1 - out.returns
    assert gap.abs().max() < 1e-12


def test_no_rule_looks_ahead(market, tmp_path):
    m, root = market
    cut = pd.Timestamp(DAYS[START + 100])
    before = {r.key: simulate(m, r, BEGIN, 50_000, FIXED) for r in tradesize.RULES}
    # 把 cut 之后的价格改掉，另存一份数据
    other = make_root(tmp_path)
    (other / "data" / "daily").mkdir(parents=True)
    for t in TICKERS:
        df = pd.read_parquet(root / "data" / "daily" / f"{t}.parquet")
        df.loc[df.index > cut] *= 1.4
        df.to_parquet(other / "data" / "daily" / f"{t}.parquet")
    universe = data.load_universe("test", other / "config" / "universe.toml")
    changed = load_market(universe, other / "data" / "daily")
    for rule in tradesize.RULES:
        after = simulate(changed, rule, BEGIN, 50_000, FIXED)
        old = before[rule.key]
        pd.testing.assert_frame_equal(after.weights.loc[:cut], old.weights.loc[:cut])
        pd.testing.assert_series_equal(after.returns.loc[:cut], old.returns.loc[:cut])
        assert not after.returns.equals(old.returns), rule.key


def test_minimum_trade_value_drops_small_orders(market):
    m, _ = market
    capital = 50_000
    counts = []
    for floor in (0, 300, 1000):
        out = simulate(m, Rule("x", "x", min_value=floor), BEGIN, capital, FIXED)
        price = m.close.loc[out.shares.index, TICKERS].to_numpy()
        dollars = np.abs(out.shares.to_numpy()) * price
        done = dollars[dollars > 0]
        assert done.min() >= floor
        counts.append(len(done))
    assert counts[0] > counts[1] > counts[2] > 0


def test_where_a_trade_lands_follows_the_rule(market):
    m, _ = market
    capital = 5_000_000  # 账户很大，取整的影响可以不计
    target = m.targets.weight[TICKERS].shift(1).fillna(0.0)
    band = m.targets.band[TICKERS].shift(1).fillna(0.0)
    for to in (0.0, 0.5, 1.0):
        out = simulate(m, Rule("x", "x", to=to), BEGIN, capital, FIXED)
        traded = out.shares.to_numpy() != 0
        assert traded.sum() > 100
        gap = (out.weights - target.loc[out.weights.index]).abs().to_numpy()
        width = band.loc[out.weights.index].to_numpy()
        # 成交之后离目标还有多远：到边上是一个带宽，到中间是半个，到目标是 0
        left = gap[traded] / width[traded]
        assert np.median(left) == pytest.approx(1.0 - to, abs=0.02)
    # 调得越深，笔数越少、每笔越大
    edge = simulate(m, Rule("x", "x", to=0.0), BEGIN, capital, FIXED)
    full = simulate(m, Rule("x", "x", to=1.0), BEGIN, capital, FIXED)
    assert (full.shares != 0).sum().sum() < (edge.shares != 0).sum().sum()


def test_wider_band_and_weekly_checks_trade_less(market):
    m, _ = market
    base = simulate(m, Rule("x", "x"), BEGIN, 50_000, FIXED)
    wide = simulate(m, Rule("x", "x", band=3.0), BEGIN, 50_000, FIXED)
    week = simulate(m, Rule("x", "x", weekly=True), BEGIN, 50_000, FIXED)

    def n(o) -> int:
        return int((o.shares != 0).sum().sum())

    assert n(wide) < n(base) and n(week) < n(base)
    # 一周调一次：只在每周最后一个交易日成交
    days = week.shares.index[(week.shares != 0).any(axis=1)]
    all_days = week.shares.index
    for d in days:
        later = all_days[all_days > d]
        assert len(later) == 0 or later[0].to_period("W-FRI") != d.to_period("W-FRI")


def test_study_gives_one_row_per_rule_and_fewer_trades_cost_less(market):
    m, _ = market
    rf = pd.Series(0.0, index=m.adj.index)
    ledger = Path(tradesize.__file__).resolve().parents[2] / "trials.jsonl"
    before = ledger.read_bytes() if ledger.exists() else None
    rows = tradesize.study(m, BEGIN, rf, 50_000)
    after = ledger.read_bytes() if ledger.exists() else None
    assert before == after  # 不说要记账就不记
    assert [r["rule"]["key"] for r in rows] == [r.key for r in tradesize.RULES]
    by = {r["rule"]["key"]: r["plans"] for r in rows}
    base = by["base"]["fixed"]
    assert base["drift"] < 0.02 and base["trades_per_year"] > 50
    # 固定费率每笔最低收得多，同一条规则下比阶梯贵
    for plans in by.values():
        assert plans["fixed"]["cost_drag"] >= plans["tiered"]["cost_drag"]
        assert plans["fixed"]["trades_per_year"] == plans["tiered"]["trades_per_year"]
    # 最小成交额越高，笔数越少，成本占比越低，仓位离理想的越远
    chain = [by[k]["fixed"] for k in ("base", "min300", "min1000", "min2000")]
    trades = [c["trades_per_year"] for c in chain]
    assert trades == sorted(trades, reverse=True)
    assert chain[-1]["cost_drag"] < chain[0]["cost_drag"]
    assert chain[-1]["drift"] > chain[0]["drift"]
