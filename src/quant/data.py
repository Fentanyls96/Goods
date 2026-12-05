"""取数：从 Yahoo 拉日线，按标的存成 Parquet。

每只标的一个文件 data/daily/<ticker>.parquet，列：open, high, low, close, adj_close, volume。
adj_close 是含分红再投资的复权价，回测用它算收益。
"""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant.sessions import last_finished_session

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "daily"
CONFIG = ROOT / "config" / "universe.toml"

COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
# 同一天的价格两次下载应该一样。分红会让之前的复权价整体变动至少万分之零点几，远大于这个容差。
OVERLAP_RTOL = 1e-5


@dataclass(frozen=True)
class Universe:
    name: str
    description: str
    # 标的 -> 资产类别
    asset_class: dict[str, str]
    # 标的 -> 风险预算权重，合计为 1（所有标的都可交易时的值）
    risk_weight: dict[str, float]
    # 资产类别 -> 类别风险预算，合计为 1
    class_weight: dict[str, float]

    @property
    def tickers(self) -> list[str]:
        return list(self.asset_class)


def load_universe(name: str, config: Path = CONFIG) -> Universe:
    raw = tomllib.loads(config.read_text(encoding="utf-8"))
    if name not in raw:
        raise KeyError(f"标的池 {name!r} 不在 {config} 里，可选：{sorted(raw)}")
    spec = raw[name]
    classes: dict[str, dict] = {}
    if "inherits" in spec:
        classes.update(raw[spec["inherits"]]["classes"])
    classes.update(spec.get("classes", {}))

    # 类别权重：写了 class_weight 的按写的来，其余类别平分剩下的部分。
    fixed = {c: v["class_weight"] for c, v in classes.items() if "class_weight" in v}
    free = [c for c in classes if c not in fixed]
    remaining = 1.0 - sum(fixed.values())
    if remaining < 0 or (free and remaining <= 0):
        raise ValueError("class_weight 合计超过 1")
    class_weight = dict(fixed)
    for c in free:
        class_weight[c] = remaining / len(free)

    asset_class: dict[str, str] = {}
    risk_weight: dict[str, float] = {}
    for c, v in classes.items():
        tickers = v["tickers"]
        for t in tickers:
            asset_class[t] = c
            risk_weight[t] = class_weight[c] / len(tickers)
    return Universe(
        name, spec.get("description", ""), asset_class, risk_weight, class_weight
    )


def load_risk_free(calendar: pd.DatetimeIndex, data_dir: Path = DATA_DIR) -> pd.Series:
    """无风险日收益：13 周美国国债收益率（Yahoo 的 ^IRX，年化百分数）除以 252。"""
    path = data_dir / "^IRX.parquet"
    if not path.exists():
        raise FileNotFoundError(f"缺 {path}，先运行 quant download")
    irx = pd.read_parquet(path)["close"]
    annual = (
        irx.reindex(irx.index.union(calendar)).ffill().reindex(calendar).fillna(0.0)
        / 100.0
    )
    return annual / 252.0


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    """先写临时文件再改名，中途出错不会留下半个文件。"""
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp)
    tmp.replace(path)


def fetch(ticker: str, start: str) -> pd.DataFrame:
    """从 Yahoo 拉一只标的从 start 起的日线，整理成落盘的格式。"""
    import yfinance as yf

    df = yf.download(
        ticker, start=start, auto_adjust=False, progress=False, multi_level_index=False
    )
    if df is None or df.empty:
        raise RuntimeError(f"{ticker} 没拉到数据")
    df = df.rename(columns={c: c.lower().replace(" ", "_") for c in df.columns})
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    df.index.name = "date"
    df = df[COLUMNS].dropna(subset=["adj_close"]).sort_index()
    return df[~df.index.duplicated(keep="last")]


def download(
    tickers: list[str],
    start: str = "2000-01-01",
    data_dir: Path = DATA_DIR,
    through: pd.Timestamp | None = None,
) -> dict[str, int]:
    """拉日线并落盘，返回每只标的的行数。

    through 之后的行不存：盘中拉数据时 Yahoo 会给一根没走完的当日线，存下来会被当成收盘价用。
    不传 through 时取最近一个已收盘的交易日。
    """
    if through is None:
        through = pd.Timestamp(last_finished_session())
    data_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, int] = {}
    for t in tickers:
        df = fetch(t, start)
        df = df[df.index <= through]
        _write_parquet(df, data_dir / f"{t}.parquet")
        rows[t] = len(df)
    return rows


def update(
    tickers: list[str],
    through: pd.Timestamp,
    data_dir: Path = DATA_DIR,
    fetcher: Callable[[str, str], pd.DataFrame] = fetch,
) -> dict[str, str]:
    """增量更新：只补本地最后一天之后、through（含）之前的日线。返回每只标的做了什么。

    复权价会在分红后整段改写。所以每次多拉几天和本地重叠的部分来比：
    重叠部分一致就只追加新的几天；不一致就把这只标的整段重拉，不把两种口径接在一起。
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, str] = {}
    for t in tickers:
        path = data_dir / f"{t}.parquet"
        if not path.exists():
            df = fetcher(t, "2000-01-01")
            df = df[df.index <= through]
            _write_parquet(df, path)
            done[t] = f"本地没有，新拉 {len(df)} 天"
            continue

        stored = pd.read_parquet(path)
        old = stored[stored.index <= through]
        if len(old) and old.index[-1] == through:
            if len(old) < len(stored):
                _write_parquet(old, path)
            done[t] = "已是最新"
            continue

        new = fetcher(t, str((old.index[-1] - pd.Timedelta(days=10)).date()))
        new = new[new.index <= through]
        overlap = old.index.intersection(new.index)
        cols = ["close", "adj_close"]
        same = len(overlap) > 0 and np.allclose(
            old.loc[overlap, cols].to_numpy(),
            new.loc[overlap, cols].to_numpy(),
            rtol=OVERLAP_RTOL,
            atol=0.0,
        )
        if same:
            added = new[new.index > old.index[-1]]
            if len(added) or len(old) < len(stored):
                _write_parquet(pd.concat([old, added]), path)
            done[t] = f"补 {len(added)} 天" if len(added) else "Yahoo 还没有新数据"
        else:
            df = fetcher(t, str(old.index[0].date()))
            df = df[df.index <= through]
            _write_parquet(df, path)
            done[t] = f"历史价格有改动（多半是分红后复权），整段重拉 {len(df)} 天"
    return done


def load_prices(
    tickers: list[str], data_dir: Path = DATA_DIR, column: str = "adj_close"
) -> pd.DataFrame:
    """读复权收盘价（或 column 指定的另一列），返回 日期 x 标的 的表，按纽交所交易日对齐。

    交易日历取“至少有一只 ETF 有成交的日子”。BTC-USD 周末也有报价，
    周末的涨跌并进下一个交易日，不单独成行。
    """
    series: dict[str, pd.Series] = {}
    for t in tickers:
        path = data_dir / f"{t}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"缺 {path}，先运行 quant download")
        series[t] = pd.read_parquet(path)[column]

    exchange_traded = [t for t in tickers if not t.endswith("-USD")]
    if not exchange_traded:
        raise ValueError("标的池里至少要有一只交易所上市的 ETF 来确定交易日历")
    calendar = pd.DatetimeIndex(
        sorted(set().union(*[series[t].index for t in exchange_traded]))
    )

    prices = pd.DataFrame(index=calendar, columns=tickers, dtype=float)
    for t, s in series.items():
        # 对齐到日历：只向前填（用当天或之前最近一次报价），上市前保持空值。
        prices[t] = s.reindex(s.index.union(calendar)).ffill().reindex(calendar)
        prices.loc[prices.index < s.index[0], t] = float("nan")
    return prices
