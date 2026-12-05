"""测试一律不联网：第二来源和买卖报价的取数都换成会报错的假函数。要测的测试自己传假数据。"""

import pytest

from quant import costs, quality


@pytest.fixture(autouse=True)
def no_second_source(monkeypatch: pytest.MonkeyPatch) -> None:
    def offline(ticker: str, start: object, end: object) -> dict[str, float]:
        raise OSError("测试里不联网")

    monkeypatch.setattr(quality, "fetch_second", offline)

    def no_quote(ticker: str) -> dict | None:
        raise OSError("测试里不联网")

    monkeypatch.setattr(costs, "fetch_quote", no_quote)
