import math

import pytest

from energy_rv.pricing import (
    american_futures_option_price,
    black76_price,
    implied_volatility,
)


@pytest.mark.parametrize("kind", ["C", "P"])
def test_european_tree_converges_to_black76(kind: str) -> None:
    args = dict(futures=72.0, strike=70.0, time=75 / 365, rate=0.04, volatility=0.38, kind=kind)
    tree = american_futures_option_price(**args, steps=1200, allow_early_exercise=False)
    black = black76_price(**args)
    assert tree == pytest.approx(black, abs=3e-3)


@pytest.mark.parametrize("kind", ["C", "P"])
def test_american_is_not_worth_less_than_european(kind: str) -> None:
    args = dict(futures=3.1, strike=3.5, time=90 / 365, rate=0.05, volatility=0.65, kind=kind)
    american = american_futures_option_price(**args, steps=400)
    european = american_futures_option_price(**args, steps=400, allow_early_exercise=False)
    assert american + 1e-12 >= european


def test_price_increases_with_volatility() -> None:
    low = american_futures_option_price(70, 70, 60 / 365, 0.04, 0.20, "C", steps=300)
    high = american_futures_option_price(70, 70, 60 / 365, 0.04, 0.50, "C", steps=300)
    assert high > low


def test_implied_volatility_round_trip() -> None:
    target = 0.47
    price = american_futures_option_price(3.25, 3.0, 48 / 365, 0.04, target, "P", steps=240)
    result = implied_volatility(price, 3.25, 3.0, 48 / 365, 0.04, "P", steps=240)
    assert math.isfinite(result)
    assert result == pytest.approx(target, abs=2e-5)
