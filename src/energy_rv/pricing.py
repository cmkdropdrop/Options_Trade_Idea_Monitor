from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from .models import Greeks, OptionKind


def _validate_inputs(futures: float, strike: float, time: float, volatility: float) -> None:
    if futures <= 0 or strike <= 0:
        raise ValueError("The lognormal model requires positive futures and strike prices")
    if time < 0:
        raise ValueError("time must be non-negative")
    if volatility < 0:
        raise ValueError("volatility must be non-negative")


def intrinsic_value(futures: float, strike: float, kind: OptionKind) -> float:
    sign = 1.0 if kind == "C" else -1.0
    return max(sign * (futures - strike), 0.0)


def black76_price(
    futures: float,
    strike: float,
    time: float,
    rate: float,
    volatility: float,
    kind: OptionKind,
) -> float:
    _validate_inputs(futures, strike, time, volatility)
    if time == 0 or volatility == 0:
        return math.exp(-rate * time) * intrinsic_value(futures, strike, kind)
    sqrt_t = math.sqrt(time)
    d1 = (math.log(futures / strike) + 0.5 * volatility**2 * time) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t
    discount = math.exp(-rate * time)
    if kind == "C":
        return discount * (futures * norm.cdf(d1) - strike * norm.cdf(d2))
    return discount * (strike * norm.cdf(-d2) - futures * norm.cdf(-d1))


def black76_delta(
    futures: float,
    strike: float,
    time: float,
    rate: float,
    volatility: float,
    kind: OptionKind,
) -> float:
    _validate_inputs(futures, strike, time, volatility)
    if time == 0 or volatility == 0:
        if kind == "C":
            return float(futures > strike)
        return -float(futures < strike)
    d1 = (math.log(futures / strike) + 0.5 * volatility**2 * time) / (volatility * math.sqrt(time))
    discount = math.exp(-rate * time)
    return discount * norm.cdf(d1) if kind == "C" else -discount * norm.cdf(-d1)


def american_futures_option_price(
    futures: float,
    strike: float,
    time: float,
    rate: float,
    volatility: float,
    kind: OptionKind,
    *,
    steps: int = 120,
    allow_early_exercise: bool = True,
) -> float:
    """CRR tree for an option on a futures contract.

    Futures are martingales under the pricing measure, hence the one-step
    probability is ``(1-d)/(u-d)``. Continuation values are discounted and,
    for American exercise, compared with intrinsic value at every node.
    """

    _validate_inputs(futures, strike, time, volatility)
    if steps < 1:
        raise ValueError("steps must be positive")
    if time == 0 or volatility == 0:
        value = intrinsic_value(futures, strike, kind)
        return value if allow_early_exercise else math.exp(-rate * time) * value

    dt = time / steps
    up = math.exp(volatility * math.sqrt(dt))
    down = 1.0 / up
    probability = (1.0 - down) / (up - down)
    if not 0.0 < probability < 1.0:
        raise ValueError("Tree probability is outside (0, 1)")
    discount = math.exp(-rate * dt)
    sign = 1.0 if kind == "C" else -1.0

    j = np.arange(steps + 1, dtype=float)
    terminal_futures = futures * np.power(up, j) * np.power(down, steps - j)
    values = np.maximum(sign * (terminal_futures - strike), 0.0)

    for level in range(steps - 1, -1, -1):
        values = discount * (probability * values[1:] + (1.0 - probability) * values[:-1])
        if allow_early_exercise:
            j = np.arange(level + 1, dtype=float)
            node_futures = futures * np.power(up, j) * np.power(down, level - j)
            exercise = np.maximum(sign * (node_futures - strike), 0.0)
            values = np.maximum(values, exercise)
    return float(values[0])


def implied_volatility(
    price: float,
    futures: float,
    strike: float,
    time: float,
    rate: float,
    kind: OptionKind,
    *,
    american: bool = True,
    steps: int = 120,
    lower: float = 0.005,
    upper: float = 4.0,
) -> float:
    if price < 0 or not np.isfinite(price):
        return math.nan
    if time <= 0 or futures <= 0 or strike <= 0:
        return math.nan
    lower_bound = (
        intrinsic_value(futures, strike, kind)
        if american
        else math.exp(-rate * time) * intrinsic_value(futures, strike, kind)
    )
    if price < lower_bound - 1e-9:
        return math.nan

    def objective(volatility: float) -> float:
        if american:
            model = american_futures_option_price(
                futures, strike, time, rate, volatility, kind, steps=steps
            )
        else:
            model = black76_price(futures, strike, time, rate, volatility, kind)
        return model - price

    lo_value = objective(lower)
    hi_value = objective(upper)
    if abs(lo_value) < 1e-10:
        return lower
    if lo_value * hi_value > 0:
        return math.nan
    return float(brentq(objective, lower, upper, xtol=1e-8, rtol=1e-8, maxiter=100))


def numerical_greeks(
    futures: float,
    strike: float,
    time: float,
    rate: float,
    volatility: float,
    kind: OptionKind,
    *,
    steps: int = 120,
) -> Greeks:
    """Stable finite-difference Greeks per one price unit and one vol point."""

    def price_fn(futures_value: float, time_value: float, volatility_value: float) -> float:
        return american_futures_option_price(
            futures_value,
            strike,
            max(time_value, 0.0),
            rate,
            max(volatility_value, 1e-6),
            kind,
            steps=steps,
        )

    price = price_fn(futures, time, volatility)
    d_f = max(abs(futures) * 1e-3, 1e-4)
    d_v = 5e-4
    d_t = min(1.0 / 365.0, max(time / 20.0, 1e-6))

    p_f_up = price_fn(futures + d_f, time, volatility)
    p_f_dn = price_fn(max(futures - d_f, 1e-8), time, volatility)
    delta = (p_f_up - p_f_dn) / (2.0 * d_f)
    gamma = (p_f_up - 2.0 * price + p_f_dn) / (d_f**2)

    p_v_up = price_fn(futures, time, volatility + d_v)
    p_v_dn = price_fn(futures, time, max(volatility - d_v, 1e-6))
    vega = (p_v_up - p_v_dn) / (2.0 * d_v) / 100.0
    volga = (p_v_up - 2.0 * price + p_v_dn) / (d_v**2) / 10000.0

    p_t_down = price_fn(futures, max(time - d_t, 0.0), volatility)
    theta = (p_t_down - price) / (d_t * 365.0)

    delta_v_up = (
        price_fn(futures + d_f, time, volatility + d_v)
        - price_fn(max(futures - d_f, 1e-8), time, volatility + d_v)
    ) / (2.0 * d_f)
    delta_v_dn = (
        price_fn(futures + d_f, time, max(volatility - d_v, 1e-6))
        - price_fn(max(futures - d_f, 1e-8), time, max(volatility - d_v, 1e-6))
    ) / (2.0 * d_f)
    vanna = (delta_v_up - delta_v_dn) / (2.0 * d_v) / 100.0
    return Greeks(
        price=price, delta=delta, gamma=gamma, vega=vega, theta=theta, vanna=vanna, volga=volga
    )


@dataclass(frozen=True)
class Scenario:
    futures_return: float = 0.0
    volatility_shift: float = 0.0
    days_forward: int = 0


def scenario_price(
    futures: float,
    strike: float,
    time: float,
    rate: float,
    volatility: float,
    kind: OptionKind,
    scenario: Scenario,
    *,
    steps: int = 120,
) -> float:
    shocked_futures = futures * (1.0 + scenario.futures_return)
    shocked_vol = max(volatility + scenario.volatility_shift, 1e-4)
    shocked_time = max(time - scenario.days_forward / 365.0, 0.0)
    return american_futures_option_price(
        shocked_futures, strike, shocked_time, rate, shocked_vol, kind, steps=steps
    )
