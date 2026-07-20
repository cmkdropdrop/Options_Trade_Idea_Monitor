from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import databento as db
import numpy as np
import pandas as pd

from .config import MonitorConfig
from .data import STAT_SETTLEMENT
from .forecast import _business_staleness, _expected_latest_session
from .presentation import rank_current_decisions, target_playbook
from .pricing import Scenario, implied_volatility, numerical_greeks, scenario_price
from .publication import build_public_worked_case_payload
from .signals import parse_feature, value_columns

LOGGER = logging.getLogger(__name__)


def settlement_signal_available_at(
    config: MonitorConfig, analysis_date: str | pd.Timestamp
) -> pd.Timestamp | None:
    """Return when every settlement input for a surface date was actually received."""
    date_key = pd.Timestamp(analysis_date).date().isoformat()
    paths = (
        config.paths.raw / "statistics" / "options" / f"{date_key}.parquet",
        config.paths.raw / "statistics" / "underlyings" / f"{date_key}.parquet",
    )
    timestamps: list[pd.Timestamp] = []
    for path in paths:
        if not path.exists():
            return None
        frame = pd.read_parquet(path)
        required = {"stat_type", "ts_ref", "ts_recv"}
        if not required.issubset(frame.columns):
            return None
        reference = pd.to_datetime(frame["ts_ref"], utc=True, errors="coerce")
        rows = frame[
            frame["stat_type"].eq(STAT_SETTLEMENT)
            & reference.dt.date.eq(pd.Timestamp(date_key).date())
        ]
        received = pd.to_datetime(rows["ts_recv"], utc=True, errors="coerce").dropna()
        if received.empty:
            return None
        timestamps.append(pd.Timestamp(received.max()))
    return max(timestamps) if timestamps else None


def _timing_rejection(
    available_at: pd.Timestamp | None, quote_window_end: pd.Timestamp
) -> str | None:
    if available_at is None:
        return "cannot verify when the settlement signal became available"
    # A quote must be observed strictly after the signal is knowable.  Equality
    # leaves no post-signal observation inside the bounded window.
    if available_at >= quote_window_end:
        return (
            f"point-in-time gate: signal available {available_at.isoformat()} at or after "
            f"BBO window ended {quote_window_end.isoformat()}"
        )
    return None


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def _json_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_ready(payload), indent=2, default=str, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _json_ready(value: Any) -> Any:
    """Convert numpy/pandas scalars and non-finite values to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _risk_not_evaluated(reason: str) -> dict[str, Any]:
    return {
        "evaluation_status": "NOT_EVALUATED",
        "reason": reason,
        "costs": "NOT_EVALUATED",
        "net_greeks": "NOT_EVALUATED",
        "net_greeks_by_asset": "NOT_EVALUATED",
        "futures_hedges": "NOT_EVALUATED",
        "scenario_value_changes": "NOT_EVALUATED",
        "limits": "NOT_EVALUATED",
    }


def _not_evaluated(reason: str) -> dict[str, str]:
    return {"evaluation_status": "NOT_EVALUATED", "reason": reason}


def _finite_or_not_evaluated(value: Any) -> float | str:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return "NOT_EVALUATED"
    return result if math.isfinite(result) else "NOT_EVALUATED"


def _assessment_status(rejection_reasons: list[str]) -> str:
    """Return a research-review state, never an order instruction."""
    return "NO_TRADE" if rejection_reasons else "REVIEW_CANDIDATE"


def _research_hypothesis(feature: str, score: float) -> str:
    relative_state = "rich / unusually high" if score > 0 else "cheap / unusually low"
    direction = "short" if score > 0 else "long"
    return (
        f"{feature} is {relative_state} versus its rolling factor context. Investigate a "
        f"defined-risk {direction}-feature relative-value expression only if chronology, "
        "listed-strike, quote, cost, Greek and scenario gates all pass."
    )


def choose_benchmark(
    feature: str,
    feature_matrix: pd.DataFrame,
    as_of: pd.Timestamp,
    window: int,
) -> tuple[str, float, float]:
    asset, metric, _ = parse_feature(feature)
    candidates = [
        column
        for column in value_columns(feature_matrix)
        if column != feature and parse_feature(column)[1] == metric
    ]
    history = feature_matrix[pd.to_datetime(feature_matrix["analysis_date"]).le(as_of)].tail(
        window + 1
    )
    changes = history[[feature, *candidates]].apply(pd.to_numeric, errors="coerce").diff().dropna()
    if changes.empty or not candidates:
        raise ValueError(f"No benchmark history for {feature}")
    scored: list[tuple[float, int, str, float]] = []
    target = changes[feature]
    for candidate in candidates:
        paired = pd.concat([target, changes[candidate]], axis=1).dropna()
        if len(paired) < max(12, window // 3) or paired.iloc[:, 1].var() <= 1e-12:
            continue
        correlation = float(paired.corr().iloc[0, 1])
        beta = float(paired.cov().iloc[0, 1] / paired.iloc[:, 1].var())
        other_asset = int(parse_feature(candidate)[0] != asset)
        scored.append((abs(correlation), other_asset, candidate, beta))
    if not scored:
        raise ValueError(f"No sufficiently populated benchmark for {feature}")
    # Correlation drives the choice; the second key favors a cross-commodity
    # hedge in a near-tie without forcing an economically weak relationship.
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    correlation, _, candidate, beta = scored[0]
    return candidate, beta, correlation


def _model_delta(row: pd.Series) -> float:
    if np.isfinite(row.get("venue_delta", math.nan)):
        value = float(row["venue_delta"])
        return value / 100.0 if abs(value) > 2 else value
    from .pricing import black76_delta

    return black76_delta(
        float(row["futures_price"]),
        float(row["strike_price"]),
        float(row["time_years"]),
        float(row["rate"]),
        float(row["implied_vol"]),
        str(row["instrument_class"]),
    )


def _nearest_expiry(chain: pd.DataFrame, asset: str, tenor: int) -> pd.DataFrame:
    product = chain[chain["asset"].eq(asset)].copy()
    if product.empty:
        raise ValueError(f"No chain for {asset}")
    expiry_dtes = product.groupby("expiration")["dte"].median()
    expiration = (expiry_dtes - tenor).abs().idxmin()
    return product[product["expiration"].eq(expiration)].copy()


_DEEP_TAIL_FEATURE = re.compile(
    r"^(?P<asset>[A-Za-z0-9]+)_deep_tail_(?P<threshold>80|90)_share"
    r"(?:_repricing)?_(?P<tenor>\d+)$"
)


def _listed_leg(
    row: pd.Series,
    *,
    feature: str,
    asset: str,
    metric: str,
    tenor: int,
    coefficient: int,
    component: str = "feature",
    feature_definition_coefficient: float | None = None,
) -> dict[str, Any]:
    leg = {
        "feature": feature,
        "asset": asset,
        "metric": metric,
        "tenor_dte": tenor,
        "instrument_id": int(row["instrument_id"]),
        "raw_symbol": str(row["raw_symbol"]),
        "underlying": str(row["underlying"]),
        "instrument_class": str(row["instrument_class"]),
        "strike_price": float(row["strike_price"]),
        "expiration": pd.Timestamp(row["expiration"]),
        "activation": pd.Timestamp(row["activation"]),
        "snapshot_date": pd.Timestamp(row["snapshot_date"]),
        "futures_price": float(row["futures_price"]),
        "selection_futures_price": float(row["futures_price"]),
        "time_years": float(row["time_years"]),
        "rate": float(row["rate"]),
        "settlement": float(row["settlement"]),
        "implied_vol": float(row["implied_vol"]),
        "unit_coefficient": int(coefficient),
        "structure_component": component,
        "contract_size": float(row["unit_of_measure_qty"]),
        "currency": str(row["currency"]),
        "cfi": str(row["cfi"]),
        "min_price_increment": float(row["min_price_increment"]),
        "min_price_increment_amount": float(row["min_price_increment_amount"]),
    }
    if feature_definition_coefficient is not None:
        leg["feature_definition_coefficient"] = float(feature_definition_coefficient)
    return leg


def select_deep_tail_share_structure(
    chain: pd.DataFrame,
    *,
    asset: str,
    tenor: int,
    threshold: float,
) -> list[dict[str, Any]]:
    """Map a tail-variance *share* to a bounded listed proxy.

    The research target is ``N / D``: integrated OTM-put variance below the
    threshold divided by the complete observed OTM variance strip.  It is not
    the IV of one put.  The listed package therefore combines a put-heavy wing
    with a short body straddle.  A far call caps the short ATM-call tail.  This
    is a practical proxy, not an exact replication of either strip integral.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("Deep-tail threshold must be between zero and one")
    expiry = _nearest_expiry(chain, asset, tenor)
    expiry = expiry[
        expiry["implied_vol"].notna()
        & expiry["settlement"].notna()
        & expiry["strike_price"].gt(0)
    ].copy()
    if expiry.empty:
        raise ValueError(f"No priced options for {asset} deep-tail {threshold:.0%} {tenor}D")
    calls = expiry[expiry["instrument_class"].eq("C")].copy()
    puts = expiry[expiry["instrument_class"].eq("P")].copy()
    if calls.empty or puts.empty:
        raise ValueError("Deep-tail proxy requires both calls and puts")

    futures = float(expiry["futures_price"].median())
    shared_strikes = sorted(set(calls["strike_price"]).intersection(puts["strike_price"]))
    if not shared_strikes:
        raise ValueError("Deep-tail proxy has no shared ATM strike")
    atm_strike = min(shared_strikes, key=lambda strike: abs(math.log(float(strike) / futures)))
    tail = puts[puts["strike_price"].le(threshold * futures)].copy()
    if tail.empty:
        raise ValueError(
            f"No listed put at or below {threshold:.0%} of the forward for the selected expiry"
        )
    tail_put = tail.iloc[(tail["strike_price"] - threshold * futures).abs().argmin()]
    atm_put = puts[puts["strike_price"].eq(atm_strike)].iloc[0]
    atm_call = calls[calls["strike_price"].eq(atm_strike)].iloc[0]
    symmetric_ratio = 1.0 / threshold
    cap_call = calls.iloc[
        (np.log(calls["strike_price"] / futures) - math.log(symmetric_ratio)).abs().argmin()
    ]
    if float(cap_call["strike_price"]) <= atm_strike:
        raise ValueError("No upside call is available to cap the body-call risk")

    feature = f"{asset}_deep_tail_{int(round(threshold * 100))}_share_repricing_{tenor}"
    metric = f"deep_tail_{int(round(threshold * 100))}_share_repricing"
    definitions = (
        (tail_put, 2, "tail_numerator_proxy"),
        (atm_put, -1, "total_strip_body_proxy"),
        (atm_call, -1, "total_strip_body_proxy"),
        (cap_call, 1, "upside_risk_cap"),
    )
    rows = [
        _listed_leg(
            row,
            feature=feature,
            asset=asset,
            metric=metric,
            tenor=tenor,
            coefficient=coefficient,
            component=component,
        )
        for row, coefficient, component in definitions
    ]
    for row in rows:
        row["tail_threshold_ratio"] = threshold
        row["strike_to_selection_forward"] = row["strike_price"] / futures
        row["replication_status"] = "BOUNDED_LISTED_PROXY_NOT_EXACT_STRIP_REPLICATION"
    return rows


def select_structure(chain: pd.DataFrame, feature: str) -> list[dict[str, Any]]:
    deep_tail = _DEEP_TAIL_FEATURE.fullmatch(str(feature))
    if deep_tail:
        return select_deep_tail_share_structure(
            chain,
            asset=deep_tail.group("asset"),
            tenor=int(deep_tail.group("tenor")),
            threshold=int(deep_tail.group("threshold")) / 100.0,
        )
    asset, metric, tenor = parse_feature(feature)
    expiry = _nearest_expiry(chain, asset, tenor)
    expiry = expiry[
        expiry["implied_vol"].notna() & expiry["settlement"].notna() & expiry["strike_price"].gt(0)
    ].copy()
    if expiry.empty:
        raise ValueError(f"No priced options for {feature}")
    expiry["model_delta"] = expiry.apply(_model_delta, axis=1)
    calls = expiry[expiry["instrument_class"].eq("C")].copy()
    puts = expiry[expiry["instrument_class"].eq("P")].copy()
    if calls.empty or puts.empty:
        raise ValueError(f"Incomplete call/put chain for {feature}")

    shared_strikes = sorted(set(calls["strike_price"]).intersection(puts["strike_price"]))
    if not shared_strikes:
        raise ValueError(f"No shared ATM strike for {feature}")
    futures = float(expiry["futures_price"].median())
    atm_strike = min(shared_strikes, key=lambda strike: abs(math.log(float(strike) / futures)))
    atm_call = calls[calls["strike_price"].eq(atm_strike)].iloc[0]
    atm_put = puts[puts["strike_price"].eq(atm_strike)].iloc[0]
    call25 = calls.iloc[(calls["model_delta"].abs() - 0.25).abs().argmin()]
    put25 = puts.iloc[(puts["model_delta"].abs() - 0.25).abs().argmin()]

    if metric == "atm_iv":
        definitions = [(atm_call, 1), (atm_put, 1)]
    elif metric == "downside_skew":
        # The monitored node is put25 IV minus ATM IV (not a 25-delta risk
        # reversal). Two put-wing units versus one ATM call and put preserve
        # that exact economic definition while using integer leg ratios.
        definitions = [(put25, 2), (atm_call, -1), (atm_put, -1)]
    elif metric == "butterfly":
        # The monitored feature is the conventional 25-delta butterfly
        #
        #   F = 0.5 * (put25 IV + call25 IV) - ATM IV.
        #
        # ATM is represented by the average of the listed ATM put and call, so
        # its feature-space weights are [+0.5, +0.5, -0.5, -0.5].  Listed
        # contracts require integer quantities: [+1, +1, -1, -1] is therefore
        # a two-feature-unit execution package, not the definition of one fly
        # vol point.  Persist both sets of coefficients to keep sizing and
        # scenario units auditable.
        definitions = [(put25, 1), (call25, 1), (atm_put, -1), (atm_call, -1)]
    else:
        raise ValueError(f"Unsupported feature metric {metric}")
    rows = [
        _listed_leg(
            row,
            feature=feature,
            asset=asset,
            metric=metric,
            tenor=tenor,
            coefficient=coefficient,
            feature_definition_coefficient=(
                0.5 * coefficient if metric == "butterfly" else None
            ),
        )
        for row, coefficient in definitions
    ]
    if metric == "butterfly":
        for row in rows:
            row["listed_package_feature_units"] = 2.0
            row["feature_definition"] = (
                "F=0.5*(put25_iv+call25_iv)-0.5*(atm_put_iv+atm_call_iv)"
            )
    return rows


def _contract_gate_reasons(
    legs: list[dict[str, Any]],
    analysis_date: pd.Timestamp,
    config: MonitorConfig,
) -> list[str]:
    """Validate listed-contract identity and locally observed conventions."""
    reasons: list[str] = []
    seen: set[int] = set()
    as_of = pd.Timestamp(analysis_date)
    if as_of.tzinfo is None:
        as_of = as_of.tz_localize("UTC")
    else:
        as_of = as_of.tz_convert("UTC")
    for leg in legs:
        instrument_id = int(leg["instrument_id"])
        if instrument_id in seen:
            reasons.append(f"duplicate listed instrument {instrument_id}")
        seen.add(instrument_id)
        activation = pd.Timestamp(leg["activation"])
        expiration = pd.Timestamp(leg["expiration"])
        snapshot_date = pd.Timestamp(leg["snapshot_date"])
        for name, value in (
            ("activation", activation),
            ("expiration", expiration),
            ("snapshot_date", snapshot_date),
        ):
            if value.tzinfo is None:
                value = value.tz_localize("UTC")
            else:
                value = value.tz_convert("UTC")
            if name == "activation" and value > as_of:
                reasons.append(f"{leg['raw_symbol']} was not active at assessment time")
            elif name == "expiration" and value <= as_of:
                reasons.append(f"{leg['raw_symbol']} was expired at assessment time")
            elif name == "snapshot_date" and value > as_of:
                reasons.append(f"{leg['raw_symbol']} came from a future definition snapshot")
        product = config.products[str(leg["asset"])]
        if str(leg.get("currency")) != "USD":
            reasons.append(f"unsupported currency for {leg['raw_symbol']}")
        if not str(leg.get("cfi", "")).startswith(("OCA", "OPA")):
            reasons.append(f"American exercise convention not verified for {leg['raw_symbol']}")
        if not math.isclose(
            float(leg.get("contract_size", math.nan)),
            float(product["contract_size"]),
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            reasons.append(f"contract multiplier mismatch for {leg['raw_symbol']}")
        if float(leg.get("min_price_increment", 0.0)) <= 0:
            reasons.append(f"invalid tick size for {leg['raw_symbol']}")
        if float(leg.get("min_price_increment_amount", 0.0)) <= 0:
            reasons.append(f"invalid tick value for {leg['raw_symbol']}")
    return sorted(set(reasons))


def _quote_snapshot(
    frame: pd.DataFrame,
    window_end: pd.Timestamp,
    signal_available_at: pd.Timestamp,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    work = frame.reset_index().rename(columns={frame.index.name or "index": "snapshot_time"})
    work["snapshot_time"] = pd.to_datetime(work["snapshot_time"], utc=True)
    work = work[
        work["snapshot_time"].gt(signal_available_at)
        & work["snapshot_time"].le(window_end)
        & work["bid_px_00"].notna()
        & work["ask_px_00"].notna()
        & work["bid_px_00"].gt(0)
        & work["ask_px_00"].gt(work["bid_px_00"])
    ].sort_values(["symbol", "snapshot_time"])
    rows: list[pd.Series] = []
    for _, group in work.groupby("symbol", sort=False):
        changes = (
            group[["bid_px_00", "ask_px_00"]]
            .ne(group[["bid_px_00", "ask_px_00"]].shift())
            .any(axis=1)
        )
        change_times = group.loc[changes, "snapshot_time"]
        latest = group.iloc[-1].copy()
        latest_change = (
            change_times.iloc[-1] if not change_times.empty else group.iloc[0]["snapshot_time"]
        )
        # The first aggregate in a bounded window has unknown prior age. Count
        # it from window start, yielding a conservative lower bound.
        latest["quote_age_minutes"] = max((window_end - latest_change).total_seconds() / 60.0, 0.0)
        latest["quote_snapshot_time"] = latest["snapshot_time"]
        rows.append(latest)
    return pd.DataFrame(rows).reset_index(drop=True)


class TradeCardEngine:
    """Assess feature-ranked trade candidates; never authorize or backtest a strategy."""

    def __init__(self, config: MonitorConfig, *, refresh_bbo: bool = False) -> None:
        self.config = config
        self.refresh_bbo = refresh_bbo
        self.bbo_dir = config.paths.raw / "bbo"
        self.bbo_dir.mkdir(parents=True, exist_ok=True)

    def _download_bbo(self, date_key: str, symbols: list[str]) -> pd.DataFrame:
        safe_key = re.sub(r"[^0-9-]", "", date_key)
        target = self.bbo_dir / f"{safe_key}.parquet"
        requested = sorted(set(symbols))
        cached = pd.DataFrame()
        if target.exists() and not self.refresh_bbo:
            cached = pd.read_parquet(target)
            if set(requested).issubset(set(cached["symbol"].dropna().astype(str))):
                return cached.set_index("snapshot_time")
        if not bool(self.config.data.get("allow_databento_requests", False)):
            missing = sorted(set(requested) - set(cached.get("symbol", pd.Series(dtype=str))))
            raise RuntimeError(
                "Cached BBO data are incomplete and data.allow_databento_requests=false; "
                f"refusing to download {len(missing)} missing symbol(s) for {date_key}."
            )
        if not os.environ.get("DATABENTO_API_KEY", "").strip():
            raise RuntimeError("Set DATABENTO_API_KEY before downloading BBO data")
        date_value = pd.Timestamp(date_key)
        start_clock = self.config.data["bbo_window_start_utc"]
        end_clock = self.config.data["bbo_window_end_utc"]
        start = pd.Timestamp(f"{date_value.date()}T{start_clock}:00Z")
        end = pd.Timestamp(f"{date_value.date()}T{end_clock}:00Z")
        available = set(cached["symbol"].dropna().astype(str)) if not cached.empty else set()
        missing_symbols = requested if self.refresh_bbo else sorted(set(requested) - available)
        store = None
        for attempt in range(1, int(self.config.data.get("request_retries", 3)) + 1):
            try:
                store = db.Historical().timeseries.get_range(
                    dataset=self.config.data["dataset"],
                    schema="bbo-1m",
                    stype_in="raw_symbol",
                    symbols=missing_symbols,
                    start=start.isoformat(),
                    end=end.isoformat(),
                )
                break
            except Exception:
                if attempt >= int(self.config.data.get("request_retries", 3)):
                    raise
                time.sleep(min(2 ** (attempt - 1), 8))
        assert store is not None
        frame = store.to_df()
        if frame.empty:
            return cached.set_index("snapshot_time") if not cached.empty else frame
        output = frame.reset_index().rename(columns={frame.index.name or "index": "snapshot_time"})
        if not cached.empty and not self.refresh_bbo:
            output = pd.concat([cached, output], ignore_index=True)
            output = output.drop_duplicates(["snapshot_time", "symbol"], keep="last")
        _atomic_parquet(output, target)
        return output[output["symbol"].isin(requested)].set_index("snapshot_time")

    def _size_structures(
        self,
        target_rows: list[dict[str, Any]],
        benchmark_rows: list[dict[str, Any]],
        target_direction: int,
        beta: float,
    ) -> list[dict[str, Any]]:
        steps = int(self.config.pricing["tree_steps"])
        for row in [*target_rows, *benchmark_rows]:
            greeks = numerical_greeks(
                row["futures_price"],
                row["strike_price"],
                row["time_years"],
                row["rate"],
                row["implied_vol"],
                row["instrument_class"],
                steps=steps,
            )
            row["greeks"] = asdict(greeks)
            row["dollar_vega_per_contract"] = greeks.vega * row["contract_size"]

        def unit_risk(rows: list[dict[str, Any]]) -> float:
            return sum(
                abs(row["unit_coefficient"] * row["dollar_vega_per_contract"]) for row in rows
            )

        def unit_feature_point_value(rows: list[dict[str, Any]]) -> float:
            """First-order package value for one normal feature vol point.

            Gross option vega remains the work-sample size budget.  The beta
            hedge, however, must be matched in the monitored feature's units.
            For a butterfly, the integer listed package represents two normal
            fly units, and the minimum-norm leg shifts use the persisted
            feature-definition weights rather than the integer quantities.
            """
            weights = [
                float(row.get("feature_definition_coefficient", row["unit_coefficient"]))
                for row in rows
            ]
            denominator = sum(weight**2 for weight in weights)
            if denominator <= 0:
                return 0.0
            return abs(
                sum(
                    float(row["unit_coefficient"])
                    * float(row["dollar_vega_per_contract"])
                    * weight
                    / denominator
                    for row, weight in zip(rows, weights, strict=True)
                )
            )

        target_risk = max(unit_risk(target_rows), 1e-8)
        benchmark_risk = max(unit_risk(benchmark_rows), 1e-8)
        target_feature_point_value = max(unit_feature_point_value(target_rows), 1e-8)
        benchmark_feature_point_value = max(unit_feature_point_value(benchmark_rows), 1e-8)
        target_vega = float(self.config.candidate_assessment["target_dollar_vega"])
        cap = int(self.config.candidate_assessment["max_contracts_per_leg"])
        beta_sign = 1 if beta >= 0 else -1
        benchmark_direction = -target_direction * beta_sign

        def unit_delta(rows: list[dict[str, Any]], direction: int) -> dict[str, float]:
            result: dict[str, float] = {}
            for row in rows:
                value = (
                    row["unit_coefficient"]
                    * direction
                    * row["greeks"]["delta"]
                    * row["contract_size"]
                )
                result[row["asset"]] = result.get(row["asset"], 0.0) + value
            return result

        target_delta = unit_delta(target_rows, target_direction)
        benchmark_delta = unit_delta(benchmark_rows, benchmark_direction)
        best: tuple[float, int, int] | None = None
        for target_lot_candidate in range(1, cap + 1):
            target_risk_value = target_lot_candidate * target_risk
            if not 0.45 * target_vega <= target_risk_value <= 2.0 * target_vega:
                continue
            for benchmark_lot_candidate in range(1, cap + 1):
                desired_benchmark_risk = max(
                    abs(beta) * target_lot_candidate * target_feature_point_value,
                    1e-8,
                )
                benchmark_risk_value = (
                    benchmark_lot_candidate * benchmark_feature_point_value
                )
                vega_target_error = abs(target_risk_value - target_vega) / target_vega
                hedge_ratio_error = (
                    abs(benchmark_risk_value - desired_benchmark_risk) / desired_benchmark_risk
                )
                delta_residual = 0.0
                for asset in set(target_delta) | set(benchmark_delta):
                    delta_units = target_lot_candidate * target_delta.get(
                        asset, 0.0
                    ) + benchmark_lot_candidate * benchmark_delta.get(asset, 0.0)
                    contract_size = float(self.config.products[asset]["contract_size"])
                    futures_equivalent = delta_units / contract_size
                    delta_residual += abs(futures_equivalent - round(futures_equivalent))
                objective = 1.5 * vega_target_error + hedge_ratio_error + 3.0 * delta_residual
                candidate = (objective, target_lot_candidate, benchmark_lot_candidate)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            target_lots = int(np.clip(round(target_vega / target_risk), 1, cap))
            benchmark_lots = int(
                np.clip(
                    round(
                        abs(beta)
                        * target_lots
                        * target_feature_point_value
                        / benchmark_feature_point_value
                    ),
                    1,
                    cap,
                )
            )
        else:
            _, target_lots, benchmark_lots = best
        sized: list[dict[str, Any]] = []
        for role, rows, direction, lots in (
            ("target", target_rows, target_direction, target_lots),
            ("benchmark", benchmark_rows, benchmark_direction, benchmark_lots),
        ):
            for row in rows:
                value = row.copy()
                signed_units = int(value["unit_coefficient"] * direction * lots)
                value.update(
                    {
                        "role": role,
                        "feature_direction": direction,
                        "side": 1 if signed_units > 0 else -1,
                        "quantity": abs(signed_units),
                        "unit_structure_gross_option_vega_usd_per_vol_point": (
                            target_risk if role == "target" else benchmark_risk
                        ),
                        "unit_structure_normal_feature_value_usd_per_vol_point": (
                            target_feature_point_value
                            if role == "target"
                            else benchmark_feature_point_value
                        ),
                    }
                )
                sized.append(value)
        return sized

    def _attach_quotes_and_risk(
        self,
        legs: list[dict[str, Any]],
        quotes: pd.DataFrame,
        window_end: pd.Timestamp,
        signal_available_at: pd.Timestamp,
        *,
        enforce_size: bool = True,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        snapshot = _quote_snapshot(quotes, window_end, signal_available_at)
        quote_map = snapshot.set_index("symbol").to_dict("index") if not snapshot.empty else {}
        reasons: list[str] = []
        steps = int(self.config.pricing["tree_steps"])
        max_age = float(self.config.candidate_assessment["quote_max_age_minutes"])
        limit_profile = self.config.candidate_assessment.get("candidate_risk_limits") or {}
        width_limit = limit_profile.get("max_bid_ask_width_ticks")
        for leg in legs:
            quote = quote_map.get(leg["raw_symbol"])
            if quote is None:
                reasons.append(f"missing BBO for {leg['raw_symbol']}")
                continue
            underlying_quote = quote_map.get(leg["underlying"])
            if underlying_quote is None:
                reasons.append(
                    f"missing contemporaneous futures BBO for {leg['underlying']} "
                    f"({leg['raw_symbol']})"
                )
                continue
            bid = float(quote["bid_px_00"])
            ask = float(quote["ask_px_00"])
            mid = 0.5 * (bid + ask)
            age = float(quote["quote_age_minutes"])
            touch_size = float(quote["ask_sz_00"] if leg["side"] > 0 else quote["bid_sz_00"])
            if age > max_age:
                reasons.append(f"stale BBO ({age:.0f}m) for {leg['raw_symbol']}")
            if not np.isfinite(touch_size) or touch_size <= 0:
                reasons.append(f"invalid displayed touch size for {leg['raw_symbol']}")
            elif enforce_size and float(leg["quantity"]) > touch_size:
                reasons.append(
                    f"quantity {leg['quantity']} exceeds displayed quote-touch size "
                    f"{touch_size:g} for {leg['raw_symbol']}"
                )
            tick = float(leg.get("min_price_increment", math.nan))
            if width_limit is None:
                reasons.append("maximum bid/ask width is not configured")
            elif not np.isfinite(tick) or tick <= 0:
                reasons.append(f"invalid tick size for {leg['raw_symbol']}")
            elif (ask - bid) / tick > float(width_limit):
                reasons.append(
                    f"bid/ask width {(ask - bid) / tick:.1f} ticks exceeds "
                    f"{float(width_limit):.1f} for {leg['raw_symbol']}"
                )
            futures_bid = float(underlying_quote["bid_px_00"])
            futures_ask = float(underlying_quote["ask_px_00"])
            futures_mid = 0.5 * (futures_bid + futures_ask)
            futures_age = float(underlying_quote["quote_age_minutes"])
            futures_tick = float(self.config.products[leg["asset"]]["price_tick"])
            futures_width_limit = limit_profile.get(
                "max_futures_bid_ask_width_ticks", width_limit
            )
            if futures_age > max_age:
                reasons.append(
                    f"stale futures BBO ({futures_age:.0f}m) for {leg['underlying']}"
                )
            if futures_width_limit is None:
                reasons.append("maximum futures bid/ask width is not configured")
            elif (futures_ask - futures_bid) / futures_tick > float(futures_width_limit):
                reasons.append(
                    f"futures bid/ask width {(futures_ask - futures_bid) / futures_tick:.1f} "
                    f"ticks exceeds {float(futures_width_limit):.1f} for {leg['underlying']}"
                )
            option_time = pd.Timestamp(quote["quote_snapshot_time"])
            if option_time.tzinfo is None:
                option_time = option_time.tz_localize("UTC")
            else:
                option_time = option_time.tz_convert("UTC")
            expiration = pd.Timestamp(leg["expiration"])
            if expiration.tzinfo is None:
                expiration = expiration.tz_localize("UTC")
            else:
                expiration = expiration.tz_convert("UTC")
            time_years = max((expiration - option_time).total_seconds(), 0.0) / (
                365.25 * 24.0 * 60.0 * 60.0
            )
            if time_years <= 0:
                reasons.append(f"expired option at quote time for {leg['raw_symbol']}")
                continue
            iv_values: dict[str, float] = {}
            for label, price in (("bid", bid), ("mid", mid), ("ask", ask)):
                iv_values[label] = implied_volatility(
                    price,
                    futures_mid,
                    leg["strike_price"],
                    time_years,
                    leg["rate"],
                    leg["instrument_class"],
                    american=True,
                    steps=steps,
                    lower=float(self.config.pricing["iv_lower"]),
                    upper=float(self.config.pricing["iv_upper"]),
                )
            if not np.isfinite(iv_values["mid"]):
                reasons.append(f"non-invertible mid quote for {leg['raw_symbol']}")
                iv_values["mid"] = leg["implied_vol"]
            mid_greeks = numerical_greeks(
                futures_mid,
                leg["strike_price"],
                time_years,
                leg["rate"],
                iv_values["mid"],
                leg["instrument_class"],
                steps=steps,
            )
            quote_touch_price = ask if leg["side"] > 0 else bid
            leg.update(
                {
                    "bid": bid,
                    "ask": ask,
                    "mid": mid,
                    "quote_touch_price": quote_touch_price,
                    "spread": ask - bid,
                    "displayed_touch_size": touch_size,
                    "quote_age_minutes": age,
                    "quote_snapshot_time": quote["quote_snapshot_time"],
                    "bid_iv": iv_values["bid"],
                    "mid_iv": iv_values["mid"],
                    "ask_iv": iv_values["ask"],
                    "implied_vol": iv_values["mid"],
                    "futures_price": futures_mid,
                    "time_years": time_years,
                    "valuation_timestamp": option_time,
                    "underlying_bid": futures_bid,
                    "underlying_ask": futures_ask,
                    "underlying_mid": futures_mid,
                    "underlying_quote_age_minutes": futures_age,
                    "underlying_quote_snapshot_time": underlying_quote[
                        "quote_snapshot_time"
                    ],
                    "underlying_bid_size": float(underlying_quote["bid_sz_00"]),
                    "underlying_ask_size": float(underlying_quote["ask_sz_00"]),
                    "greeks": asdict(mid_greeks),
                }
            )
        return legs, sorted(set(reasons))

    def _aggregate_risk(self, legs: list[dict[str, Any]]) -> dict[str, Any]:
        totals = {name: 0.0 for name in ("delta", "gamma", "vega", "theta", "vanna", "volga")}
        gross = {name: 0.0 for name in totals}
        by_asset: dict[str, dict[str, float]] = {}
        by_underlying_delta: dict[tuple[str, str], float] = {}
        signed_premium = 0.0
        half_spread_cost = 0.0
        option_contracts = 0
        for leg in legs:
            if "quote_touch_price" not in leg:
                continue
            multiplier = leg["side"] * leg["quantity"] * leg["contract_size"]
            signed_premium -= multiplier * leg["quote_touch_price"]
            half_spread_cost += 0.5 * leg["spread"] * leg["quantity"] * leg["contract_size"]
            option_contracts += int(leg["quantity"])
            asset_totals = by_asset.setdefault(leg["asset"], {name: 0.0 for name in totals})
            for name in totals:
                value = multiplier * float(leg["greeks"][name])
                totals[name] += value
                gross[name] += abs(value)
                asset_totals[name] += value
            key = (str(leg["asset"]), str(leg["underlying"]))
            by_underlying_delta[key] = by_underlying_delta.get(key, 0.0) + (
                multiplier * float(leg["greeks"]["delta"])
            )
        hedges: list[dict[str, Any]] = []
        futures_crossing_cost = 0.0
        futures_contracts = 0
        hedge_quote_reasons: list[str] = []
        for (asset, underlying), delta_units in sorted(by_underlying_delta.items()):
            contract_size = float(self.config.products[asset]["contract_size"])
            exact = -delta_units / contract_size
            rounded = int(round(exact))
            representative = next(
                leg for leg in legs if leg["asset"] == asset and leg["underlying"] == underlying
            )
            hedge = {
                "asset": asset,
                "underlying": underlying,
                "contracts": rounded,
                "exact_contracts": exact,
                "residual_delta_units": delta_units + rounded * contract_size,
                "residual_delta_contracts": (delta_units + rounded * contract_size)
                / contract_size,
            }
            if rounded:
                required = {
                    "underlying_bid",
                    "underlying_ask",
                    "underlying_mid",
                    "underlying_quote_snapshot_time",
                }
                if required.issubset(representative):
                    bid = float(representative["underlying_bid"])
                    ask = float(representative["underlying_ask"])
                    side = 1 if rounded > 0 else -1
                    touch = ask if side > 0 else bid
                    touch_size = float(
                        representative[
                            "underlying_ask_size" if side > 0 else "underlying_bid_size"
                        ]
                    )
                    if abs(rounded) > touch_size:
                        hedge_quote_reasons.append(
                            f"futures hedge quantity {abs(rounded)} exceeds displayed touch "
                            f"size {touch_size:g} for {underlying}"
                        )
                    crossing = 0.5 * (ask - bid) * abs(rounded) * contract_size
                    futures_crossing_cost += crossing
                    futures_contracts += abs(rounded)
                    hedge.update(
                        {
                            "side": side,
                            "bid": bid,
                            "ask": ask,
                            "mid": float(representative["underlying_mid"]),
                            "quote_touch_price": touch,
                            "displayed_touch_size": touch_size,
                            "quote_snapshot_time": representative[
                                "underlying_quote_snapshot_time"
                            ],
                            "estimated_quote_cross_cost_usd": crossing,
                        }
                    )
                else:
                    hedge_quote_reasons.append(f"missing executable futures BBO for {underlying}")
            else:
                hedge["quote_status"] = "NO_INTEGER_HEDGE_REQUIRED"
            hedges.append(hedge)
        limit_profile = self.config.candidate_assessment.get("candidate_risk_limits") or {}
        fee_per_contract = limit_profile.get(
            "per_option_contract_fee_usd", limit_profile.get("per_contract_fee_usd")
        )
        futures_fee_per_contract = limit_profile.get("per_futures_contract_fee_usd")
        crossing_cost = half_spread_cost
        option_fees: float | str = (
            float(fee_per_contract) * option_contracts
            if fee_per_contract is not None and float(fee_per_contract) >= 0
            else "NOT_EVALUATED"
        )
        futures_fees: float | str = (
            float(futures_fee_per_contract) * futures_contracts
            if futures_fee_per_contract is not None
            and float(futures_fee_per_contract) >= 0
            else "NOT_EVALUATED"
        )
        total_cost: float | str = (
            crossing_cost + futures_crossing_cost + option_fees + futures_fees
            if isinstance(option_fees, float) and isinstance(futures_fees, float)
            else "NOT_EVALUATED"
        )
        normalized_by_asset: dict[str, dict[str, float]] = {}
        for asset, values in by_asset.items():
            asset_legs = [leg for leg in legs if leg["asset"] == asset]
            reference_futures = float(np.median([leg["futures_price"] for leg in asset_legs]))
            contract_size = float(self.config.products[asset]["contract_size"])
            normalized_by_asset[asset] = {
                "reference_futures_price": reference_futures,
                "gamma_1pct_futures_contracts": (
                    values["gamma"] * 0.01 * reference_futures / contract_size
                ),
            }
        return {
            "evaluation_status": "PASS",
            "reason": "complete post-signal quotes available; limits evaluated separately",
            "net_greeks": totals,
            "gross_absolute_greeks": gross,
            "net_greeks_by_asset": by_asset,
            "normalized_risk_by_asset": normalized_by_asset,
            "futures_hedges": hedges,
            "hedge_quote_reasons": sorted(set(hedge_quote_reasons)),
            "signed_candidate_premium_at_quote_touch_usd": signed_premium,
            "costs": {
                "option_contracts": option_contracts,
                "futures_contracts": futures_contracts,
                "estimated_option_quote_cross_cost_usd": crossing_cost,
                "estimated_futures_quote_cross_cost_usd": futures_crossing_cost,
                "estimated_quote_cross_cost_usd": crossing_cost + futures_crossing_cost,
                "estimated_option_fees_usd": option_fees,
                "estimated_futures_fees_usd": futures_fees,
                "estimated_candidate_fees_usd": (
                    option_fees + futures_fees
                    if isinstance(option_fees, float) and isinstance(futures_fees, float)
                    else "NOT_EVALUATED"
                ),
                "estimated_total_cost_usd": total_cost,
            },
        }

    def _scenarios(
        self,
        legs: list[dict[str, Any]],
        futures_hedges: list[dict[str, Any]] | None = None,
        *,
        costs: dict[str, Any] | None = None,
        hedge_beta: float | None = None,
    ) -> list[dict[str, Any]]:
        # All rows are static, after-touch stress diagnostics. They are neither
        # fills nor a lifecycle backtest. Combined spot/vol/time shocks expose
        # interaction risk that isolated Greeks miss.
        scenarios = {
            "underlying_down_1sigma": (-1.0, 0.0, 0),
            "underlying_up_1sigma": (1.0, 0.0, 0),
            "parallel_vol_down_5pt": (0.0, -0.05, 0),
            "parallel_vol_up_5pt": (0.0, 0.05, 0),
            "one_day_carry": (0.0, 0.0, 1),
            "five_day_carry": (0.0, 0.0, 5),
            "downside_stress_2sigma_vol_up_10pt_5d": (-2.0, 0.10, 5),
            "upside_stress_2sigma_vol_down_5pt_5d": (2.0, -0.05, 5),
            "downside_gap_3sigma_vol_up_15pt_1d": (-3.0, 0.15, 1),
        }
        rows: list[dict[str, Any]] = []
        steps = int(self.config.pricing["tree_steps"])
        hedges = futures_hedges or []
        cost_payload = costs or {}
        fees_value = cost_payload.get("estimated_candidate_fees_usd", 0.0)
        total_cost_value = cost_payload.get("estimated_total_cost_usd", 0.0)
        estimated_fees = (
            float(fees_value) if isinstance(fees_value, (int, float)) else 0.0
        )
        estimated_total_cost = (
            float(total_cost_value)
            if isinstance(total_cost_value, (int, float))
            else math.nan
        )
        sigma_by_underlying: dict[str, float] = {}
        for underlying in sorted({str(leg["underlying"]) for leg in legs}):
            vols = [
                float(leg["mid_iv"])
                for leg in legs
                if leg["underlying"] == underlying and "mid_iv" in leg
            ]
            sigma_by_underlying[underlying] = (
                float(np.median(vols)) / math.sqrt(252.0) if vols else 0.0
            )
        for name, (sigma_multiple, vol_shift, days_forward) in scenarios.items():
            option_value_change = 0.0
            option_mid_value_change = 0.0
            for leg in legs:
                if "quote_touch_price" not in leg:
                    continue
                futures_return = (
                    sigma_multiple * sigma_by_underlying[str(leg["underlying"])]
                )
                leg_scenario = Scenario(
                    futures_return=futures_return,
                    volatility_shift=vol_shift,
                    days_forward=days_forward,
                )
                model = scenario_price(
                    leg["futures_price"],
                    leg["strike_price"],
                    leg["time_years"],
                    leg["rate"],
                    leg["mid_iv"],
                    leg["instrument_class"],
                    leg_scenario,
                    steps=steps,
                )
                option_value_change += (
                    leg["side"]
                    * leg["quantity"]
                    * leg["contract_size"]
                    * (model - leg["quote_touch_price"])
                )
                option_mid_value_change += (
                    leg["side"]
                    * leg["quantity"]
                    * leg["contract_size"]
                    * (model - leg["mid"])
                )
            futures_hedge_value_change = 0.0
            futures_hedge_mid_value_change = 0.0
            for hedge in hedges:
                contracts = int(hedge.get("contracts", 0))
                if not contracts or "quote_touch_price" not in hedge:
                    continue
                underlying = str(hedge["underlying"])
                base = float(hedge["mid"])
                shocked = base * (
                    1.0 + sigma_multiple * sigma_by_underlying.get(underlying, 0.0)
                )
                contract_size = float(self.config.products[str(hedge["asset"])]["contract_size"])
                futures_hedge_value_change += (
                    contracts
                    * contract_size
                    * (shocked - float(hedge["quote_touch_price"]))
                )
                futures_hedge_mid_value_change += (
                    contracts * contract_size * (shocked - float(hedge["mid"]))
                )
            value_change = option_value_change + futures_hedge_value_change
            gross_model_change = option_mid_value_change + futures_hedge_mid_value_change
            rows.append(
                {
                    "scenario": name,
                    "spot_shock_sigma": sigma_multiple,
                    "parallel_vol_shift_points": vol_shift * 100.0,
                    "days_forward": days_forward,
                    "option_value_change_usd_after_quote_touch": option_value_change,
                    "futures_hedge_value_change_usd_after_quote_touch": (
                        futures_hedge_value_change
                    ),
                    "candidate_value_change_usd_after_quote_touch": value_change,
                    "candidate_model_value_change_usd_from_mid": gross_model_change,
                    "candidate_value_change_usd_after_estimated_costs": (
                        gross_model_change - estimated_total_cost
                        if math.isfinite(estimated_total_cost)
                        else value_change - estimated_fees
                    ),
                }
            )

        target_legs = [
            leg
            for leg in legs
            if leg.get("role") == "target" and leg.get("metric") == "butterfly"
        ]
        benchmark_legs = [
            leg
            for leg in legs
            if leg.get("role") == "benchmark" and leg.get("metric") == "butterfly"
        ]
        if target_legs and benchmark_legs:
            target_direction = int(target_legs[0].get("feature_direction", 1))
            beta = float(hedge_beta or 0.0)
            # beta comes from dF_target = beta * dF_benchmark + dR.  Each
            # scenario below is therefore expressed in true residual-fly units
            # dR = dF_target - beta*dF_benchmark.  For a requested residual
            # move, the target/benchmark feature moves are the minimum-Euclidean-
            # norm solution to that identity; this avoids inventing an arbitrary
            # common butterfly move or reversing the regression slope.
            shape_scenarios = {
                "fly_rv_thesis_relative_1vol_min_norm": 1.0,
                "fly_rv_thesis_relative_2vol_min_norm": 2.0,
                "fly_rv_adverse_relative_1vol_min_norm": -1.0,
            }
            coefficients_by_role = {
                role: sum(
                    float(leg["feature_definition_coefficient"]) ** 2
                    for leg in legs
                    if leg.get("role") == role
                )
                for role in ("target", "benchmark")
            }
            point_value_by_role: dict[str, float] = {}
            for role in ("target", "benchmark"):
                role_denominator = coefficients_by_role.get(role, 0.0)
                point_value_by_role[role] = sum(
                    float(leg["side"])
                    * float(leg["quantity"])
                    * float(leg["dollar_vega_per_contract"])
                    * float(leg["feature_definition_coefficient"])
                    / role_denominator
                    for leg in legs
                    if leg.get("role") == role and role_denominator > 0
                )
            target_point_value = point_value_by_role.get("target", 0.0)
            executed_shape_beta = (
                -point_value_by_role.get("benchmark", 0.0) / target_point_value
                if abs(target_point_value) > 1e-12
                else math.nan
            )
            for name, position_favorable_residual_points in shape_scenarios.items():
                residual_move_points = (
                    position_favorable_residual_points * float(target_direction)
                )
                feature_denominator = 1.0 + beta**2
                target_move_points = residual_move_points / feature_denominator
                benchmark_move_points = -beta * residual_move_points / feature_denominator
                residual_check = target_move_points - beta * benchmark_move_points
                option_touch_change = 0.0
                option_mid_change = 0.0
                leg_iv_shifts: list[dict[str, Any]] = []
                for leg in legs:
                    role = str(leg.get("role"))
                    feature_move_points = (
                        target_move_points if role == "target" else benchmark_move_points
                    )
                    denominator = coefficients_by_role.get(role, 0.0)
                    feature_coefficient = float(
                        leg.get("feature_definition_coefficient", math.nan)
                    )
                    leg_shift_points = (
                        feature_move_points * feature_coefficient / denominator
                        if denominator > 0
                        else 0.0
                    )
                    leg_shift = leg_shift_points / 100.0
                    leg_iv_shifts.append(
                        {
                            "role": role,
                            "raw_symbol": str(leg["raw_symbol"]),
                            "feature_definition_coefficient": feature_coefficient,
                            "implied_vol_shift_points": leg_shift_points,
                            "implied_vol_shift_decimal": leg_shift,
                        }
                    )
                    model = scenario_price(
                        leg["futures_price"],
                        leg["strike_price"],
                        leg["time_years"],
                        leg["rate"],
                        leg["mid_iv"],
                        leg["instrument_class"],
                        Scenario(volatility_shift=leg_shift),
                        steps=steps,
                    )
                    multiplier = leg["side"] * leg["quantity"] * leg["contract_size"]
                    option_touch_change += multiplier * (
                        model - leg["quote_touch_price"]
                    )
                    option_mid_change += multiplier * (model - leg["mid"])
                hedge_touch_change = 0.0
                for hedge in hedges:
                    contracts = int(hedge.get("contracts", 0))
                    if contracts and "quote_touch_price" in hedge:
                        contract_size = float(
                            self.config.products[str(hedge["asset"])]["contract_size"]
                        )
                        hedge_touch_change += contracts * contract_size * (
                            float(hedge["mid"]) - float(hedge["quote_touch_price"])
                        )
                after_touch = option_touch_change + hedge_touch_change
                gross_model_change = option_mid_change
                rows.append(
                    {
                        "scenario": name,
                        "scenario_family": "RELATIVE_BUTTERFLY_SHAPE",
                        "butterfly_unit": "NORMAL_25_DELTA_BUTTERFLY_VOL_POINTS",
                        "butterfly_definition": (
                            "F=0.5*(put25_iv+call25_iv)-"
                            "0.5*(atm_put_iv+atm_call_iv)"
                        ),
                        "relative_fly_definition": (
                            "dR=dF_target-beta*dF_benchmark"
                        ),
                        "target_on_benchmark_beta": beta,
                        "executed_shape_beta": executed_shape_beta,
                        "executed_shape_beta_minus_historical_beta": (
                            executed_shape_beta - beta
                        ),
                        "signed_normal_fly_point_value_by_role_usd": point_value_by_role,
                        "normal_fly_point_value_unit": (
                            "USD_PER_ONE_IV_PERCENTAGE_POINT"
                        ),
                        "position_favorable_relative_fly_move_vol_points": (
                            position_favorable_residual_points
                        ),
                        "relative_fly_move_vol_points": residual_move_points,
                        "target_fly_move_vol_points": target_move_points,
                        "benchmark_fly_move_vol_points": benchmark_move_points,
                        "reconstructed_relative_fly_move_vol_points": residual_check,
                        "target_benchmark_move_allocation": (
                            "MINIMUM_EUCLIDEAN_NORM_SUBJECT_TO_RESIDUAL_MOVE"
                        ),
                        "leg_iv_shifts": leg_iv_shifts,
                        "shape_shock_construction": (
                            "minimum-norm target/benchmark feature moves satisfying dR; "
                            "within each fly, minimum-norm leg-IV shifts whose dot product "
                            "with [+0.5,+0.5,-0.5,-0.5] equals that feature move"
                        ),
                        "option_value_change_usd_after_quote_touch": option_touch_change,
                        "futures_hedge_value_change_usd_after_quote_touch": hedge_touch_change,
                        "candidate_value_change_usd_after_quote_touch": after_touch,
                        "candidate_model_value_change_usd_from_mid": gross_model_change,
                        "candidate_value_change_usd_after_estimated_costs": (
                            gross_model_change - estimated_total_cost
                            if math.isfinite(estimated_total_cost)
                            else after_touch - estimated_fees
                        ),
                    }
                )
        return rows

    def _size_single_structure(
        self,
        rows: list[dict[str, Any]],
        direction: int,
    ) -> list[dict[str, Any]]:
        """Size one listed proxy to the work-sample gross-vega budget."""
        steps = int(self.config.pricing["tree_steps"])
        unit_gross_vega = 0.0
        for row in rows:
            greeks = numerical_greeks(
                row["futures_price"],
                row["strike_price"],
                row["time_years"],
                row["rate"],
                row["implied_vol"],
                row["instrument_class"],
                steps=steps,
            )
            row["greeks"] = asdict(greeks)
            row["dollar_vega_per_contract"] = greeks.vega * row["contract_size"]
            unit_gross_vega += abs(
                row["unit_coefficient"] * row["dollar_vega_per_contract"]
            )
        target = float(self.config.candidate_assessment["target_dollar_vega"])
        cap = int(self.config.candidate_assessment["max_contracts_per_leg"])
        lots = int(np.clip(round(target / max(unit_gross_vega, 1e-8)), 1, cap))
        sized: list[dict[str, Any]] = []
        for row in rows:
            value = row.copy()
            signed_units = int(value["unit_coefficient"] * direction * lots)
            value.update(
                {
                    "role": "target",
                    "feature_direction": direction,
                    "side": 1 if signed_units > 0 else -1,
                    "quantity": abs(signed_units),
                }
            )
            sized.append(value)
        return sized

    def _static_expiry_payoff(self, legs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Bound each expiry component; do not imply a calendar lifecycle P&L."""
        rows: list[dict[str, Any]] = []
        grouped: dict[tuple[str, str, pd.Timestamp], list[dict[str, Any]]] = {}
        for leg in legs:
            if "quote_touch_price" not in leg:
                continue
            key = (
                str(leg.get("role", "target")),
                str(leg["underlying"]),
                pd.Timestamp(leg["expiration"]),
            )
            grouped.setdefault(key, []).append(leg)
        for (role, underlying, expiration), group in grouped.items():
            strikes = sorted({float(leg["strike_price"]) for leg in group})
            high_slope = sum(
                float(leg["side"] * leg["quantity"] * leg["contract_size"])
                for leg in group
                if leg["instrument_class"] == "C"
            )
            grid = sorted({0.0, *strikes, max(strikes) * 3.0})
            values: list[float] = []
            for futures in grid:
                value = 0.0
                for leg in group:
                    intrinsic = max(
                        (1.0 if leg["instrument_class"] == "C" else -1.0)
                        * (futures - float(leg["strike_price"])),
                        0.0,
                    )
                    value += (
                        leg["side"]
                        * leg["quantity"]
                        * leg["contract_size"]
                        * (intrinsic - leg["quote_touch_price"])
                    )
                values.append(value)
            unbounded_loss = high_slope < -1e-9
            rows.append(
                {
                    "role": role,
                    "underlying": underlying,
                    "expiration": expiration,
                    "static_max_loss_usd": (
                        "UNBOUNDED" if unbounded_loss else max(-min(values), 0.0)
                    ),
                    "static_max_gain_usd": (
                        "UNBOUNDED" if high_slope > 1e-9 else max(max(values), 0.0)
                    ),
                    "calculation": (
                        "intrinsic payoff at each strike and non-negative futures boundaries; "
                        "quote-touch premium included"
                    ),
                }
            )
        return rows

    def _evaluate_candidate_limits(
        self,
        risk: dict[str, Any],
        scenarios: list[dict[str, Any]],
    ) -> dict[str, Any]:
        profile = self.config.candidate_assessment.get("candidate_risk_limits") or {}
        profile_name = str(profile.get("profile_name", "UNCONFIGURED"))
        authority = str(profile.get("authority", "UNCONFIGURED"))
        desk_approved = bool(profile.get("desk_approved", False))

        costs = risk.get("costs") if isinstance(risk.get("costs"), dict) else {}
        total_cost = costs.get("estimated_total_cost_usd")
        max_cost = profile.get("max_total_cost_usd")
        cost_pass = (
            isinstance(total_cost, (int, float))
            and max_cost is not None
            and float(total_cost) <= float(max_cost)
        )
        cost_evidence = (
            f"estimated options+futures execution cost {float(total_cost):.2f} <= "
            f"{float(max_cost):.2f} USD"
            if cost_pass
            else "complete fee schedule and maximum cost are not configured"
            if max_cost is None or not isinstance(total_cost, (int, float))
            else f"estimated execution cost {float(total_cost):.2f} exceeds "
            f"{float(max_cost):.2f} USD"
        )

        greek_pass = True
        greek_evidence: list[str] = []
        max_delta = profile.get("max_abs_residual_delta_contracts")
        greek_limits = profile.get("max_abs_net_greeks_by_asset") or {}
        if max_delta is None or not greek_limits:
            greek_pass = False
            greek_evidence.append("residual-delta and per-asset Greek limits are not configured")
        else:
            for hedge in risk.get("futures_hedges") or []:
                residual = abs(float(hedge["residual_delta_contracts"]))
                if residual > float(max_delta):
                    greek_pass = False
                    greek_evidence.append(
                        f"{hedge['underlying']} residual delta {residual:.3f} exceeds "
                        f"{float(max_delta):.3f} futures"
                    )
            for asset, values in (risk.get("net_greeks_by_asset") or {}).items():
                limits = greek_limits.get(asset) or {}
                for greek in (
                    "gamma_1pct_futures_contracts",
                    "vega",
                    "theta",
                    "vanna",
                    "volga",
                ):
                    limit = limits.get(greek)
                    if limit is None:
                        greek_pass = False
                        greek_evidence.append(f"{asset} {greek} limit is missing")
                        continue
                    observed = (
                        (risk.get("normalized_risk_by_asset") or {})
                        .get(asset, {})
                        .get(greek)
                        if greek == "gamma_1pct_futures_contracts"
                        else values.get(greek)
                    )
                    if observed is None:
                        greek_pass = False
                        greek_evidence.append(f"{asset} {greek} risk is unavailable")
                    elif abs(float(observed)) > float(limit):
                        greek_pass = False
                        greek_evidence.append(
                            f"absolute {asset} {greek} {abs(float(observed)):.4g} "
                            f"exceeds {float(limit):.4g}"
                        )

        max_scenario_loss = profile.get("max_scenario_loss_usd")
        worst = (
            min(
                float(
                    row.get(
                        "candidate_value_change_usd_after_estimated_costs",
                        row["candidate_value_change_usd_after_quote_touch"],
                    )
                )
                for row in scenarios
            )
            if scenarios
            else math.nan
        )
        scenario_pass = (
            max_scenario_loss is not None
            and math.isfinite(worst)
            and worst >= -float(max_scenario_loss)
        )
        scenario_evidence = (
            f"worst static stress after estimated execution costs {worst:.2f} USD versus "
            f"-{float(max_scenario_loss):.2f} USD limit"
            if max_scenario_loss is not None and math.isfinite(worst)
            else "scenario-loss limit or complete scenarios are not configured"
        )
        payoff_rows = risk.get("static_expiry_payoff") or []
        max_component_loss = profile.get("max_static_expiry_component_loss_usd")
        numeric_losses = [
            float(row["static_max_loss_usd"])
            for row in payoff_rows
            if isinstance(row.get("static_max_loss_usd"), (int, float))
        ]
        payoff_pass = bool(payoff_rows) and len(numeric_losses) == len(payoff_rows)
        if max_component_loss is None:
            payoff_pass = False
        elif payoff_pass:
            payoff_pass = max(numeric_losses) <= float(max_component_loss)
        payoff_evidence = (
            f"largest static expiry-component loss {max(numeric_losses):.2f} <= "
            f"{float(max_component_loss):.2f} USD"
            if payoff_pass
            else "bounded static expiry payoff or component-loss cap is unavailable"
            if not numeric_losses or max_component_loss is None
            else f"largest static expiry-component loss {max(numeric_losses):.2f} exceeds "
            f"{float(max_component_loss):.2f} USD"
        )
        return {
            "profile_name": profile_name,
            "authority": authority,
            "desk_approved": desk_approved,
            "interpretation": (
                "Illustrative work-sample guardrails only; they are not employer limits, "
                "risk authority or an order instruction."
            ),
            "cost": {
                "status": "PASS" if cost_pass else "FAIL",
                "evidence": cost_evidence,
            },
            "greeks": {
                "status": "PASS" if greek_pass else "FAIL",
                "evidence": "; ".join(greek_evidence) or "configured Greek limits pass",
            },
            "scenario_loss": {
                "status": "PASS" if scenario_pass else "FAIL",
                "evidence": scenario_evidence,
                "worst_value_change_usd": worst,
            },
            "static_payoff": {
                "status": "PASS" if payoff_pass else "FAIL",
                "evidence": payoff_evidence,
            },
            "all_pass": bool(cost_pass and greek_pass and scenario_pass and payoff_pass),
        }

    def _evaluate_relative_fly_cost_recovery(
        self,
        risk: dict[str, Any],
        scenarios: list[dict[str, Any]],
    ) -> dict[str, Any]:
        profile = self.config.candidate_assessment.get("candidate_risk_limits") or {}
        maximum_breakeven = profile.get("max_relative_fly_cost_breakeven_vol_points")
        breakeven = (risk.get("relative_fly_cost_breakeven") or {}).get(
            "approximate_breakeven_relative_fly_vol_points"
        )
        reference = next(
            (
                row
                for row in scenarios
                if row.get("scenario") == "fly_rv_thesis_relative_2vol_min_norm"
            ),
            None,
        )
        after_costs = (
            reference.get("candidate_value_change_usd_after_estimated_costs")
            if reference is not None
            else None
        )
        passed = (
            isinstance(breakeven, (int, float))
            and maximum_breakeven is not None
            and float(breakeven) <= float(maximum_breakeven)
            and isinstance(after_costs, (int, float))
            and float(after_costs) > 0.0
        )
        evidence = (
            f"cost breakeven {float(breakeven):.2f} normal residual-fly vol points versus "
            f"{float(maximum_breakeven):.2f} limit; two-residual-point thesis after costs "
            f"{float(after_costs):.2f} USD"
            if isinstance(breakeven, (int, float))
            and maximum_breakeven is not None
            and isinstance(after_costs, (int, float))
            else "relative-fly breakeven or two-vol thesis scenario is unavailable"
        )
        return {
            "status": "PASS" if passed else "FAIL",
            "evidence": evidence,
            "reference_scenario": "fly_rv_thesis_relative_2vol_min_norm",
            "required_decision_rule": (
                "a pre-cost two-normal-residual-fly-vol-point thesis must cover BBO crossing "
                "and fees, and breakeven must not exceed the illustrative two-residual-point cap"
            ),
        }

    def _run_ml_card_assessments(self, max_cards: int) -> dict[str, Any]:
        """Persist the primary ML decision rows as fail-closed candidate cards."""
        processed = self.config.paths.processed
        required = {
            "latest": processed / "latest_decision_forecasts.parquet",
            "drivers": processed / "latest_decision_forecast_drivers.parquet",
            "benchmarks": processed / "forecast_economic_benchmark_audit.parquet",
            "decision": processed / "forecast_decision_metrics.parquet",
        }
        missing = [name for name, path in required.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Run the forecast decision layer first; missing {missing}")

        latest = pd.read_parquet(required["latest"])
        drivers = pd.read_parquet(required["drivers"])
        benchmarks = pd.read_parquet(required["benchmarks"])
        decision = pd.read_parquet(required["decision"])
        if latest.empty:
            raise ValueError("No current ML decision rows are available")
        chain_path = processed / "option_chain.parquet"
        panel_path = processed / "daily_feature_panel.parquet"
        publication_path = processed / "forecast_publication_timestamps.parquet"
        chain = pd.read_parquet(chain_path) if chain_path.exists() else pd.DataFrame()
        panel = pd.read_parquet(panel_path) if panel_path.exists() else pd.DataFrame()
        if not chain.empty:
            chain["analysis_date"] = pd.to_datetime(chain["analysis_date"])
        if not panel.empty:
            panel["analysis_date"] = pd.to_datetime(panel["analysis_date"])
        publication_map: dict[str, pd.Timestamp] = {}
        if publication_path.exists():
            publications = pd.read_parquet(publication_path)
            if {"forecast_id", "signal_publication_timestamp"}.issubset(publications.columns):
                publication_map = {
                    str(record.forecast_id): pd.Timestamp(record.signal_publication_timestamp)
                    for record in publications.itertuples()
                    if pd.notna(record.signal_publication_timestamp)
                }
        coverage_path = self.config.paths.outputs / "coverage_sensitivity_audit.json"
        coverage_audit: dict[str, Any] = {}
        if coverage_path.exists():
            coverage_audit = json.loads(coverage_path.read_text(encoding="utf-8"))

        benchmark_map: dict[tuple[str, int], dict[str, Any]] = {}
        for keys, group in benchmarks.groupby(["target", "horizon"], sort=False):
            benchmark_map[(str(keys[0]), int(keys[1]))] = {
                "economic_benchmark": str(group["economic_benchmark"].iloc[0]),
                "natural_benchmark_sensitivity_pass": bool(
                    group["natural_benchmark_sensitivity_pass"].all()
                ),
                "periods": sorted(group["period"].astype(str).unique().tolist()),
            }

        ranked = rank_current_decisions(latest)
        ranked["natural_benchmark_pass"] = [
            bool(
                benchmark_map.get((str(row.target), int(row.horizon)), {}).get(
                    "natural_benchmark_sensitivity_pass", False
                )
            )
            for row in ranked.itertuples()
        ]
        ranked = ranked.sort_values(
            [
                "natural_benchmark_pass",
                "live_driver_eligible",
                "current_trigger",
                "confidence_score",
            ],
            ascending=[False, False, False, False],
            kind="stable",
        ).head(max_cards)
        if ranked.empty:
            raise ValueError("No decision-eligible ML rows are available for assessment")

        residual_downgrades = int(
            benchmarks[
                benchmarks["configured_decision_eligible"].fillna(False)
                & benchmarks["target"].eq("residual_skew_repricing")
            ][["target", "horizon"]]
            .drop_duplicates()
            .shape[0]
        )
        curvature_eligible = int(
            decision[decision["target"].astype(str).str.contains("curvature", regex=False)][
                "decision_model_eligible"
            ]
            .fillna(False)
            .sum()
        )
        shared_alternatives = [
            {
                "alternative": "residual-skew repricing family",
                "assessment_status": "NO_TRADE",
                "first_failed_gate": "natural_economic_benchmark",
                "reason": (
                    f"{residual_downgrades} configured residual-skew specifications fail "
                    "the post-hoc natural-benchmark sensitivity in Development"
                ),
            },
            {
                "alternative": "ATM / put-wing curvature repricing family",
                "assessment_status": "NO_TRADE",
                "first_failed_gate": "configured_decision_evidence",
                "reason": (
                    f"{curvature_eligible} curvature specifications pass the configured "
                    "decision-model gate"
                ),
            },
        ]

        cards: list[dict[str, Any]] = []
        maximum_staleness = int(self.config.forecast["max_live_staleness_business_days"])
        minimum_quality = float(self.config.forecast["min_quality"])
        current_expected_session = _expected_latest_session(pd.Timestamp.now(tz="UTC"))
        for card_index, row in enumerate(ranked.itertuples(), start=1):
            benchmark = benchmark_map.get((str(row.target), int(row.horizon)), {})
            analysis_timestamp = pd.Timestamp(row.analysis_date).normalize()
            current_staleness = _business_staleness(analysis_timestamp, current_expected_session)
            current_forecast_status = (
                "STALE_DECISION_SIGNAL"
                if current_staleness > maximum_staleness
                else str(row.forecast_status)
            )
            row_drivers = drivers[drivers["forecast_id"].eq(row.forecast_id)].sort_values(
                "driver_rank"
            )
            evidence = []
            for driver in row_drivers.head(8).itertuples():
                usable = bool(driver.feature_usable_for_live)
                evidence.append(
                    {
                        "feature": str(driver.feature),
                        "feature_group": str(driver.feature_group),
                        "feature_value": _finite_or_not_evaluated(driver.feature_value),
                        "feature_state_robust_z": _finite_or_not_evaluated(
                            driver.feature_state_robust_z
                        ),
                        "attribution": _finite_or_not_evaluated(driver.shap_contribution),
                        "attribution_method": str(driver.explanation_method),
                        "incremental_evidence": (
                            "PROVISIONAL_LOFO_WITH_FIXED_PERIOD_POINT_REPLICATION"
                            if usable
                            else "ATTRIBUTION_ONLY"
                        ),
                        "strong_holdout_interval": False,
                        "causal_interpretation": False,
                    }
                )
            displayed_attribution_sum = float(
                sum(
                    float(item["attribution"])
                    for item in evidence
                    if isinstance(item.get("attribution"), (int, float))
                )
            )
            expected_change = float(row.expected_change)
            base_and_unshown_remainder = expected_change - displayed_attribution_sum

            gates: list[dict[str, str]] = []
            first_failed_gate: str | None = None
            blockers: list[str] = []

            def add_gate(
                gate: str,
                passed: bool,
                detail: str,
                gate_rows: list[dict[str, str]] = gates,
                blocker_rows: list[str] = blockers,
            ) -> str:
                nonlocal first_failed_gate
                if first_failed_gate is not None:
                    status = "NOT_EVALUATED"
                    evidence_text = f"not reached after {first_failed_gate} failed"
                else:
                    status = "PASS" if passed else "FAIL"
                    evidence_text = detail
                    if not passed:
                        first_failed_gate = gate
                        blocker_rows.append(f"{gate}: {detail}")
                gate_rows.append({"gate": gate, "status": status, "evidence": evidence_text})
                return status

            stable_rows = [
                item
                for item in coverage_audit.get("oos_performance_sensitivity", [])
                if str(item.get("target")) == str(row.target)
                and int(item.get("horizon", -1)) == int(row.horizon)
                and str(item.get("period")) == "fixed_confirmation"
                and str(item.get("sample")) == "stable_coverage"
            ]
            stable_row = stable_rows[0] if stable_rows else {}
            coverage_pass = bool(coverage_audit.get("robustness_claim", False)) and bool(
                stable_row.get("positive_edge_ci", False)
            )
            coverage_detail = (
                f"{coverage_audit.get('evidence_status', 'AUDIT_UNAVAILABLE')}; stable-coverage "
                f"fixed-confirmation edge={stable_row.get('date_equal_mae_edge', 'unavailable')}, "
                f"CI low={stable_row.get('mae_edge_ci_low', 'unavailable')}"
            )
            publication = publication_map.get(str(row.forecast_id))
            if publication is None:
                for field in (
                    "signal_publication_timestamp",
                    "forecast_generated_at",
                    "published_at",
                ):
                    value = getattr(row, field, None)
                    if value is not None and pd.notna(value):
                        publication = pd.Timestamp(value)
                        break
            if publication is not None:
                publication = pd.Timestamp(publication)
                publication = (
                    publication.tz_localize("UTC")
                    if publication.tzinfo is None
                    else publication.tz_convert("UTC")
                )

            for gate, passed, detail in (
                (
                    "configured_decision_evidence",
                    bool(row.decision_model_eligible),
                    "configured predictive, benchmark, confirmation and robustness gates",
                ),
                (
                    "natural_economic_benchmark",
                    bool(benchmark.get("natural_benchmark_sensitivity_pass", False)),
                    str(benchmark.get("economic_benchmark", "benchmark evidence unavailable")),
                ),
                (
                    "provisional_feature_evidence",
                    bool(row.live_driver_eligible),
                    "attribution is non-causal; driver evidence remains provisional",
                ),
                (
                    "input_quality",
                    float(row.quality_score) >= minimum_quality,
                    f"quality={float(row.quality_score):.2f} versus {minimum_quality:.2f}",
                ),
                (
                    "measurement_coverage_sensitivity",
                    coverage_pass,
                    coverage_detail,
                ),
                (
                    "forecast_freshness",
                    current_staleness <= maximum_staleness,
                    (
                        f"analysis {pd.Timestamp(row.analysis_date).date()} versus expected "
                        f"{current_expected_session.date()}; "
                        f"{current_staleness} business sessions stale"
                    ),
                ),
                (
                    "signal_publication_timestamp",
                    publication is not None,
                    (
                        f"recorded publication timestamp {publication.isoformat()}"
                        if publication is not None
                        else "no exact publication timestamp is present in the imported or supplemental artifact"
                    ),
                ),
            ):
                add_gate(gate, passed, detail)

            listed_structure: dict[str, Any] = _not_evaluated(
                f"not reached after {first_failed_gate} failed"
            )
            contract_conventions: dict[str, Any] = _not_evaluated(
                f"not reached after {first_failed_gate} failed"
            )
            quotes_payload: dict[str, Any] = _not_evaluated(
                f"not reached after {first_failed_gate} failed"
            )
            costs_payload: dict[str, Any] = _not_evaluated(
                f"not reached after {first_failed_gate} failed"
            )
            greeks_payload: dict[str, Any] = _not_evaluated(
                f"not reached after {first_failed_gate} failed"
            )
            scenarios_payload: dict[str, Any] = _not_evaluated(
                f"not reached after {first_failed_gate} failed"
            )
            limits_payload: dict[str, Any] = _not_evaluated(
                f"not reached after {first_failed_gate} failed"
            )
            legs: list[dict[str, Any]] = []
            risk = _risk_not_evaluated(f"not reached after {first_failed_gate} failed")
            scenarios: list[dict[str, Any]] = []
            limit_results: dict[str, Any] = {}
            selection_chain_date: pd.Timestamp | None = None
            quote_window_start: pd.Timestamp | None = None
            quote_window_end: pd.Timestamp | None = None

            contract_pass = False
            contract_detail = "listed structure unavailable"
            target_economics: dict[str, Any] = {
                "evaluation_status": "NOT_EVALUATED",
                "reason": "target strip components unavailable",
            }
            if first_failed_gate is None and publication is not None:
                target_match = re.fullmatch(r"deep_tail_(80|90)_share_repricing", str(row.target))
                eligible_chain_dates = (
                    sorted(
                        date
                        for date in chain["analysis_date"].dropna().unique()
                        if pd.Timestamp(date) <= analysis_timestamp
                    )
                    if not chain.empty
                    else []
                )
                if target_match is None:
                    contract_detail = f"no listed mapping implemented for target {row.target}"
                elif not eligible_chain_dates:
                    contract_detail = "no chain snapshot existed by the signal analysis date"
                else:
                    selection_chain_date = pd.Timestamp(eligible_chain_dates[-1])
                    feature_name = (
                        f"{row.asset}_{row.target}_{int(row.tenor_dte)}"
                    )
                    try:
                        base_rows = select_structure(
                            chain[chain["analysis_date"].eq(selection_chain_date)], feature_name
                        )
                        direction = 1 if float(row.expected_change) > 0 else -1
                        legs = self._size_single_structure(base_rows, direction)
                        reasons = _contract_gate_reasons(
                            legs, analysis_timestamp, self.config
                        )
                        contract_pass = not reasons
                        contract_detail = (
                            "signal-date-or-earlier listed chain; bounded tail numerator versus "
                            "body proxy with upside cap"
                            if contract_pass
                            else "; ".join(reasons)
                        )
                        threshold_value = int(target_match.group(1))
                        panel_rows = (
                            panel[
                                panel["analysis_date"].eq(analysis_timestamp)
                                & panel["asset"].eq(str(row.asset))
                                & panel["tenor_dte"].eq(int(row.tenor_dte))
                            ]
                            if not panel.empty
                            else pd.DataFrame()
                        )
                        if not panel_rows.empty:
                            state = panel_rows.iloc[0]
                            numerator = float(
                                state[f"deep_tail_{threshold_value}_total_variance"]
                            )
                            denominator = float(state["truncated_total_implied_variance"]) * (
                                int(row.tenor_dte) / 365.25
                            )
                            target_economics = {
                                "evaluation_status": "PASS",
                                "definition": "S = N / D",
                                "numerator_N": (
                                    f"integrated OTM put variance below {threshold_value}% forward"
                                ),
                                "numerator_value": numerator,
                                "denominator_D": "complete observed OTM put-plus-call variance integral",
                                "denominator_value": denominator,
                                "reconstructed_share": numerator / denominator,
                                "reported_share": float(row.current_value),
                                "first_order_change": "dS = (dN - S*dD) / D",
                                "listed_mapping": (
                                    "bounded put-heavy wing versus ATM body proxy; not an exact "
                                    "replication of either truncated integral"
                                ),
                            }
                    except (KeyError, ValueError) as exc:
                        contract_detail = str(exc)
                        contract_pass = False
            contract_status = add_gate(
                "listed_contract_mapping", contract_pass, contract_detail
            )
            if contract_status == "PASS":
                listed_structure = {
                    "evaluation_status": "PASS",
                    "target_economics": target_economics,
                    "strike_selection_snapshot": selection_chain_date,
                    "listed_legs": legs,
                }
                contract_conventions = {
                    "evaluation_status": "PASS",
                    "evidence": contract_detail,
                }

            quote_pass = False
            quote_detail = "complete post-signal cached BBO unavailable"
            if first_failed_gate is None and publication is not None and legs:
                cached_dates = self._cached_bbo_dates() if hasattr(self, "_cached_bbo_dates") else sorted(
                    pd.Timestamp(path.stem)
                    for path in self.bbo_dir.glob("*.parquet")
                    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.stem)
                )
                for quote_date in cached_dates:
                    date_key = quote_date.date().isoformat()
                    candidate_end = pd.Timestamp(
                        f"{date_key}T{self.config.data['bbo_window_end_utc']}:00Z"
                    )
                    if candidate_end <= publication:
                        continue
                    quote_window_start = pd.Timestamp(
                        f"{date_key}T{self.config.data['bbo_window_start_utc']}:00Z"
                    )
                    quote_window_end = candidate_end
                    quotes = pd.read_parquet(self.bbo_dir / f"{date_key}.parquet").set_index(
                        "snapshot_time"
                    )
                    probe, quote_reasons = self._attach_quotes_and_risk(
                        [leg.copy() for leg in legs],
                        quotes,
                        quote_window_end,
                        publication,
                        enforce_size=False,
                    )
                    if quote_reasons or any("quote_touch_price" not in leg for leg in probe):
                        quote_detail = "; ".join(
                            quote_reasons or ["mapped option BBO is incomplete"]
                        )
                        continue
                    direction = int(probe[0]["feature_direction"])
                    resized_base = self._base_rows(probe, "target") if hasattr(self, "_base_rows") else [
                        {key: value for key, value in leg.items() if key not in {"side", "quantity", "feature_direction"}}
                        for leg in probe
                    ]
                    legs = self._size_single_structure(resized_base, direction)
                    legs, quote_reasons = self._attach_quotes_and_risk(
                        legs, quotes, quote_window_end, publication
                    )
                    risk = self._aggregate_risk(legs)
                    quote_reasons.extend(risk.get("hedge_quote_reasons") or [])
                    if not quote_reasons:
                        quote_pass = True
                        quote_detail = (
                            "complete post-signal option and futures BBO, displayed size, age and width pass"
                        )
                        break
                    quote_detail = "; ".join(sorted(set(quote_reasons)))
            quote_status = add_gate(
                "post_signal_quotes_and_liquidity", quote_pass, quote_detail
            )
            if quote_status == "PASS":
                quotes_payload = {
                    "evaluation_status": "PASS",
                    "quote_window_start": quote_window_start,
                    "quote_window_end": quote_window_end,
                    "listed_legs": legs,
                    "futures_hedges": risk.get("futures_hedges") or [],
                    "interpretation": "archived BBO observations, not fills",
                }
                scenarios = self._scenarios(
                    legs,
                    risk.get("futures_hedges") or [],
                    costs=risk.get("costs") if isinstance(risk.get("costs"), dict) else None,
                )
                risk["static_expiry_payoff"] = self._static_expiry_payoff(legs)
                limit_results = self._evaluate_candidate_limits(risk, scenarios)

            cost_status = add_gate(
                "fees_and_cost_limits",
                bool(limit_results) and limit_results.get("cost", {}).get("status") == "PASS",
                str(
                    limit_results.get("cost", {}).get(
                        "evidence", "cost package not reached"
                    )
                ),
            )
            if cost_status == "PASS":
                costs_payload = {
                    "evaluation_status": "PASS",
                    **risk["costs"],
                    "interpretation": "BBO crossing plus illustrative fee schedule; not a fill",
                }
            greek_status = add_gate(
                "greek_limits",
                bool(limit_results) and limit_results.get("greeks", {}).get("status") == "PASS",
                str(
                    limit_results.get("greeks", {}).get(
                        "evidence", "Greek package not reached"
                    )
                ),
            )
            if greek_status == "PASS":
                greeks_payload = {
                    "evaluation_status": "PASS",
                    "net_greeks": risk["net_greeks"],
                    "by_asset": risk["net_greeks_by_asset"],
                    "futures_hedges": risk["futures_hedges"],
                }
            add_gate(
                "static_expiry_payoff_cap",
                bool(limit_results)
                and limit_results.get("static_payoff", {}).get("status") == "PASS",
                str(
                    limit_results.get("static_payoff", {}).get(
                        "evidence", "static payoff package not reached"
                    )
                ),
            )
            scenario_status = add_gate(
                "scenario_loss_limit",
                bool(limit_results)
                and limit_results.get("scenario_loss", {}).get("status") == "PASS",
                str(
                    limit_results.get("scenario_loss", {}).get(
                        "evidence", "scenario package not reached"
                    )
                ),
            )
            if scenario_status == "PASS":
                scenarios_payload = {
                    "evaluation_status": "PASS",
                    "static_after_touch_value_changes": scenarios,
                    "static_expiry_payoff": risk.get("static_expiry_payoff") or [],
                    "interpretation": "model stress values, not realized trading results",
                }
                limits_payload = {"evaluation_status": "PASS", **limit_results}

            assessment_status = (
                "REVIEW_CANDIDATE"
                if gates and all(gate["status"] == "PASS" for gate in gates)
                else "NO_TRADE"
            )

            playbook = target_playbook(str(row.target))
            analysis_date = analysis_timestamp.date().isoformat()
            card_id = f"ML-{analysis_date}-{card_index:02d}"
            cards.append(
                {
                    "card_id": card_id,
                    "lens_origin": "DAILY_ML_FORECAST",
                    "assessment_scope": "FEATURE_BASED_TRADE_CANDIDATE_NOT_STRATEGY_BACKTEST",
                    "assessment_status": assessment_status,
                    "analysis_date": analysis_date,
                    "expected_latest_session": pd.Timestamp(current_expected_session)
                    .date()
                    .isoformat(),
                    "stored_expected_latest_session": pd.Timestamp(row.expected_latest_session)
                    .date()
                    .isoformat(),
                    "staleness_business_days_at_assessment": current_staleness,
                    "forecast_id": str(row.forecast_id),
                    "selection_evidence": {
                        "origin": "DAILY_ML_FORECAST",
                        "selection_rule": (
                            "configured_decision_evidence -> natural_benchmark_pass -> "
                            "live_driver_eligible -> current_trigger -> confidence_score"
                        ),
                        "selection_rank": int(card_index),
                        "ranking_inputs": {
                            "natural_benchmark_pass": bool(
                                benchmark.get("natural_benchmark_sensitivity_pass", False)
                            ),
                            "live_driver_eligible": bool(row.live_driver_eligible),
                            "current_trigger": bool(row.current_trigger),
                            "confidence_score": _finite_or_not_evaluated(
                                row.confidence_score
                            ),
                        },
                        "weekly_rv_zscore_used_for_selection": False,
                        "historical_execution_drill_used_for_selection": False,
                    },
                    "candidate_question": playbook.question,
                    "market_hypothesis": playbook.market_read,
                    "structure_hypothesis": playbook.expression_to_investigate,
                    "forecast_evidence": {
                        "target": str(row.target),
                        "display_name": str(row.display_name),
                        "asset": str(row.asset),
                        "tenor_dte": int(row.tenor_dte),
                        "horizon_sessions": int(row.horizon),
                        "champion_model": str(row.champion_model),
                        "benchmark_model": str(row.benchmark_model),
                        "forecast_direction": str(row.forecast_direction),
                        "current_value": _finite_or_not_evaluated(row.current_value),
                        "expected_change": _finite_or_not_evaluated(row.expected_change),
                        "interval_low": _finite_or_not_evaluated(row.interval_low),
                        "interval_high": _finite_or_not_evaluated(row.interval_high),
                        "directional_probability": _finite_or_not_evaluated(
                            row.probability_direction
                        ),
                        "probability_interpretation": (
                            "empirical probability of target direction, not probability of profit"
                        ),
                        "natural_benchmark": benchmark.get("economic_benchmark", "NOT_EVALUATED"),
                        "natural_benchmark_sensitivity": (
                            "PASS"
                            if benchmark.get("natural_benchmark_sensitivity_pass", False)
                            else "FAIL"
                        ),
                        "forecast_status": current_forecast_status,
                    },
                    "feature_evidence": {
                        "attributions": evidence,
                        "prediction_reconciliation": {
                            "expected_change": _finite_or_not_evaluated(expected_change),
                            "displayed_feature_attribution_sum": _finite_or_not_evaluated(
                                displayed_attribution_sum
                            ),
                            "base_and_unshown_feature_remainder": _finite_or_not_evaluated(
                                base_and_unshown_remainder
                            ),
                            "reconstructed_expected_change": _finite_or_not_evaluated(
                                displayed_attribution_sum + base_and_unshown_remainder
                            ),
                            "displayed_features": len(evidence),
                            "available_features": int(len(row_drivers)),
                            "interpretation": (
                                "The remainder contains the model base value and any feature "
                                "contributions omitted from the displayed top-eight list."
                            ),
                        },
                        "interpretation": (
                            "SHAP decomposes this fitted prediction; LOFO measures incremental "
                            "predictive evidence; neither establishes causality. All surviving "
                            "driver pairs remain provisional."
                        ),
                    },
                    "causality_assessment": {
                        "status": "NOT_ESTABLISHED",
                        "reason": (
                            "forecast attribution and LOFO evidence are predictive diagnostics; "
                            "they do not identify a causal transmission mechanism"
                        ),
                    },
                    "independent_rv_context": _not_evaluated(
                        "the weekly RV snapshot is a later, separate lens and is not used to confirm this ML row"
                    ),
                    "gate_assessment": gates,
                    "first_failed_gate": first_failed_gate or "NONE",
                    "blockers": blockers,
                    "listed_structure": listed_structure,
                    "contract_conventions": contract_conventions,
                    "quotes_and_liquidity": quotes_payload,
                    "costs": costs_payload,
                    "greeks": greeks_payload,
                    "scenarios": scenarios_payload,
                    "limits": limits_payload,
                    "rejected_alternatives": shared_alternatives,
                    "next_action": (
                        "Human trader review only; verify live market, desk limits and execution authority."
                        if assessment_status == "REVIEW_CANDIDATE"
                        else f"Resolve {first_failed_gate} before any later trade gate is evaluated."
                    ),
                }
            )

        _json_dump(cards, self.config.paths.outputs / "trade_cards.json")
        review_candidates = sum(
            card["assessment_status"] == "REVIEW_CANDIDATE" for card in cards
        )
        return {
            "analysis_date": str(cards[0]["analysis_date"]),
            "cards": len(cards),
            "review_candidates": review_candidates,
            "no_trade": len(cards) - review_candidates,
            "first_failed_gate_counts": dict(
                pd.Series(
                    [
                        card["first_failed_gate"]
                        for card in cards
                        if card["assessment_status"] == "NO_TRADE"
                    ],
                    dtype=str,
                ).value_counts()
            ),
        }

    def run(self, *, max_cards: int = 3) -> dict[str, Any]:
        return self._run_ml_card_assessments(max_cards)


class HistoricalWorkedCaseEngine(TradeCardEngine):
    """Build one chronology-safe, coverage-selected trader-review example.

    Selection uses no future return, markout, fill or realized performance. It
    deliberately prefers a bounded butterfly expression with complete local
    BBO coverage so the work sample can show the full decision process. That
    coverage selection is disclosed and is not evidence of strategy quality.
    """

    def _cached_bbo_dates(self) -> list[pd.Timestamp]:
        return sorted(
            pd.Timestamp(path.stem)
            for path in self.bbo_dir.glob("*.parquet")
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.stem)
        )

    @staticmethod
    def _business_age(start: pd.Timestamp, end: pd.Timestamp) -> int:
        return int(np.busday_count(pd.Timestamp(start).date(), pd.Timestamp(end).date()))

    @staticmethod
    def _base_rows(legs: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for leg in legs:
            if leg.get("role") != role:
                continue
            row = leg.copy()
            row.pop("side", None)
            row.pop("quantity", None)
            row.pop("feature_direction", None)
            rows.append(row)
        return rows

    def _find_case(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        processed = self.config.paths.processed
        required = {
            "events": processed / "feature_events.parquet",
            "features": processed / "feature_matrix.parquet",
            "chain": processed / "option_chain.parquet",
        }
        missing = [name for name, path in required.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Historical worked case is missing {missing}")
        events = pd.read_parquet(required["events"])
        features = pd.read_parquet(required["features"])
        chain = pd.read_parquet(required["chain"])
        events["event_date"] = pd.to_datetime(events["event_date"])
        features["analysis_date"] = pd.to_datetime(features["analysis_date"])
        chain["analysis_date"] = pd.to_datetime(chain["analysis_date"])

        threshold = float(self.config.signals["event_threshold_z"])
        quality_floor = float(self.config.surface["min_quality_for_signal"])
        limits = self.config.candidate_assessment.get("candidate_risk_limits") or {}
        max_age = int(limits.get("max_signal_age_business_days", 0))
        candidates = events[
            events["metric"].eq("butterfly")
            & events["event_score"].abs().ge(threshold)
            & events["quality_score"].ge(quality_floor)
        ].sort_values(["event_date", "event_id"])
        quote_dates = self._cached_bbo_dates()
        rejections: list[dict[str, Any]] = []

        for event in candidates.to_dict("records"):
            event_date = pd.Timestamp(event["event_date"])
            signal_available = settlement_signal_available_at(self.config, event_date)
            if signal_available is None:
                rejections.append(
                    {"event_id": event["event_id"], "reason": "unverifiable signal receive time"}
                )
                continue
            signal_chain = chain[chain["analysis_date"].eq(event_date)]
            if signal_chain.empty:
                rejections.append(
                    {"event_id": event["event_id"], "reason": "signal-date chain unavailable"}
                )
                continue
            try:
                benchmark, beta, correlation = choose_benchmark(
                    str(event["feature"]),
                    features,
                    event_date,
                    int(self.config.signals["training_observations"]),
                )
                target_rows = select_structure(signal_chain, str(event["feature"]))
                benchmark_rows = select_structure(signal_chain, benchmark)
                direction = -1 if float(event["event_score"]) > 0 else 1
                initial_legs = self._size_structures(
                    target_rows, benchmark_rows, direction, beta
                )
                contract_reasons = _contract_gate_reasons(
                    initial_legs, event_date, self.config
                )
                if contract_reasons:
                    raise ValueError("; ".join(contract_reasons))
            except ValueError as exc:
                rejections.append({"event_id": event["event_id"], "reason": str(exc)})
                continue

            later_dates = [
                date
                for date in quote_dates
                if date > event_date
                and self._business_age(event_date, date) <= max_age
            ]
            selected = False
            for quote_date in later_dates:
                date_key = quote_date.date().isoformat()
                quote_window_start = pd.Timestamp(
                    f"{date_key}T{self.config.data['bbo_window_start_utc']}:00Z"
                )
                quote_window_end = pd.Timestamp(
                    f"{date_key}T{self.config.data['bbo_window_end_utc']}:00Z"
                )
                if signal_available >= quote_window_start:
                    continue
                quotes = pd.read_parquet(self.bbo_dir / f"{date_key}.parquet").set_index(
                    "snapshot_time"
                )
                probe, probe_reasons = self._attach_quotes_and_risk(
                    [leg.copy() for leg in initial_legs],
                    quotes,
                    quote_window_end,
                    signal_available,
                    enforce_size=False,
                )
                if probe_reasons or any("quote_touch_price" not in leg for leg in probe):
                    rejections.append(
                        {
                            "event_id": event["event_id"],
                            "quote_date": date_key,
                            "reason": "; ".join(
                                probe_reasons or ["incomplete mapped-symbol BBO"]
                            ),
                        }
                    )
                    continue

                # Strikes were fixed with signal-date information; quantities
                # are refreshed from contemporaneous quote-implied Greeks.
                resized = self._size_structures(
                    self._base_rows(probe, "target"),
                    self._base_rows(probe, "benchmark"),
                    direction,
                    beta,
                )
                legs, quote_reasons = self._attach_quotes_and_risk(
                    resized,
                    quotes,
                    quote_window_end,
                    signal_available,
                )
                risk = self._aggregate_risk(legs)
                quote_reasons.extend(risk.get("hedge_quote_reasons") or [])
                if quote_reasons:
                    rejections.append(
                        {
                            "event_id": event["event_id"],
                            "quote_date": date_key,
                            "reason": "; ".join(sorted(set(quote_reasons))),
                        }
                    )
                    continue
                selected = True
                return (
                    {
                        "event": event,
                        "signal_available_at": signal_available,
                        "signal_chain_date": event_date,
                        "quote_date": quote_date,
                        "quote_window_start": quote_window_start,
                        "quote_window_end": quote_window_end,
                        "signal_age_business_days": self._business_age(
                            event_date, quote_date
                        ),
                        "benchmark_feature": benchmark,
                        "hedge_beta": beta,
                        "hedge_correlation": correlation,
                        "legs": legs,
                        "risk": risk,
                    },
                    rejections,
                )
            if not selected and not later_dates:
                rejections.append(
                    {
                        "event_id": event["event_id"],
                        "reason": "no later cached BBO inside the signal-age guardrail",
                    }
                )
        raise ValueError("No chronology-safe, fully quoted historical butterfly case was found")

    @staticmethod
    def _markdown(payload: dict[str, Any]) -> str:
        event = payload["signal"]
        risk = payload["risk"]
        costs = risk["costs"]
        structure = payload["structure"]
        chronology = payload["chronology"]
        diagnostics = risk["relative_fly_hedge_diagnostics"]
        breakeven = risk["relative_fly_cost_breakeven"]
        scenario_labels = {
            "underlying_down_1sigma": "Underlying down 1 sigma",
            "underlying_up_1sigma": "Underlying up 1 sigma",
            "parallel_vol_down_5pt": "Parallel volatility down 5 points",
            "parallel_vol_up_5pt": "Parallel volatility up 5 points",
            "one_day_carry": "One-day carry",
            "five_day_carry": "Five-day carry",
            "downside_stress_2sigma_vol_up_10pt_5d": (
                "Downside stress: -2 sigma, volatility +10 points, five days"
            ),
            "upside_stress_2sigma_vol_down_5pt_5d": (
                "Upside stress: +2 sigma, volatility -5 points, five days"
            ),
            "downside_gap_3sigma_vol_up_15pt_1d": (
                "Downside gap: -3 sigma, volatility +15 points, one day"
            ),
            "fly_rv_thesis_relative_1vol_min_norm": (
                "Relative fly: +1 residual point (minimum norm)"
            ),
            "fly_rv_thesis_relative_2vol_min_norm": (
                "Relative fly: +2 residual points (minimum norm)"
            ),
            "fly_rv_adverse_relative_1vol_min_norm": (
                "Relative fly: -1 residual point (minimum norm)"
            ),
        }
        lines = [
            "# Independent z-score execution mechanics drill",
            "",
            f"**{payload['assessment_status']} — WTI 60D versus 30D butterfly on "
            f"{event['event_date']}**",
            "",
            "This is a historical execution-feasibility calculation and static stress test. "
            "It is not an observed fill, realized return, strategy backtest, expected-return "
            "estimate, or order instruction.",
            "",
            "**Lineage boundary:** this case was selected by a historical RV residual "
            "z-score plus complete quote coverage. It was not selected or confirmed by "
            "the daily ML forecast, and feature importance was not used. Its sole purpose "
            "is to demonstrate listed mapping, execution-cost and risk mechanics.",
            "",
            "The receiver copy is deliberately distribution-safe: contract identifiers, "
            "row-level bid/ask prices, sizes and market-data timestamps are withheld. It "
            "retains generic listed-leg roles and non-reconstructable derived aggregates; "
            "the calculation code and validation tests remain inspectable.",
            "",
            "## Why this case",
            "",
            payload["selection"]["rule"],
            "",
            payload["selection"]["coverage_selection_disclosure"],
            "",
            "## Chronology and market read",
            "",
            f"- Signal date: `{chronology['signal_date']}`",
            f"- Signal-date chain/reference date: `{chronology['signal_date_chain_reference']}`",
            f"- Later quote-review date: `{chronology['quote_review_date']}`",
            f"- Signal age: {chronology['signal_age_business_days']} business sessions",
            f"- Internal chronology check: `{chronology['chronology_check']}`; exact "
            "market-data timestamps are withheld from this public artifact.",
            f"- Dislocation: z = {event['event_score']:.2f}; surface quality = "
            f"{event['quality_score']:.2f}",
            f"- Expression: long WTI 60D butterfly versus short WTI 30D butterfly "
            f"at historical beta {structure['hedge_beta']:.3f}.",
            "",
            "## Generic listed package",
            "",
            "| Role | Tenor | Option role | Side | Qty | Execution coefficient | Feature weight | Quote audit |",
            "|---|---:|---|---:|---:|---:|---:|---|",
        ]
        for leg in structure["listed_legs"]:
            side = "Buy" if leg["side"] > 0 else "Sell"
            lines.append(
                f"| {leg['role']} | {leg['tenor_bucket']} | "
                f"{str(leg['option_role']).replace('_', ' ').title()} | {side} | "
                f"{leg['quantity']} | {leg['unit_coefficient']:.0f} | "
                f"{leg['feature_definition_coefficient']:+.1f} | PASS (local) |"
            )
        lines.extend(
            [
                "",
                "The local audit used eight complete post-signal option BBOs and checked "
                "displayed touch size. Those market rows are not redistributed.",
                "",
                "## Cost, hedge and risk",
                "",
                f"- Quote-cross estimate: ${costs['estimated_quote_cross_cost_usd']:.2f}",
                f"- Options + futures fee estimate: ${costs['estimated_candidate_fees_usd']:.2f}",
                f"- Total estimated execution cost: ${costs['estimated_total_cost_usd']:.2f}",
                "- Normal butterfly convention: F = 0.5*(put25 IV + call25 IV) - "
                "0.5*(ATM put IV + ATM call IV); the integer 1:1:-1:-1 listed package "
                "represents two feature units.",
                "- Relative convention: dR = dF_target - beta*dF_benchmark; scenario "
                "target/benchmark moves use the disclosed minimum-norm allocation.",
                "- Hedge-ratio transparency: historical target-on-benchmark beta "
                f"{diagnostics['historical_target_on_benchmark_beta']:.3f}; "
                "executed integer-package shape beta "
                f"{diagnostics['executed_shape_beta']:.3f}; "
                "tracking error "
                f"{diagnostics['executed_shape_beta_minus_historical_beta']:+.3f}.",
                f"- Approximate normal residual-fly cost breakeven: "
                f"{breakeven['approximate_breakeven_relative_fly_vol_points']:.2f} "
                "vol points",
                f"- Net Greeks before futures hedge: delta {risk['net_greeks']['delta']:.1f}, "
                f"gamma {risk['net_greeks']['gamma']:.1f} delta units per $1 underlying move, "
                f"vega ${risk['net_greeks']['vega']:.1f} per volatility point, "
                f"theta ${risk['net_greeks']['theta']:.1f}/day",
                "",
                "| Futures hedge bucket | Contracts | Residual futures delta |",
                "|---|---:|---:|",
            ]
        )
        for hedge in risk["futures_hedges"]:
            lines.append(
                f"| {hedge['bucket']} | {hedge['contracts']} | "
                f"{hedge['residual_delta_contracts']:.3f} |"
            )
        lines.extend(
            [
                "",
                "## Sequential decision gates",
                "",
                "| # | Gate | Status | Evidence |",
                "|---:|---|---:|---|",
            ]
        )
        for sequence, gate in enumerate(payload["gate_assessment"], start=1):
            evidence = str(gate.get("evidence", "NOT_EVALUATED")).replace("|", "\\|")
            lines.append(
                f"| {sequence} | {str(gate['gate']).replace('_', ' ')} | "
                f"**{gate['status']}** | {evidence} |"
            )
        lines.extend(
            [
                "",
                "## Static decision-time scenarios",
                "",
                "| Scenario | Model change from mid | After estimated crossing and fees |",
                "|---|---:|---:|",
            ]
        )
        for row in risk["scenario_value_changes"]:
            scenario = scenario_labels.get(
                row["scenario"], str(row["scenario"]).replace("_", " ").title()
            )
            lines.append(
                f"| {scenario} | "
                f"${row['candidate_model_value_change_usd_from_mid']:.0f} | "
                f"${row['candidate_value_change_usd_after_estimated_costs']:.0f} |"
            )
        lines.extend(
            [
                "",
                "Scenario dollars are counterfactual model changes net of the derived aggregate "
                "crossing-cost and fee estimate. They are not fills, forecasts, expected P&L or "
                "observed trading results.",
                "",
                "## What still prevents execution",
                "",
                "The final PASS is a **thesis cost-recovery screen**, not a risk/reward claim. "
                "Signal persistence and entry fair value at the later quote-review date, the "
                "expected move distribution, win probability, required hit rate, stop/exit "
                "logic, deeper-book liquidity, impact, legging, dynamic hedging and desk-approved "
                "limits remain `NOT_EVALUATED`.",
                "",
                "## Decision",
                "",
                payload["decision"],
                "",
                f"**Next action:** {payload['next_action']}",
                "",
            ]
        )
        return "\n".join(lines)

    def run(self) -> dict[str, Any]:
        case, prior_rejections = self._find_case()
        event = case["event"]
        legs = case["legs"]
        risk = case["risk"]
        scenarios = self._scenarios(
            legs,
            risk.get("futures_hedges") or [],
            costs=risk.get("costs") if isinstance(risk.get("costs"), dict) else None,
            hedge_beta=float(case["hedge_beta"]),
        )
        shape_reference = next(
            (
                row
                for row in scenarios
                if row.get("scenario_family") == "RELATIVE_BUTTERFLY_SHAPE"
            ),
            None,
        )
        risk["relative_fly_hedge_diagnostics"] = (
            {
                "historical_target_on_benchmark_beta": shape_reference[
                    "target_on_benchmark_beta"
                ],
                "executed_shape_beta": shape_reference["executed_shape_beta"],
                "executed_shape_beta_minus_historical_beta": shape_reference[
                    "executed_shape_beta_minus_historical_beta"
                ],
                "signed_normal_fly_point_value_by_role_usd": shape_reference[
                    "signed_normal_fly_point_value_by_role_usd"
                ],
                "normal_fly_point_value_unit": shape_reference[
                    "normal_fly_point_value_unit"
                ],
                "interpretation": (
                    "Executed beta reflects integer listed packages; the difference from the "
                    "historical regression beta is residual common-shape exposure, not hidden "
                    "precision."
                ),
            }
            if shape_reference is not None
            else "NOT_EVALUATED"
        )
        one_point_shape = next(
            (
                row
                for row in scenarios
                if row["scenario"] == "fly_rv_thesis_relative_1vol_min_norm"
            ),
            None,
        )
        gross_one_point = (
            float(one_point_shape["candidate_model_value_change_usd_from_mid"])
            if one_point_shape is not None
            else math.nan
        )
        total_cost = risk.get("costs", {}).get("estimated_total_cost_usd")
        risk["relative_fly_cost_breakeven"] = {
            "gross_value_change_per_1vol_point_usd": gross_one_point,
            "gross_value_change_per_1_normal_residual_fly_vol_point_usd": gross_one_point,
            "estimated_execution_cost_usd": total_cost,
            "approximate_breakeven_relative_fly_vol_points": (
                float(total_cost) / gross_one_point
                if isinstance(total_cost, (int, float)) and gross_one_point > 0
                else "NOT_EVALUATED"
            ),
            "unit": "NORMAL_25_DELTA_BUTTERFLY_RESIDUAL_VOL_POINTS",
            "relative_fly_definition": "dR=dF_target-beta*dF_benchmark",
            "reference_scenario": "fly_rv_thesis_relative_1vol_min_norm",
            "target_benchmark_move_allocation": (
                "MINIMUM_EUCLIDEAN_NORM_SUBJECT_TO_RESIDUAL_MOVE"
            ),
            "interpretation": (
                "normal 25-delta butterfly residual repricing needed to recover estimated "
                "BBO crossing and fees along the disclosed minimum-norm target/benchmark "
                "path; not an expected return or fill forecast"
            ),
        }
        risk["static_expiry_payoff"] = self._static_expiry_payoff(legs)
        limits = self._evaluate_candidate_limits(risk, scenarios)
        cost_recovery = self._evaluate_relative_fly_cost_recovery(risk, scenarios)
        limits["thesis_cost_recovery"] = cost_recovery
        limits["expected_risk_reward"] = {
            "status": "NOT_EVALUATED",
            "reason": (
                "No expected move distribution, entry fair-value revalidation, win probability, "
                "stop or exit rule is asserted; these remain human and desk review questions."
            ),
        }
        limits["all_pass"] = bool(
            limits["all_pass"] and cost_recovery["status"] == "PASS"
        )
        risk["scenario_value_changes"] = scenarios
        risk["limits"] = limits
        status = "REVIEW_CANDIDATE" if limits["all_pass"] else "NO_TRADE"
        gates = [
            {
                "gate": "point_in_time_signal_and_strike_selection",
                "status": "PASS",
                "evidence": "actual settlement receive time; signal-date chain only",
            },
            {
                "gate": "later_post_signal_bbo_and_displayed_size",
                "status": "PASS",
                "evidence": (
                    "all required option BBOs are later than signal availability; no futures "
                    "execution quote is required because each delta hedge rounds to zero contracts"
                    if not any(int(hedge.get("contracts", 0)) for hedge in risk["futures_hedges"])
                    else "all required option and futures-hedge BBOs are later than signal availability"
                ),
            },
            {
                "gate": "illustrative_execution_cost_limit",
                **limits["cost"],
            },
            {"gate": "illustrative_greek_limits", **limits["greeks"]},
            {"gate": "illustrative_static_payoff_cap", **limits["static_payoff"]},
            {"gate": "illustrative_static_scenario_limit", **limits["scenario_loss"]},
            {"gate": "illustrative_thesis_cost_recovery", **cost_recovery},
        ]
        first_failure = next(
            (gate["gate"] for gate in gates if gate["status"] == "FAIL"), None
        )
        payload = {
            "artifact_scope": "HISTORICAL_POINT_IN_TIME_WORKED_CASE_NOT_BACKTEST",
            "assessment_status": status,
            "first_failed_gate": first_failure or "NONE",
            "decision": (
                "Eligible for human trader review after passing the explicitly illustrative "
                "work-sample feasibility and thesis-cost-recovery screens; expected risk/reward "
                "and execution authority are not established."
                if status == "REVIEW_CANDIDATE"
                else (
                    f"NO_TRADE at {first_failure}: the archived package does not recover "
                    "estimated execution cost under the two-normal-residual-vol-point thesis."
                    if first_failure == "illustrative_thesis_cost_recovery"
                    else f"NO_TRADE at {first_failure}; later decisions are not authorized."
                )
            ),
            "next_action": (
                "Human trader revalidates signal persistence and entry fair value, specifies the "
                "expected-move distribution and stop/exit logic, checks executable depth beyond "
                "top of book, and applies desk-approved limits before any order consideration."
                if status == "REVIEW_CANDIDATE"
                else (
                    "Seek a materially tighter listed package or document a pre-specified, "
                    "evidence-backed normal residual-fly move greater than the "
                    f"{risk['relative_fly_cost_breakeven']['approximate_breakeven_relative_fly_vol_points']:.2f}-vol "
                    "cost breakeven; do not loosen the guardrail after seeing the quotes."
                    if first_failure == "illustrative_thesis_cost_recovery"
                    else "Resolve the first failed gate before reconsidering the candidate."
                )
            ),
            "selection": {
                "rule": (
                    "Deterministic build rule: take the earliest chronological feature event "
                    "with |z| >= the configured threshold and passing surface quality, restrict "
                    "to a bounded butterfly expression, require an exact receive-time signal, "
                    "then use the first later cached BBO no more than five business sessions "
                    "away that contains every signal-date-selected option and futures symbol."
                ),
                "uses_future_return_markout_or_realized_performance": False,
                "coverage_selection_disclosure": (
                    "The example is selected for complete local quote coverage and explanatory "
                    "breadth, not for a favorable later outcome. It is therefore pedagogical, "
                    "not a representative or unbiased performance sample."
                ),
                "prior_candidates_rejected_for_coverage_or_chronology": len(prior_rejections),
                "prior_rejection_log": prior_rejections,
            },
            "chronology": {
                "signal_available_at": case["signal_available_at"],
                "strike_selection_snapshot": case["signal_chain_date"],
                "quote_window_start": case["quote_window_start"],
                "quote_window_end": case["quote_window_end"],
                "signal_age_business_days": case["signal_age_business_days"],
                "chronology_rule": (
                    "strikes selected from the signal-date chain; all BBO timestamps are strictly "
                    "later than the verified input receive timestamp"
                ),
            },
            "signal": {
                "event_id": str(event["event_id"]),
                "event_date": pd.Timestamp(event["event_date"]).date().isoformat(),
                "feature": str(event["feature"]),
                "event_score": float(event["event_score"]),
                "quality_score": float(event["quality_score"]),
                "direction": "LONG_FEATURE" if float(event["event_score"]) < 0 else "SHORT_FEATURE",
                "interpretation": _research_hypothesis(
                    str(event["feature"]), float(event["event_score"])
                ),
            },
            "structure": {
                "expression": "vega-scaled target-tenor butterfly versus historical beta hedge tenor",
                "normal_butterfly_definition": (
                    "F=0.5*(put25_iv+call25_iv)-0.5*(atm_put_iv+atm_call_iv)"
                ),
                "listed_integer_package_coefficients": [1, 1, -1, -1],
                "listed_package_normal_butterfly_feature_units": 2.0,
                "relative_fly_definition": "R=F_target-beta*F_benchmark",
                "benchmark_feature": case["benchmark_feature"],
                "hedge_beta": case["hedge_beta"],
                "hedge_correlation": case["hedge_correlation"],
                "strike_selection_information_set": "SIGNAL_DATE_ONLY",
                "quantity_sizing_information_set": "LATER_POST_SIGNAL_BBO",
                "listed_legs": legs,
            },
            "gate_assessment": gates,
            "risk": risk,
            "realized_performance": {
                "evaluation_status": "NOT_EVALUATED_BY_DESIGN",
                "reason": "no fill, exit, markout or future return is consulted",
            },
        }
        public_payload = build_public_worked_case_payload(_json_ready(payload))
        _json_dump(public_payload, self.config.paths.outputs / "historical_worked_case.json")
        return {
            "assessment_status": status,
            "event_id": payload["signal"]["event_id"],
            "listed_legs": len(legs),
            "estimated_total_cost_usd": risk["costs"]["estimated_total_cost_usd"],
            "worst_static_scenario_usd": limits["scenario_loss"]["worst_value_change_usd"],
            "json": "outputs/historical_worked_case.json",
        }


class CandidateFeasibilityAuditEngine(TradeCardEngine):
    """Audit whether historical feature candidates could reach trader review.

    The audit stops at point-in-time quotes, costs, Greeks and candidate scenarios. It
    contains no position-lifecycle or strategy-performance path.
    """

    def run(self, *, max_events: int | None = None) -> dict[str, Any]:
        required = {
            "events": self.config.paths.processed / "feature_events.parquet",
            "features": self.config.paths.processed / "feature_matrix.parquet",
            "chain": self.config.paths.processed / "option_chain.parquet",
            "markouts": self.config.paths.processed / "markouts.parquet",
        }
        missing = [name for name, path in required.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Run prior pipeline stages first; missing {missing}")

        events = pd.read_parquet(required["events"])
        features = pd.read_parquet(required["features"])
        chain = pd.read_parquet(required["chain"])
        markouts = pd.read_parquet(required["markouts"])
        events["event_date"] = pd.to_datetime(events["event_date"])
        chain["analysis_date"] = pd.to_datetime(chain["analysis_date"])
        markouts["event_date"] = pd.to_datetime(markouts["event_date"])
        markouts["future_observation_date"] = pd.to_datetime(markouts["future_observation_date"])

        candidates = events.sort_values(["event_date", "event_id"])
        latest = events["event_date"].max()
        audit_months = int(self.config.candidate_assessment["feasibility_audit_months"])
        cutoff = latest - pd.DateOffset(months=audit_months)
        candidates = candidates[candidates["event_date"].ge(cutoff)]
        default_limit = int(self.config.candidate_assessment["feasibility_audit_max_events"])
        limit = max_events or default_limit
        candidates = candidates.head(limit)

        prepared: list[dict[str, Any]] = []
        symbols_by_date: dict[str, set[str]] = {}
        event_threshold = float(self.config.signals["event_threshold_z"])
        quality_floor = float(self.config.surface["min_quality_for_signal"])
        for selection_order, (_, event) in enumerate(candidates.iterrows(), start=1):
            analysis_date = pd.Timestamp(event["event_date"])
            date_key = analysis_date.date().isoformat()
            feature = str(event["feature"])
            quote_window_end = pd.Timestamp(
                f"{date_key}T{self.config.data['bbo_window_end_utc']}:00Z"
            )
            available_at = settlement_signal_available_at(self.config, analysis_date)
            timing_reason = _timing_rejection(available_at, quote_window_end)
            score = float(event["event_score"])
            quality_score = float(event.get("quality_score", 0.0) or 0.0)
            feature_reason = (
                None
                if abs(score) >= event_threshold
                else f"feature |z|={abs(score):.2f} below {event_threshold:.2f}"
            )
            quality_reason = (
                None
                if quality_score >= quality_floor
                else f"surface quality {quality_score:.2f} below {quality_floor:.2f}"
            )
            chronology_code = (
                "UNVERIFIABLE_SIGNAL_AVAILABILITY"
                if available_at is None
                else "SIGNAL_NOT_BEFORE_WINDOW_END"
                if timing_reason
                else "PASS"
            )
            initial_reasons = [
                reason for reason in (feature_reason, quality_reason, timing_reason) if reason
            ]
            item: dict[str, Any] = {
                "selection_order": selection_order,
                "event_id": event["event_id"],
                "candidate_date": analysis_date,
                "feature": feature,
                "feature_score": score,
                "quality_score": quality_score,
                "signal_available_at": available_at,
                "quote_window_end": quote_window_end,
                "timing_reason": timing_reason,
                "chronology_code": chronology_code,
                "feature_gate": "PASS" if feature_reason is None else "FAIL",
                "quality_gate": "PASS" if quality_reason is None else "FAIL",
                "chronology_gate": "PASS" if timing_reason is None else "FAIL",
                "rejection_reasons": initial_reasons,
                "legs": [],
            }
            if initial_reasons:
                prepared.append(item)
                continue
            try:
                date_chain = chain[chain["analysis_date"].eq(analysis_date)]
                benchmark, beta, correlation = choose_benchmark(
                    feature,
                    features,
                    analysis_date,
                    int(self.config.signals["training_observations"]),
                )
                target_rows = select_structure(date_chain, feature)
                benchmark_rows = select_structure(date_chain, benchmark)
                direction = -1 if score > 0 else 1
                legs = self._size_structures(
                    target_rows,
                    benchmark_rows,
                    direction,
                    beta,
                )
                contract_reasons = _contract_gate_reasons(legs, analysis_date, self.config)
                if contract_reasons:
                    item["rejection_reasons"] = contract_reasons
                    item["contract_gate"] = "FAIL"
                    prepared.append(item)
                    continue
                item.update(
                    {
                        "benchmark_feature": benchmark,
                        "hedge_beta": beta,
                        "hedge_correlation": correlation,
                        "legs": legs,
                        "contract_gate": "PASS",
                    }
                )
                symbols_by_date.setdefault(date_key, set()).update(
                    leg["raw_symbol"] for leg in legs
                )
                symbols_by_date[date_key].update(leg["underlying"] for leg in legs)
            except ValueError as exc:
                item["rejection_reasons"] = [str(exc)]
                item["contract_gate"] = "FAIL"
            prepared.append(item)

        quote_cache: dict[str, pd.DataFrame] = {}
        for index, (date_key, symbols) in enumerate(sorted(symbols_by_date.items()), start=1):
            try:
                quote_cache[date_key] = self._download_bbo(date_key, sorted(symbols))
            except RuntimeError as exc:
                # A cache miss is a candidate-level quote failure, not permission to
                # contact an external service and not a reason to abort the full audit.
                LOGGER.warning("BBO unavailable for %s: %s", date_key, exc)
                quote_cache[date_key] = pd.DataFrame()
            LOGGER.info(
                "candidate feasibility BBO progress: %s/%s (%s)",
                index,
                len(symbols_by_date),
                date_key,
            )

        rows: list[dict[str, Any]] = []
        details: list[dict[str, Any]] = []
        limit_profile = self.config.candidate_assessment.get("candidate_risk_limits") or {}
        for item in prepared:
            analysis_date = pd.Timestamp(item["candidate_date"])
            date_key = analysis_date.date().isoformat()
            score = float(item["feature_score"])
            quality_score = float(item["quality_score"])
            legs = list(item.get("legs") or [])
            reasons: list[str] = []
            gates: list[dict[str, str]] = []
            first_failed_gate: str | None = None

            def add_gate(
                gate: str,
                passed: bool,
                evidence: str,
                gate_rows: list[dict[str, str]] = gates,
                rejection_reasons: list[str] = reasons,
            ) -> str:
                nonlocal first_failed_gate
                if first_failed_gate is not None:
                    status = "NOT_EVALUATED"
                    detail = f"not reached after {first_failed_gate} failed"
                else:
                    status = "PASS" if passed else "FAIL"
                    detail = evidence
                    if not passed:
                        first_failed_gate = gate
                        rejection_reasons.append(f"{gate}: {evidence}")
                gate_rows.append({"gate": gate, "status": status, "evidence": detail})
                return status

            feature_status = add_gate(
                "feature_dislocation",
                item["feature_gate"] == "PASS",
                f"|z|={abs(score):.2f} versus {event_threshold:.2f}",
            )
            quality_status = add_gate(
                "surface_quality",
                item["quality_gate"] == "PASS",
                f"quality={quality_score:.2f} versus {quality_floor:.2f}",
            )
            chronology_status = add_gate(
                "signal_before_quote_window_end",
                item["chronology_gate"] == "PASS",
                item.get("timing_reason") or "signal availability precedes quote-window end",
            )
            contract_status = add_gate(
                "listed_contracts_and_conventions",
                item.get("contract_gate") == "PASS" and bool(legs),
                (
                    "actual listed strikes, active definition snapshot, currency, American-style "
                    "CFI, multiplier and tick metadata verified"
                    if item.get("contract_gate") == "PASS" and legs
                    else "; ".join(
                        item.get("rejection_reasons") or ["listed structure unavailable"]
                    )
                ),
            )

            quote_reasons: list[str] = []
            quotes_complete = False
            if first_failed_gate is None:
                legs, quote_reasons = self._attach_quotes_and_risk(
                    legs,
                    quote_cache.get(date_key, pd.DataFrame()),
                    item["quote_window_end"],
                    pd.Timestamp(item["signal_available_at"]),
                )
                quotes_complete = bool(legs) and all("quote_touch_price" in leg for leg in legs)
            quote_status = add_gate(
                "post_signal_quotes_and_liquidity",
                quotes_complete and not quote_reasons,
                (
                    "complete post-signal BBO, quote age, width and displayed size pass"
                    if quotes_complete and not quote_reasons
                    else "; ".join(quote_reasons or ["complete post-signal quotes unavailable"])
                ),
            )

            risk = _risk_not_evaluated(
                f"not reached after {first_failed_gate} failed"
                if first_failed_gate
                else "candidate risk package unavailable"
            )
            scenarios: list[dict[str, Any]] = []
            if first_failed_gate is None:
                risk = self._aggregate_risk(legs)

            costs = risk.get("costs") if isinstance(risk.get("costs"), dict) else {}
            total_cost = costs.get("estimated_total_cost_usd")
            max_cost = limit_profile.get("max_total_cost_usd")
            cost_passed = (
                isinstance(total_cost, (int, float))
                and max_cost is not None
                and float(total_cost) <= float(max_cost)
            )
            cost_evidence = (
                f"estimated total cost {float(total_cost):.2f} <= {float(max_cost):.2f} USD"
                if cost_passed
                else "approved fee schedule and maximum total cost are not configured"
                if max_cost is None or not isinstance(total_cost, (int, float))
                else f"estimated total cost {float(total_cost):.2f} exceeds {float(max_cost):.2f} USD"
            )
            cost_status = add_gate("fees_and_cost_limit", cost_passed, cost_evidence)

            greek_passed = True
            greek_evidence: list[str] = []
            max_delta = limit_profile.get("max_abs_residual_delta_contracts")
            greek_limits = limit_profile.get("max_abs_net_greeks_by_asset") or {}
            if first_failed_gate is None:
                if max_delta is None or not greek_limits:
                    greek_passed = False
                    greek_evidence.append(
                        "approved residual-delta and per-asset Greek limits are not configured"
                    )
                else:
                    for hedge in risk.get("futures_hedges") or []:
                        residual = abs(float(hedge["residual_delta_contracts"]))
                        if residual > float(max_delta):
                            greek_passed = False
                            greek_evidence.append(
                                f"residual delta {residual:.2f} {hedge['asset']} futures exceeds "
                                f"{float(max_delta):.2f}"
                            )
                    for asset, values in (risk.get("net_greeks_by_asset") or {}).items():
                        asset_limits = greek_limits.get(asset) or {}
                        for greek in ("gamma", "vega", "theta", "vanna", "volga"):
                            limit_value = asset_limits.get(greek)
                            if limit_value is None:
                                greek_passed = False
                                greek_evidence.append(f"approved {asset} {greek} limit is missing")
                            elif abs(float(values[greek])) > float(limit_value):
                                greek_passed = False
                                greek_evidence.append(
                                    f"absolute {asset} {greek} exceeds {float(limit_value):.4g}"
                                )
            greek_status = add_gate(
                "greek_limits",
                greek_passed,
                "; ".join(greek_evidence) or "all approved per-asset Greek limits pass",
            )

            max_scenario_loss = limit_profile.get("max_scenario_loss_usd")
            scenario_passed = False
            scenario_evidence = "approved candidate scenario-loss limit is not configured"
            if first_failed_gate is None:
                scenarios = self._scenarios(legs)
                if max_scenario_loss is not None and scenarios:
                    worst = min(
                        float(row["candidate_value_change_usd_after_quote_touch"])
                        for row in scenarios
                    )
                    scenario_passed = worst >= -float(max_scenario_loss)
                    scenario_evidence = (
                        f"worst candidate value change {worst:.2f} USD versus "
                        f"-{float(max_scenario_loss):.2f} USD limit"
                    )
            scenario_status = add_gate("scenario_loss_limit", scenario_passed, scenario_evidence)

            assessment_status = (
                "REVIEW_CANDIDATE"
                if gates and all(gate["status"] == "PASS" for gate in gates)
                else "NO_TRADE"
            )
            if assessment_status == "NO_TRADE" and first_failed_gate is None:
                raise AssertionError("NO_TRADE must identify a first failed gate")

            history = markouts[
                markouts["feature"].eq(item["feature"])
                & markouts["horizon_observations"].eq(1)
                & markouts["future_observation_date"].le(analysis_date)
            ]
            historical_markout = (
                float(history["markout_vol_points"].median())
                if not history.empty
                else "NOT_EVALUATED"
            )

            risk_status = (
                "NOT_EVALUATED"
                if quote_status != "PASS"
                else "PASS"
                if all(status == "PASS" for status in (cost_status, greek_status, scenario_status))
                else "FAIL"
            )
            risk["evaluation_status"] = risk_status
            if risk_status == "NOT_EVALUATED":
                risk["reason"] = f"not reached after {first_failed_gate} failed"
            else:
                risk["reason"] = (
                    "all approved candidate limits pass"
                    if risk_status == "PASS"
                    else f"candidate risk assessment stopped at {first_failed_gate}"
                )
                risk["limits"] = {
                    "cost": cost_status,
                    "greeks": greek_status,
                    "scenario_loss": scenario_status,
                }
            if cost_status != "PASS" and isinstance(risk.get("net_greeks"), dict):
                risk["net_greeks"] = "NOT_EVALUATED"
                risk["net_greeks_by_asset"] = "NOT_EVALUATED"
                risk["futures_hedges"] = "NOT_EVALUATED"
            risk["scenario_value_changes"] = (
                scenarios if scenario_status in {"PASS", "FAIL"} else "NOT_EVALUATED"
            )

            row = {
                "selection_order": item["selection_order"],
                "event_id": item["event_id"],
                "candidate_date": analysis_date,
                "feature": item["feature"],
                "feature_score": score,
                "quality_score": quality_score,
                "signal_available_at": item["signal_available_at"],
                "quote_window_end": item["quote_window_end"],
                "chronology_code": item["chronology_code"],
                "assessment_status": assessment_status,
                "rejection_reasons": "; ".join(reasons),
                "first_failed_gate": first_failed_gate or "NOT_EVALUATED",
                "feature_gate": feature_status,
                "quality_gate": quality_status,
                "chronology_gate": chronology_status,
                "contract_gate": contract_status,
                "quote_gate": quote_status,
                "cost_gate": cost_status,
                "greek_gate": greek_status,
                "scenario_gate": scenario_status,
                "risk_evaluation": risk_status,
            }
            rows.append(row)
            contract_evidence = next(
                gate["evidence"]
                for gate in gates
                if gate["gate"] == "listed_contracts_and_conventions"
            )
            quote_evidence = next(
                gate["evidence"]
                for gate in gates
                if gate["gate"] == "post_signal_quotes_and_liquidity"
            )
            structure_payload: dict[str, Any] = (
                {
                    "evaluation_status": contract_status,
                    "benchmark_feature": item.get("benchmark_feature", "NOT_EVALUATED"),
                    "hedge_beta": _finite_or_not_evaluated(item.get("hedge_beta")),
                    "hedge_correlation": _finite_or_not_evaluated(item.get("hedge_correlation")),
                    "listed_legs": legs,
                }
                if contract_status == "PASS"
                else {
                    "evaluation_status": "FAIL",
                    "reason": contract_evidence,
                    "listed_legs": [],
                }
                if contract_status == "FAIL"
                else _not_evaluated(f"not reached after {first_failed_gate} failed")
            )
            quotes_payload: dict[str, Any] = (
                {"evaluation_status": "PASS", "listed_legs": legs}
                if quote_status == "PASS"
                else {
                    "evaluation_status": "FAIL",
                    "reason": quote_evidence,
                    "listed_legs": legs,
                }
                if quote_status == "FAIL"
                else _not_evaluated(f"not reached after {first_failed_gate} failed")
            )
            details.append(
                {
                    **row,
                    "assessment_scope": "FEATURE_BASED_TRADE_CANDIDATE_NOT_STRATEGY_BACKTEST",
                    "research_hypothesis": _research_hypothesis(str(item["feature"]), score),
                    "gate_assessment": gates,
                    "historical_feature_context": {
                        "available_observations": len(history),
                        "median_direction_adjusted_markout_vol_points": historical_markout,
                        "interpretation": (
                            "settlement feature-behaviour context only; never monetized, never "
                            "a cost gate, and not an expected trade return"
                        ),
                    },
                    "listed_structure": structure_payload,
                    "quotes_and_liquidity": quotes_payload,
                    "risk": risk,
                }
            )

        result = pd.DataFrame(rows)
        if not result.empty:
            result = result.sort_values("selection_order")
        _atomic_parquet(
            result,
            self.config.paths.processed / "candidate_feasibility_audit.parquet",
        )
        _json_dump(
            details,
            self.config.paths.outputs / "candidate_feasibility_details.json",
        )

        chronology_failures = int(
            result.get("chronology_gate", pd.Series(dtype=str)).eq("FAIL").sum()
        )
        review_candidates = int(
            result.get("assessment_status", pd.Series(dtype=str)).eq("REVIEW_CANDIDATE").sum()
        )
        no_trade = int(len(result) - review_candidates)
        summary = {
            "audit_scope": "HISTORICAL_QUOTE_FEASIBILITY_NOT_STRATEGY_BACKTEST",
            "strategy_backtest": False,
            "assessment_status": ("REVIEW_CANDIDATE" if review_candidates else "NO_TRADE"),
            "audit_completed": True,
            "decision_use": (
                "Test whether feature-ranked candidates reach chronology, quote and risk "
                "review; this artifact reports candidate feasibility only."
            ),
            "selection_rule": (
                f"first {limit} point-in-time feature-event candidate snapshots after "
                f"{cutoff.date()}, chronologically ordered; assessment stops at the first "
                "failed gate"
            ),
            "candidates": len(result),
            "review_candidates": review_candidates,
            "no_trade": no_trade,
            "chronology_failures": chronology_failures,
            "first_failed_gate_counts": dict(
                result.get("first_failed_gate", pd.Series(dtype=str)).value_counts()
            ),
        }
        _json_dump(
            summary,
            self.config.paths.outputs / "candidate_feasibility_summary.json",
        )
        return summary
