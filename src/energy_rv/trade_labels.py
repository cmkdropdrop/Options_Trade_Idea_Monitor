from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ONE_VOLATILITY_POINT = 0.01

SUPPORTED_FAMILIES = (
    "atm_straddle",
    "risk_reversal_25d",
    "butterfly_25d",
    "put_wing_10d_25d",
    "atm_calendar_30x90",
)


@dataclass(frozen=True)
class TradeLabelSettings:
    """Frozen measurement rules for daily, network-free option-trade labels.

    The signal snapshot is never an entry snapshot.  Contracts are selected at
    ``t`` and remain fixed; the earliest entry is the next date for which both
    option and futures snapshots exist.  ``horizons`` count sessions *after*
    that delayed entry.
    """

    horizons: tuple[int, ...] = (3, 5)
    families: tuple[str, ...] = SUPPORTED_FAMILIES
    tenors: tuple[int, ...] = (30, 60, 90)
    calendar_near_tenor: int = 30
    calendar_far_tenor: int = 90
    calendar_label_tenor: int = 60
    option_fee_per_contract: float = 1.50
    futures_fee_per_contract: float = 1.25

    def __post_init__(self) -> None:
        if not self.horizons or any(int(value) <= 0 for value in self.horizons):
            raise ValueError("horizons must contain positive session counts")
        unknown = sorted(set(self.families) - set(SUPPORTED_FAMILIES))
        if unknown:
            raise ValueError(f"unsupported trade-label families: {unknown}")
        if not self.tenors or any(int(value) <= 0 for value in self.tenors):
            raise ValueError("tenors must contain positive day counts")
        if self.calendar_near_tenor >= self.calendar_far_tenor:
            raise ValueError("calendar near tenor must be shorter than far tenor")
        if self.option_fee_per_contract < 0 or self.futures_fee_per_contract < 0:
            raise ValueError("fees cannot be negative")


@dataclass(frozen=True)
class StructureLeg:
    raw_symbol: str
    asset: str
    underlying: str
    coefficient: float
    contract_size: float
    signal_expiration: pd.Timestamp

    def public_record(self) -> dict[str, Any]:
        return {
            "raw_symbol": self.raw_symbol,
            "asset": self.asset,
            "underlying": self.underlying,
            "coefficient": self.coefficient,
            "contract_size": self.contract_size,
            "signal_expiration": self.signal_expiration.isoformat(),
        }


@dataclass(frozen=True)
class _SimulationResult:
    pnl_usd: float
    hedge_rebalances: int


_OPTION_COLUMNS = {
    "analysis_date",
    "raw_symbol",
    "asset",
    "instrument_class",
    "strike_price",
    "expiration",
    "dte",
    "futures_price",
    "underlying",
    "unit_of_measure_qty",
    "bid",
    "ask",
    "mid",
    "delta",
    "vega",
}
_FUTURES_COLUMNS = {"analysis_date", "raw_symbol", "bid", "ask", "mid"}


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _normalise_snapshots(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["analysis_date"] = pd.to_datetime(output["analysis_date"]).dt.normalize()
    output["raw_symbol"] = output["raw_symbol"].astype(str)
    if "expiration" in output:
        output["expiration"] = pd.to_datetime(output["expiration"])
    return output


def _by_date(frame: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
    return {
        pd.Timestamp(date): group.set_index("raw_symbol", drop=False)
        for date, group in frame.groupby("analysis_date", sort=True)
    }


def _one_row(frame: pd.DataFrame, symbol: str) -> pd.Series:
    if symbol not in frame.index:
        raise ValueError(f"fixed symbol {symbol} is unavailable")
    row = frame.loc[symbol]
    if isinstance(row, pd.DataFrame):
        raise ValueError(f"fixed symbol {symbol} is duplicated in one snapshot")
    return row


def _finite_quote(row: pd.Series) -> bool:
    values = [row.get("bid"), row.get("ask"), row.get("mid")]
    return bool(
        all(isinstance(value, (int, float, np.number)) and np.isfinite(value) for value in values)
        and float(row["bid"]) >= 0.0
        and float(row["ask"]) > float(row["bid"])
        and float(row["bid"]) <= float(row["mid"]) <= float(row["ask"])
    )


def _normalised_delta(value: Any) -> float:
    delta = float(value)
    return delta / 100.0 if abs(delta) > 2.0 else delta


def _expiry_for_tenor(options: pd.DataFrame, asset: str, tenor: int) -> pd.DataFrame:
    sample = options[options["asset"].eq(asset)].copy()
    if sample.empty:
        raise ValueError(f"no signal-date options for {asset}")
    dtes = sample.groupby("expiration")["dte"].median()
    expiration = (dtes - int(tenor)).abs().idxmin()
    return sample[sample["expiration"].eq(expiration)].copy()


def _select_delta(options: pd.DataFrame, kind: str, target: float) -> pd.Series:
    sample = options[options["instrument_class"].eq(kind)].copy()
    sample = sample[
        pd.to_numeric(sample["delta"], errors="coerce").notna()
        & pd.to_numeric(sample["vega"], errors="coerce").gt(0)
    ]
    if sample.empty:
        raise ValueError(f"no {kind} option with usable delta and vega")
    distance = sample["delta"].map(_normalised_delta).abs().sub(float(target)).abs()
    return sample.loc[distance.idxmin()]


def _select_atm_pair(options: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    calls = options[options["instrument_class"].eq("C")]
    puts = options[options["instrument_class"].eq("P")]
    shared = sorted(set(calls["strike_price"]).intersection(puts["strike_price"]))
    if not shared:
        raise ValueError("no common ATM put/call strike")
    future = float(pd.to_numeric(options["futures_price"], errors="coerce").median())
    if not np.isfinite(future) or future <= 0:
        raise ValueError("signal-date futures price is invalid")
    strike = min(shared, key=lambda value: abs(math.log(float(value) / future)))
    call = calls[calls["strike_price"].eq(strike)].iloc[0]
    put = puts[puts["strike_price"].eq(strike)].iloc[0]
    if not all(np.isfinite([call["delta"], put["delta"], call["vega"], put["vega"]])):
        call = _select_delta(options, "C", 0.50)
        put = _select_delta(options, "P", 0.50)
    return call, put


def _leg(row: pd.Series, coefficient: float) -> StructureLeg:
    contract_size = float(row["unit_of_measure_qty"])
    if not np.isfinite(contract_size) or contract_size <= 0:
        raise ValueError(f"invalid contract size for {row['raw_symbol']}")
    return StructureLeg(
        raw_symbol=str(row["raw_symbol"]),
        asset=str(row["asset"]),
        underlying=str(row["underlying"]),
        coefficient=float(coefficient),
        contract_size=contract_size,
        signal_expiration=pd.Timestamp(row["expiration"]),
    )


def _vega_balanced(rows: Sequence[tuple[pd.Series, float]]) -> tuple[StructureLeg, ...]:
    raw: list[tuple[pd.Series, float]] = []
    for row, target_vega in rows:
        # The source Black-76 vega is dPrice/dVolDecimal.  Convert it to
        # dollars per one IV percentage point before naming or normalising it.
        dollar_vega = (
            float(row["vega"])
            * float(row["unit_of_measure_qty"])
            * _ONE_VOLATILITY_POINT
        )
        if not np.isfinite(dollar_vega) or dollar_vega <= 0:
            raise ValueError(f"invalid signal-date vega for {row['raw_symbol']}")
        raw.append((row, float(target_vega) / dollar_vega))
    scale = max(abs(coefficient) for _, coefficient in raw)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("structure has no gross signal-date vega")
    return tuple(_leg(row, coefficient / scale) for row, coefficient in raw)


def select_signal_structure(
    signal_options: pd.DataFrame,
    *,
    family: str,
    asset: str,
    tenor: int,
    calendar_near_tenor: int = 30,
    calendar_far_tenor: int = 90,
) -> tuple[StructureLeg, ...]:
    """Select symbols and coefficients from the signal-date information set only."""
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"unsupported trade-label family {family}")
    if family == "atm_calendar_30x90":
        near = _expiry_for_tenor(signal_options, asset, calendar_near_tenor)
        far = _expiry_for_tenor(signal_options, asset, calendar_far_tenor)
        if pd.Timestamp(near["expiration"].iloc[0]) == pd.Timestamp(far["expiration"].iloc[0]):
            raise ValueError("calendar near and far tenors map to the same listed expiry")
        near_call, near_put = _select_atm_pair(near)
        far_call, far_put = _select_atm_pair(far)
        legs = _vega_balanced(
            ((near_call, -0.5), (near_put, -0.5), (far_call, 0.5), (far_put, 0.5))
        )
    else:
        expiry = _expiry_for_tenor(signal_options, asset, tenor)
        atm_call, atm_put = _select_atm_pair(expiry)
        if family == "atm_straddle":
            legs = (_leg(atm_call, 1.0), _leg(atm_put, 1.0))
        else:
            call25 = _select_delta(expiry, "C", 0.25)
            put25 = _select_delta(expiry, "P", 0.25)
            if family == "risk_reversal_25d":
                legs = _vega_balanced(((put25, 1.0), (call25, -1.0)))
            elif family == "butterfly_25d":
                legs = _vega_balanced(
                    ((call25, 0.5), (put25, 0.5), (atm_call, -0.5), (atm_put, -0.5))
                )
            elif family == "put_wing_10d_25d":
                put10 = _select_delta(expiry, "P", 0.10)
                legs = _vega_balanced(((put10, 1.0), (put25, -1.0)))
            else:  # pragma: no cover - guarded by SUPPORTED_FAMILIES
                raise ValueError(f"unimplemented trade-label family {family}")
    symbols = [leg.raw_symbol for leg in legs]
    if len(symbols) != len(set(symbols)):
        raise ValueError("signal-date structure contains duplicate option symbols")
    return legs


def _option_rows(frame: pd.DataFrame, legs: Sequence[StructureLeg]) -> dict[str, pd.Series]:
    rows: dict[str, pd.Series] = {}
    for leg in legs:
        row = _one_row(frame, leg.raw_symbol)
        if not _finite_quote(row):
            raise ValueError(f"invalid option BBO for fixed symbol {leg.raw_symbol}")
        if not all(np.isfinite([row.get("delta", math.nan), row.get("vega", math.nan)])):
            raise ValueError(f"missing delta or vega for fixed symbol {leg.raw_symbol}")
        rows[leg.raw_symbol] = row
    return rows


def _futures_rows(
    frame: pd.DataFrame, underlyings: Iterable[str]
) -> dict[str, pd.Series]:
    rows: dict[str, pd.Series] = {}
    for underlying in sorted(set(underlyings)):
        row = _one_row(frame, underlying)
        if not _finite_quote(row):
            raise ValueError(f"invalid futures BBO for {underlying}")
        rows[underlying] = row
    return rows


def _target_hedges(
    legs: Sequence[StructureLeg], option_rows: dict[str, pd.Series], direction: int
) -> dict[str, float]:
    deltas: dict[str, float] = {}
    contract_sizes: dict[str, float] = {}
    for leg in legs:
        units = int(direction) * leg.coefficient
        delta = _normalised_delta(option_rows[leg.raw_symbol]["delta"])
        deltas[leg.underlying] = (
            deltas.get(leg.underlying, 0.0) + units * delta * leg.contract_size
        )
        previous = contract_sizes.setdefault(leg.underlying, leg.contract_size)
        if not math.isclose(previous, leg.contract_size, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"inconsistent contract size for underlying {leg.underlying}")
    return {
        underlying: -delta / contract_sizes[underlying]
        for underlying, delta in deltas.items()
    }


def _simulate_direction(
    legs: Sequence[StructureLeg],
    path_dates: Sequence[pd.Timestamp],
    option_by_date: dict[pd.Timestamp, pd.DataFrame],
    futures_by_date: dict[pd.Timestamp, pd.DataFrame],
    *,
    direction: int,
    option_fee_per_contract: float,
    futures_fee_per_contract: float,
) -> _SimulationResult:
    if direction not in {-1, 1}:
        raise ValueError("direction must be -1 or +1")
    if len(path_dates) < 2:
        raise ValueError("a trade path requires entry and at least one later session")
    entry_date = pd.Timestamp(path_dates[0])
    entry_options = _option_rows(option_by_date[entry_date], legs)
    underlyings = {leg.underlying for leg in legs}
    entry_futures = _futures_rows(futures_by_date[entry_date], underlyings)

    entry_fills: dict[str, float] = {}
    option_fees = 0.0
    for leg in legs:
        units = direction * leg.coefficient
        row = entry_options[leg.raw_symbol]
        entry_fills[leg.raw_symbol] = float(row["ask"] if units > 0 else row["bid"])
        option_fees += 2.0 * abs(units) * option_fee_per_contract

    hedge = _target_hedges(legs, entry_options, direction)
    futures_pnl = 0.0
    futures_cost = 0.0
    for underlying, contracts in hedge.items():
        row = entry_futures[underlying]
        contract_size = next(
            leg.contract_size for leg in legs if leg.underlying == underlying
        )
        futures_cost += abs(contracts) * (
            0.5 * float(row["ask"] - row["bid"]) * contract_size
            + futures_fee_per_contract
        )

    previous_futures = entry_futures
    hedge_rebalances = 0
    final_mark = math.nan
    for step, date in enumerate(path_dates[1:], start=1):
        date = pd.Timestamp(date)
        option_rows = _option_rows(option_by_date[date], legs)
        futures_rows = _futures_rows(futures_by_date[date], underlyings)
        for underlying, contracts in hedge.items():
            contract_size = next(
                leg.contract_size for leg in legs if leg.underlying == underlying
            )
            futures_pnl += contracts * contract_size * (
                float(futures_rows[underlying]["mid"])
                - float(previous_futures[underlying]["mid"])
            )

        option_pnl = 0.0
        for leg in legs:
            units = direction * leg.coefficient
            row = option_rows[leg.raw_symbol]
            liquidation = float(row["bid"] if units > 0 else row["ask"])
            option_pnl += units * leg.contract_size * (
                liquidation - entry_fills[leg.raw_symbol]
            )

        close_hedge_cost = 0.0
        for underlying, contracts in hedge.items():
            row = futures_rows[underlying]
            contract_size = next(
                leg.contract_size for leg in legs if leg.underlying == underlying
            )
            close_hedge_cost += abs(contracts) * (
                0.5 * float(row["ask"] - row["bid"]) * contract_size
                + futures_fee_per_contract
            )
        final_mark = option_pnl + futures_pnl - futures_cost - close_hedge_cost - option_fees

        if step < len(path_dates) - 1:
            new_hedge = _target_hedges(legs, option_rows, direction)
            for underlying in underlyings:
                adjustment = new_hedge.get(underlying, 0.0) - hedge.get(underlying, 0.0)
                row = futures_rows[underlying]
                contract_size = next(
                    leg.contract_size for leg in legs if leg.underlying == underlying
                )
                futures_cost += abs(adjustment) * (
                    0.5 * float(row["ask"] - row["bid"]) * contract_size
                    + futures_fee_per_contract
                )
            hedge = new_hedge
            hedge_rebalances += 1
        previous_futures = futures_rows
    if not np.isfinite(final_mark):  # pragma: no cover - loop guarantees a mark
        raise ValueError("trade path produced no exit mark")
    return _SimulationResult(float(final_mark), hedge_rebalances)


def decompose_long_short(
    long_pnl_usd: float, short_pnl_usd: float, gross_entry_vega: float
) -> dict[str, float]:
    """Separate gross repricing from symmetric execution drag.

    This prevents a negative long outcome from being relabelled as a profitable
    short outcome: both fixed sides are retained after costs.
    """
    norm = float(gross_entry_vega)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("gross entry vega must be positive")
    long_normalised = float(long_pnl_usd) / norm
    short_normalised = float(short_pnl_usd) / norm
    gross = 0.5 * (long_normalised - short_normalised)
    cost = -0.5 * (long_normalised + short_normalised)
    if cost < -1e-10:
        raise ValueError(f"long/short decomposition implies negative execution cost: {cost}")
    cost = max(float(cost), 0.0)
    return {
        "gross_repricing_per_gross_vega": float(gross),
        "cost_per_gross_vega": cost,
        "long_net_pnl_per_gross_vega": float(gross - cost),
        "short_net_pnl_per_gross_vega": float(-gross - cost),
    }


def _available_at(frame: pd.DataFrame) -> pd.Timestamp | None:
    candidates: list[pd.Timestamp] = []
    for column in ("snapshot_end_utc", "ts_recv"):
        if column not in frame:
            continue
        values = pd.to_datetime(frame[column], utc=True, errors="coerce").dropna()
        if not values.empty:
            candidates.append(pd.Timestamp(values.max()))
    return max(candidates) if candidates else None


def _iso(value: pd.Timestamp | None) -> str | None:
    return value.isoformat() if value is not None and pd.notna(value) else None


def _base_record(
    *,
    family: str,
    asset: str,
    tenor: int,
    horizon: int,
    signal_date: pd.Timestamp,
    entry_date: pd.Timestamp,
    exit_date: pd.Timestamp,
    path_dates: Sequence[pd.Timestamp],
) -> dict[str, Any]:
    return {
        "label_id": (
            f"{family}_{asset}_{tenor}D_{horizon}D_"
            f"{pd.Timestamp(signal_date).date().isoformat()}"
        ),
        "trade_family": family,
        "asset": asset,
        "tenor_dte": int(tenor),
        "horizon_sessions": int(horizon),
        "signal_date": pd.Timestamp(signal_date),
        "entry_date": pd.Timestamp(entry_date),
        "exit_date": pd.Timestamp(exit_date),
        "entry_delay_available_sessions": 1,
        "path_dates_json": json.dumps(
            [pd.Timestamp(date).date().isoformat() for date in path_dates]
        ),
        "fixed_contracts": True,
        "databento_requests": 0,
    }


def build_trade_labels(
    option_snapshots: pd.DataFrame,
    futures_context: pd.DataFrame,
    *,
    settings: TradeLabelSettings | None = None,
    signal_dates: Sequence[str | pd.Timestamp] | None = None,
    assets: Sequence[str] | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build fixed-contract, delayed-entry labels without network access.

    Rejected observations are retained with ``executable=False`` so missing
    quotes and chronology failures cannot disappear from reported coverage.
    """
    settings = settings or TradeLabelSettings()
    _require_columns(option_snapshots, _OPTION_COLUMNS, "option_snapshots")
    _require_columns(futures_context, _FUTURES_COLUMNS, "futures_context")
    options = _normalise_snapshots(option_snapshots)
    futures = _normalise_snapshots(futures_context)
    option_by_date = _by_date(options)
    futures_by_date = _by_date(futures)
    dates = sorted(set(option_by_date).intersection(futures_by_date))
    if len(dates) < 2:
        raise ValueError("at least two common option/futures snapshot dates are required")
    date_position = {date: position for position, date in enumerate(dates)}
    requested_dates = (
        [pd.Timestamp(value).normalize() for value in signal_dates]
        if signal_dates is not None
        else dates
    )
    unknown_dates = sorted(set(requested_dates) - set(dates))
    if unknown_dates:
        raise ValueError(f"signal dates lack a common option/futures snapshot: {unknown_dates}")
    selected_assets = (
        sorted({str(value) for value in assets})
        if assets is not None
        else sorted(options["asset"].astype(str).unique())
    )

    records: list[dict[str, Any]] = []
    for signal_date in requested_dates:
        signal_position = date_position[signal_date]
        entry_position = signal_position + 1
        if entry_position >= len(dates):
            continue
        entry_date = dates[entry_position]
        signal_options = option_by_date[signal_date]
        signal_available_at = _available_at(
            pd.concat(
                [
                    signal_options.reset_index(drop=True),
                    futures_by_date[signal_date].reset_index(drop=True),
                ],
                ignore_index=True,
                sort=False,
            ),
        )
        for family in settings.families:
            specs = (
                [(asset, settings.calendar_label_tenor) for asset in selected_assets]
                if family == "atm_calendar_30x90"
                else [(asset, tenor) for asset in selected_assets for tenor in settings.tenors]
            )
            for asset, tenor in specs:
                try:
                    legs = select_signal_structure(
                        signal_options,
                        family=family,
                        asset=asset,
                        tenor=tenor,
                        calendar_near_tenor=settings.calendar_near_tenor,
                        calendar_far_tenor=settings.calendar_far_tenor,
                    )
                    legs_json = json.dumps(
                        [leg.public_record() for leg in legs], separators=(",", ":")
                    )
                except (IndexError, KeyError, TypeError, ValueError) as exc:
                    legs = ()
                    legs_json = "[]"
                    selection_error = str(exc)
                else:
                    selection_error = ""
                for horizon in settings.horizons:
                    exit_position = entry_position + int(horizon)
                    if exit_position >= len(dates):
                        continue
                    exit_date = dates[exit_position]
                    path_dates = dates[entry_position : exit_position + 1]
                    record = _base_record(
                        family=family,
                        asset=asset,
                        tenor=tenor,
                        horizon=int(horizon),
                        signal_date=signal_date,
                        entry_date=entry_date,
                        exit_date=exit_date,
                        path_dates=path_dates,
                    )
                    record.update(
                        {
                            "signal_available_at": _iso(signal_available_at),
                            "entry_observed_at": None,
                            "exit_observed_at": None,
                            "chronology_pass": False,
                            "leg_symbols_json": legs_json,
                            "fixed_leg_count": len(legs),
                            "gross_vega_usd_per_vol_point": math.nan,
                            "long_pnl_usd": math.nan,
                            "short_pnl_usd": math.nan,
                            "gross_repricing_per_gross_vega": math.nan,
                            "cost_per_gross_vega": math.nan,
                            "long_net_pnl_per_gross_vega": math.nan,
                            "short_net_pnl_per_gross_vega": math.nan,
                            "delta_hedge_rebalances": 0,
                            "executable": False,
                            "rejection_reason": selection_error,
                        }
                    )
                    if not legs:
                        records.append(record)
                        continue
                    try:
                        entry_option_rows = _option_rows(option_by_date[entry_date], legs)
                        entry_future_rows = _futures_rows(
                            futures_by_date[entry_date], {leg.underlying for leg in legs}
                        )
                        exit_option_rows = _option_rows(option_by_date[exit_date], legs)
                        exit_future_rows = _futures_rows(
                            futures_by_date[exit_date], {leg.underlying for leg in legs}
                        )
                        entry_observed_at = _available_at(
                            pd.DataFrame([*entry_option_rows.values(), *entry_future_rows.values()]),
                        )
                        exit_observed_at = _available_at(
                            pd.DataFrame([*exit_option_rows.values(), *exit_future_rows.values()]),
                        )
                        chronology_pass = bool(entry_date > signal_date and exit_date > entry_date)
                        if signal_available_at is not None and entry_observed_at is not None:
                            chronology_pass &= entry_observed_at > signal_available_at
                        if not chronology_pass:
                            raise ValueError("entry is not strictly later than signal availability")
                        if any(
                            exit_date >= pd.Timestamp(leg.signal_expiration).tz_localize(None).normalize()
                            for leg in legs
                        ):
                            raise ValueError("a fixed option leg expires on or before the exit date")
                        gross_entry_vega = sum(
                            abs(
                                leg.coefficient
                                * float(entry_option_rows[leg.raw_symbol]["vega"])
                                * leg.contract_size
                                * _ONE_VOLATILITY_POINT
                            )
                            for leg in legs
                        )
                        if not np.isfinite(gross_entry_vega) or gross_entry_vega <= 0:
                            raise ValueError("gross entry vega is unavailable or non-positive")
                        long_result = _simulate_direction(
                            legs,
                            path_dates,
                            option_by_date,
                            futures_by_date,
                            direction=1,
                            option_fee_per_contract=settings.option_fee_per_contract,
                            futures_fee_per_contract=settings.futures_fee_per_contract,
                        )
                        short_result = _simulate_direction(
                            legs,
                            path_dates,
                            option_by_date,
                            futures_by_date,
                            direction=-1,
                            option_fee_per_contract=settings.option_fee_per_contract,
                            futures_fee_per_contract=settings.futures_fee_per_contract,
                        )
                        decomposition = decompose_long_short(
                            long_result.pnl_usd,
                            short_result.pnl_usd,
                            gross_entry_vega,
                        )
                        record.update(
                            {
                                "entry_observed_at": _iso(entry_observed_at),
                                "exit_observed_at": _iso(exit_observed_at),
                                "chronology_pass": chronology_pass,
                                "gross_vega_usd_per_vol_point": float(gross_entry_vega),
                                "long_pnl_usd": long_result.pnl_usd,
                                "short_pnl_usd": short_result.pnl_usd,
                                **decomposition,
                                "delta_hedge_rebalances": long_result.hedge_rebalances,
                                "executable": True,
                                "rejection_reason": "",
                            }
                        )
                    except (IndexError, KeyError, TypeError, ValueError) as exc:
                        record["rejection_reason"] = str(exc)
                    records.append(record)

    labels = pd.DataFrame(records)
    if not labels.empty:
        labels = labels.sort_values(
            ["signal_date", "trade_family", "asset", "tenor_dte", "horizon_sessions"]
        ).reset_index(drop=True)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        labels.to_parquet(temporary, index=False, compression="zstd")
        temporary.replace(path)
    return labels
