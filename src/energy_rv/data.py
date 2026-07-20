from __future__ import annotations

import io
import json
import logging
import os
import time
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TypeVar

import databento as db
import numpy as np
import pandas as pd

from .config import MonitorConfig

LOGGER = logging.getLogger(__name__)
T = TypeVar("T")

STAT_SETTLEMENT = 3
STAT_VOLUME = 6
STAT_OPEN_INTEREST = 9
STAT_VOLATILITY = 14
STAT_DELTA = 15
REQUIRED_STAT_TYPES = {
    STAT_SETTLEMENT,
    STAT_VOLUME,
    STAT_OPEN_INTEREST,
    STAT_VOLATILITY,
    STAT_DELTA,
}

DEFINITION_COLUMNS = [
    "ts_recv",
    "snapshot_date",
    "instrument_id",
    "raw_symbol",
    "asset",
    "security_type",
    "instrument_class",
    "strike_price",
    "expiration",
    "activation",
    "maturity_week",
    "underlying",
    "underlying_id",
    "min_price_increment",
    "min_price_increment_amount",
    "unit_of_measure_qty",
    "contract_multiplier",
    "currency",
    "cfi",
    "user_defined_instrument",
]


def _chunks(values: list[str], size: int = 1_800) -> Iterable[list[str]]:
    for offset in range(0, len(values), size):
        yield values[offset : offset + size]


def _reset_ts_recv(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.index.name == "ts_recv":
        return frame.reset_index()
    if "ts_recv" not in frame.columns:
        return frame.reset_index(names="ts_recv")
    return frame.reset_index(drop=True)


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def _json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def analysis_dates(config: MonitorConfig) -> pd.DatetimeIndex:
    return pd.date_range(
        pd.Timestamp(config.data["start"]),
        pd.Timestamp(config.data["end"]),
        freq=str(config.data["sample_frequency"]),
    ).normalize()


def definition_snapshot_dates(config: MonitorConfig) -> pd.DatetimeIndex:
    start = pd.Timestamp(config.data["start"]).normalize()
    end = pd.Timestamp(config.data["end"]).normalize()
    regular = pd.date_range(
        start.to_period("M").start_time, end, freq=config.data["definition_frequency"]
    )
    values = sorted(set(regular.tolist() + [start, end]))
    return pd.DatetimeIndex(values)


def active_definitions(
    definitions: pd.DataFrame,
    as_of: pd.Timestamp,
    *,
    min_dte: int,
    max_dte: int,
) -> pd.DataFrame:
    """Return instruments knowable and alive at ``as_of``.

    A definition must have been present in a snapshot available by ``as_of``
    and must also pass its exchange-provided activation/expiration timestamps.
    The latest version knowable at the cutoff is retained per raw symbol.
    """

    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    cutoff = cutoff + pd.Timedelta(hours=23, minutes=59, seconds=59)
    expiration = pd.to_datetime(definitions["expiration"], utc=True)
    activation = pd.to_datetime(definitions["activation"], utc=True)
    dte = (expiration - cutoff).dt.total_seconds() / 86_400.0
    mask = activation.le(cutoff) & expiration.gt(cutoff) & dte.between(min_dte, max_dte)
    if "snapshot_date" in definitions:
        snapshot = pd.to_datetime(definitions["snapshot_date"], utc=True, errors="coerce")
        mask &= snapshot.notna() & snapshot.le(cutoff)
    if "ts_recv" in definitions:
        received = pd.to_datetime(definitions["ts_recv"], utc=True, errors="coerce")
        mask &= received.notna() & received.le(cutoff)
    result = definitions.loc[mask].copy()
    if result.empty:
        result["dte"] = pd.Series(dtype=float)
        return result
    sort_columns = [
        column for column in ("raw_symbol", "snapshot_date", "ts_recv") if column in result
    ]
    if sort_columns:
        result = result.sort_values(sort_columns).drop_duplicates("raw_symbol", keep="last")
    result["dte"] = (
        pd.to_datetime(result["expiration"], utc=True) - cutoff
    ).dt.total_seconds() / 86_400.0
    return result


def build_cached_definition_union(config: MonitorConfig) -> pd.DataFrame:
    """Rebuild the PIT definition history from existing monthly cache files only."""
    definition_dir = config.paths.raw / "definitions"
    paths = sorted(definition_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError("No cached definition snapshots are available")
    union = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    union["activation"] = pd.to_datetime(union["activation"], utc=True)
    union["expiration"] = pd.to_datetime(union["expiration"], utc=True)
    union["ts_recv"] = pd.to_datetime(union["ts_recv"], utc=True)
    union["snapshot_date"] = pd.to_datetime(union["snapshot_date"]).dt.date.astype(str)
    union = union.sort_values(["raw_symbol", "snapshot_date", "ts_recv"]).drop_duplicates(
        ["raw_symbol", "snapshot_date"], keep="last"
    )
    union_path = config.paths.raw / "definitions.parquet"
    _atomic_parquet(union, union_path)
    _json_dump(
        {
            "snapshots": [str(path.relative_to(config.paths.root)) for path in paths],
            "rows": len(union),
            "symbols": int(union["raw_symbol"].nunique()),
            "point_in_time_rule": (
                "snapshot_date and ts_recv <= as_of; activation <= as_of < expiration"
            ),
        },
        definition_dir / "manifest.json",
    )
    return union


def _select_expiries(definitions: pd.DataFrame, count: int) -> pd.DataFrame:
    selected: list[pd.DataFrame] = []
    for _, product_frame in definitions.groupby("asset", sort=False):
        expirations = sorted(product_frame["expiration"].drop_duplicates())[:count]
        selected.append(product_frame[product_frame["expiration"].isin(expirations)])
    return pd.concat(selected, ignore_index=True) if selected else definitions.iloc[:0].copy()


def _select_strikes(
    definitions: pd.DataFrame,
    settlements: dict[str, float],
    config: MonitorConfig,
) -> pd.DataFrame:
    work = definitions.copy()
    work["futures_price"] = work["underlying"].map(settlements)
    work = work[
        work["futures_price"].notna() & work["strike_price"].notna() & work["strike_price"].gt(0)
    ].copy()
    if work.empty:
        return work
    selected: list[pd.DataFrame] = []
    maximum = int(config.universe["max_strikes_per_option_type"])
    for (asset, _expiration, _kind), group in work.groupby(
        ["asset", "expiration", "instrument_class"], sort=False
    ):
        product = config.products[str(asset)]
        ratio = group["strike_price"] / group["futures_price"]
        group = group[
            ratio.between(
                float(product["strike_ratio_min"]),
                float(product["strike_ratio_max"]),
            )
        ].copy()
        if group.empty:
            continue
        group["abs_log_moneyness"] = np.abs(np.log(group["strike_price"] / group["futures_price"]))
        selected.append(group.nsmallest(maximum, "abs_log_moneyness"))
    if not selected:
        return work.iloc[:0].copy()
    return pd.concat(selected, ignore_index=True).drop_duplicates("raw_symbol")


def rebuild_cached_universes(
    config: MonitorConfig, definitions: pd.DataFrame | None = None
) -> dict[str, int]:
    """Repair weekly universe files from local definitions and cached statistics."""
    definitions = definitions if definitions is not None else build_cached_definition_union(config)
    universe_dir = config.paths.raw / "universe"
    underlying_dir = config.paths.raw / "statistics" / "underlyings"
    option_dir = config.paths.raw / "statistics" / "options"
    dates = sorted(path.stem for path in universe_dir.glob("*.parquet"))
    before_rows = 0
    after_rows = 0
    unavailable_replacements = 0
    for date_key in dates:
        selection_path = universe_dir / f"{date_key}.parquet"
        existing = pd.read_parquet(selection_path)
        before_rows += len(existing)
        underlying_path = underlying_dir / f"{date_key}.parquet"
        option_path = option_dir / f"{date_key}.parquet"
        if not underlying_path.exists() or not option_path.exists():
            raise FileNotFoundError(f"Cached statistics are incomplete for {date_key}")
        as_of = pd.Timestamp(date_key)
        active = active_definitions(
            definitions,
            as_of,
            min_dte=int(config.universe["min_dte"]),
            max_dte=int(config.universe["max_dte"]),
        )
        active = _select_expiries(active, int(config.universe["listed_expiries"]))
        underlying = pd.read_parquet(underlying_path)
        settlements_frame = underlying[
            underlying["stat_type"].eq(STAT_SETTLEMENT) & underlying["price"].notna()
        ].copy()
        references = pd.to_datetime(settlements_frame["ts_ref"], utc=True).dt.date
        settlements_frame = settlements_frame[references.eq(as_of.date())]
        settlements = dict(
            zip(settlements_frame["symbol"], settlements_frame["price"], strict=False)
        )
        selection = _select_strikes(active, settlements, config)
        available_symbols = set(
            pd.read_parquet(option_path, columns=["symbol"])["symbol"].astype(str)
        )
        missing = ~selection["raw_symbol"].astype(str).isin(available_symbols)
        # Preserve the selected PIT universe even when no statistic was published
        # for a symbol. The surface join will naturally discard absent observations.
        unavailable_replacements += int(missing.sum())
        selection["analysis_date"] = date_key
        after_rows += len(selection)
        _atomic_parquet(selection, selection_path)
    return {
        "dates": len(dates),
        "universe_rows_before": before_rows,
        "universe_rows_after": after_rows,
        "rows_removed": before_rows - after_rows,
        "selected_symbols_without_cached_statistics": unavailable_replacements,
    }


def final_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the last published non-null value for each symbol/statistic type."""

    if frame.empty:
        return frame.copy()
    work = _reset_ts_recv(frame)
    work["ts_recv"] = pd.to_datetime(work["ts_recv"], utc=True)
    if "ts_ref" in work:
        work["ts_ref"] = pd.to_datetime(work["ts_ref"], utc=True)
    work = work[work["stat_type"].isin(REQUIRED_STAT_TYPES)].copy()
    value_is_present = work["price"].notna() | work["quantity"].notna()
    work = work[value_is_present]
    work = work.sort_values(["symbol", "stat_type", "ts_recv"])
    return work.groupby(["symbol", "stat_type"], as_index=False, sort=False).tail(1)


class DatabentoDataBuilder:
    def __init__(self, config: MonitorConfig, *, refresh: bool = False) -> None:
        self.config = config
        self.refresh = refresh
        if not bool(config.data.get("allow_databento_requests", False)):
            raise RuntimeError(
                "Databento requests are disabled by data.allow_databento_requests=false"
            )
        if not os.environ.get("DATABENTO_API_KEY", "").strip():
            raise RuntimeError("Set DATABENTO_API_KEY in the environment before downloading data")
        self.definition_dir = config.paths.raw / "definitions"
        self.underlying_dir = config.paths.raw / "statistics" / "underlyings"
        self.option_dir = config.paths.raw / "statistics" / "options"
        self.selection_dir = config.paths.raw / "universe"
        for path in (
            self.definition_dir,
            self.underlying_dir,
            self.option_dir,
            self.selection_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def _retry(self, operation: Callable[[], T], label: str) -> T:
        attempts = int(self.config.data.get("request_retries", 3))
        for attempt in range(1, attempts + 1):
            try:
                return operation()
            except Exception as exc:
                if attempt == attempts:
                    raise
                delay = min(2 ** (attempt - 1), 8)
                LOGGER.warning("%s failed (%s); retrying in %ss", label, exc, delay)
                time.sleep(delay)
        raise AssertionError("unreachable")

    def _client(self) -> db.Historical:
        return db.Historical()

    def preflight(self) -> dict[str, Any]:
        client = self._client()
        parents = [p["option_parent"] for p in self.config.products.values()]
        sample_date = analysis_dates(self.config)[-1]
        end = sample_date + pd.Timedelta(days=1)
        costs = {
            "definition_sample_usd": client.metadata.get_cost(
                dataset=self.config.data["dataset"],
                schema="definition",
                stype_in="parent",
                symbols=parents,
                start=sample_date.isoformat(),
                end=end.isoformat(),
            ),
            "statistics_sample_usd": client.metadata.get_cost(
                dataset=self.config.data["dataset"],
                schema="statistics",
                stype_in="parent",
                symbols=parents,
                start=sample_date.isoformat(),
                end=end.isoformat(),
            ),
        }
        maximum = float(self.config.data.get("max_request_cost_usd", 1.0))
        if any(float(value) > maximum for value in costs.values()):
            raise RuntimeError(f"Preflight cost exceeds ${maximum:.2f}: {costs}")
        range_info = client.metadata.get_dataset_range(self.config.data["dataset"])
        payload = {
            "costs": costs,
            "dataset_range": range_info,
            "checked_at": pd.Timestamp.now(tz="UTC"),
        }
        _json_dump(payload, self.config.paths.raw / "preflight.json")
        return payload

    def download_dataset_conditions(self) -> Path:
        target = self.config.paths.raw / "dataset_conditions.parquet"
        requested_start = pd.Timestamp(self.config.data["start"])
        requested_end = pd.Timestamp(self.config.data["end"])
        if target.exists() and not self.refresh:
            cached = pd.read_parquet(target)
            cached_dates = pd.to_datetime(cached["date"], errors="coerce")
            if (
                cached_dates.notna().any()
                and cached_dates.min() <= requested_start
                and cached_dates.max() >= requested_end
            ):
                return target
        records = self._retry(
            lambda: self._client().metadata.get_dataset_condition(
                self.config.data["dataset"],
                requested_start.date().isoformat(),
                requested_end.date().isoformat(),
            ),
            "dataset conditions",
        )
        frame = pd.DataFrame(records)
        if frame.empty or not {"date", "condition"}.issubset(frame.columns):
            raise RuntimeError("Databento returned no dataset-condition metadata")
        frame["date"] = pd.to_datetime(frame["date"])
        _atomic_parquet(frame.sort_values("date"), target)
        return target

    def _download_definition_snapshot(self, snapshot: pd.Timestamp) -> Path:
        target = self.definition_dir / f"{snapshot.date().isoformat()}.parquet"
        if target.exists() and not self.refresh:
            return target
        parents = [p["option_parent"] for p in self.config.products.values()]
        end = snapshot + pd.Timedelta(days=1)

        def request() -> pd.DataFrame:
            store = self._client().timeseries.get_range(
                dataset=self.config.data["dataset"],
                schema="definition",
                stype_in="parent",
                symbols=parents,
                start=snapshot.isoformat(),
                end=end.isoformat(),
            )
            return store.to_df()

        frame = self._retry(request, f"definition {snapshot.date()}")
        frame = _reset_ts_recv(frame)
        frame["snapshot_date"] = snapshot.date().isoformat()
        products = set(self.config.products)
        maturity_week = int(self.config.universe["regular_maturity_week"])
        mask = (
            frame["asset"].isin(products)
            & frame["security_type"].eq("OOF")
            & frame["instrument_class"].isin(["C", "P"])
            & frame["maturity_week"].eq(maturity_week)
            & frame["underlying"].astype(str).ne("")
        )
        frame = frame.loc[mask].copy()
        global_start = pd.Timestamp(self.config.data["start"], tz="UTC")
        global_end = pd.Timestamp(self.config.data["end"], tz="UTC") + pd.Timedelta(
            days=int(self.config.universe["max_dte"]) + 2
        )
        expiration = pd.to_datetime(frame["expiration"], utc=True)
        frame = frame[expiration.between(global_start, global_end)]
        columns = [column for column in DEFINITION_COLUMNS if column in frame.columns]
        frame = (
            frame[columns]
            .sort_values(["raw_symbol", "ts_recv"])
            .drop_duplicates("raw_symbol", keep="last")
        )
        _atomic_parquet(frame, target)
        LOGGER.info("definition %s: %s monthly option definitions", snapshot.date(), len(frame))
        return target

    def download_definitions(self) -> pd.DataFrame:
        dates = definition_snapshot_dates(self.config)
        workers = min(int(self.config.data.get("max_workers", 4)), len(dates))
        paths: list[Path] = []
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            futures = {
                pool.submit(self._download_definition_snapshot, value): value for value in dates
            }
            for future in as_completed(futures):
                paths.append(future.result())
        frames = [pd.read_parquet(path) for path in sorted(paths)]
        union = pd.concat(frames, ignore_index=True)
        union["activation"] = pd.to_datetime(union["activation"], utc=True)
        union["expiration"] = pd.to_datetime(union["expiration"], utc=True)
        union["ts_recv"] = pd.to_datetime(union["ts_recv"], utc=True)
        # Retain one version per snapshot; a later snapshot must never backfill
        # a symbol into an earlier analysis date.
        union = union.sort_values(["raw_symbol", "snapshot_date", "ts_recv"]).drop_duplicates(
            ["raw_symbol", "snapshot_date"], keep="last"
        )
        union_path = self.config.paths.raw / "definitions.parquet"
        _atomic_parquet(union, union_path)
        _json_dump(
            {
                "snapshots": [
                    str(path.relative_to(self.config.paths.root)) for path in sorted(paths)
                ],
                "rows": len(union),
                "symbols": int(union["raw_symbol"].nunique()),
                "point_in_time_rule": (
                    "snapshot_date and ts_recv <= as_of; activation <= as_of < expiration"
                ),
            },
            self.definition_dir / "manifest.json",
        )
        return union

    def download_sofr(self) -> Path:
        target = self.config.paths.raw / "rates" / "sofr.csv"
        if target.exists() and not self.refresh:
            cached = pd.read_csv(target)
            cached_dates = pd.to_datetime(cached.get("date"), errors="coerce")
            required_start = pd.Timestamp(self.config.data["start"]) - pd.Timedelta(days=5)
            required_end = pd.Timestamp(self.config.data["end"]) - pd.Timedelta(days=5)
            if (
                cached_dates.notna().any()
                and cached_dates.min() <= required_start
                and cached_dates.max() >= required_end
            ):
                return target
        start = pd.Timestamp(self.config.data["start"]) - pd.Timedelta(days=10)
        end = pd.Timestamp(self.config.data["end"]) + pd.Timedelta(days=2)
        ny_fed_url = (
            "https://markets.newyorkfed.org/api/rates/secured/sofr/search.json"
            f"?startDate={start.date().isoformat()}&endDate={end.date().isoformat()}&type=rate"
        )
        fred_url = (
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR"
            f"&cosd={start.date().isoformat()}&coed={end.date().isoformat()}"
        )

        def request(url: str) -> bytes:
            req = urllib.request.Request(
                url, headers={"User-Agent": "energy-options-rv-monitor/0.1"}
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.read()

        try:
            payload = self._retry(lambda: request(ny_fed_url), "New York Fed SOFR")
            response = json.loads(payload)
            frame = pd.DataFrame(response.get("refRates", []))
            if frame.empty or not {"effectiveDate", "percentRate"}.issubset(frame.columns):
                raise RuntimeError("Unexpected New York Fed SOFR response")
            frame = frame.rename(columns={"effectiveDate": "date", "percentRate": "rate_percent"})[
                ["date", "rate_percent"]
            ]
            frame["source"] = "Federal Reserve Bank of New York"
        except Exception as ny_fed_error:
            LOGGER.warning("New York Fed SOFR unavailable (%s); trying FRED", ny_fed_error)
            payload = self._retry(lambda: request(fred_url), "FRED SOFR")
            frame = pd.read_csv(io.BytesIO(payload))
            expected_rate = "SOFR"
            date_column = "DATE" if "DATE" in frame.columns else "observation_date"
            if expected_rate not in frame or date_column not in frame:
                raise RuntimeError(
                    f"Unexpected FRED response columns: {list(frame.columns)}"
                ) from ny_fed_error
            frame = frame.rename(columns={date_column: "date", expected_rate: "rate_percent"})
            frame["source"] = "FRED / Federal Reserve Bank of New York"
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["rate_percent"] = pd.to_numeric(frame["rate_percent"], errors="coerce")
        frame = frame.dropna().sort_values("date")
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, index=False)
        return target

    def _fetch_statistics(self, symbols: list[str], as_of: pd.Timestamp) -> pd.DataFrame:
        if not symbols:
            return pd.DataFrame()
        pieces: list[pd.DataFrame] = []
        end = as_of + pd.Timedelta(days=1)
        for symbol_chunk in _chunks(sorted(set(symbols))):

            def request(chunk: list[str] = symbol_chunk) -> pd.DataFrame:
                store = self._client().timeseries.get_range(
                    dataset=self.config.data["dataset"],
                    schema="statistics",
                    stype_in="raw_symbol",
                    symbols=chunk,
                    start=as_of.isoformat(),
                    end=end.isoformat(),
                )
                return store.to_df()

            frame = self._retry(request, f"statistics {as_of.date()} chunk")
            if not frame.empty:
                pieces.append(final_statistics(frame))
        if not pieces:
            return pd.DataFrame()
        return pd.concat(pieces, ignore_index=True).sort_values(["symbol", "stat_type"])

    def _select_expiries(self, definitions: pd.DataFrame) -> pd.DataFrame:
        return _select_expiries(definitions, int(self.config.universe["listed_expiries"]))

    def _select_strikes(
        self,
        definitions: pd.DataFrame,
        settlements: dict[str, float],
    ) -> pd.DataFrame:
        return _select_strikes(definitions, settlements, self.config)

    def _download_analysis_date(
        self, definitions: pd.DataFrame, as_of: pd.Timestamp
    ) -> dict[str, Any]:
        key = as_of.date().isoformat()
        underlying_target = self.underlying_dir / f"{key}.parquet"
        options_target = self.option_dir / f"{key}.parquet"
        selection_target = self.selection_dir / f"{key}.parquet"
        if (
            all(path.exists() for path in (underlying_target, options_target, selection_target))
            and not self.refresh
        ):
            cached_underlying = pd.read_parquet(underlying_target)
            cached_settlements = cached_underlying[
                cached_underlying["stat_type"].eq(STAT_SETTLEMENT)
            ]
            reference_dates = pd.to_datetime(cached_settlements["ts_ref"], utc=True).dt.date
            if reference_dates.eq(as_of.date()).any():
                selection = pd.read_parquet(selection_target)
                return {"date": key, "status": "cached", "option_symbols": len(selection)}
            LOGGER.warning("%s: invalidating cached stale-reference settlement", key)
            selection_target.unlink(missing_ok=True)
            options_target.unlink(missing_ok=True)

        active = active_definitions(
            definitions,
            as_of,
            min_dte=int(self.config.universe["min_dte"]),
            max_dte=int(self.config.universe["max_dte"]),
        )
        active = self._select_expiries(active)
        underlying_symbols = sorted(active["underlying"].dropna().astype(str).unique().tolist())
        underlying_stats = self._fetch_statistics(underlying_symbols, as_of)
        if underlying_stats.empty:
            LOGGER.warning("%s: no underlying statistics; date rejected", key)
            selection_target.unlink(missing_ok=True)
            options_target.unlink(missing_ok=True)
            return {"date": key, "status": "no_underlying_statistics", "option_symbols": 0}
        _atomic_parquet(underlying_stats, underlying_target)
        settlements_frame = underlying_stats[
            underlying_stats["stat_type"].eq(STAT_SETTLEMENT) & underlying_stats["price"].notna()
        ].copy()
        settlements_frame = settlements_frame[
            pd.to_datetime(settlements_frame["ts_ref"], utc=True).dt.date.eq(as_of.date())
        ]
        settlements = dict(
            zip(settlements_frame["symbol"], settlements_frame["price"], strict=False)
        )
        selection = self._select_strikes(active, settlements)
        if selection.empty:
            LOGGER.warning("%s: no option symbols after point-in-time filtering", key)
            selection_target.unlink(missing_ok=True)
            options_target.unlink(missing_ok=True)
            return {"date": key, "status": "empty_universe", "option_symbols": 0}
        selection["analysis_date"] = key
        _atomic_parquet(selection, selection_target)
        option_stats = self._fetch_statistics(selection["raw_symbol"].astype(str).tolist(), as_of)
        _atomic_parquet(option_stats, options_target)
        LOGGER.info("%s: %s symbols, %s final statistics", key, len(selection), len(option_stats))
        return {
            "date": key,
            "status": "downloaded",
            "option_symbols": len(selection),
            "statistics_rows": len(option_stats),
        }

    def download_weekly_statistics(self, definitions: pd.DataFrame) -> list[dict[str, Any]]:
        dates = list(analysis_dates(self.config))
        workers = min(int(self.config.data.get("max_workers", 4)), len(dates))
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            futures = {
                pool.submit(self._download_analysis_date, definitions, value): value
                for value in dates
            }
            for future in as_completed(futures):
                value = future.result()
                results.append(value)
                LOGGER.info("download progress: %s/%s", len(results), len(dates))
        results.sort(key=lambda item: item["date"])
        _json_dump(
            {
                "dates": results,
                "requested_dates": len(dates),
                "completed_dates": sum(item["option_symbols"] > 0 for item in results),
            },
            self.config.paths.raw / "download_manifest.json",
        )
        return results

    def run(self, *, skip_preflight: bool = False) -> dict[str, Any]:
        self.config.paths.create()
        if not skip_preflight:
            self.preflight()
        condition_path = self.download_dataset_conditions()
        rate_path = self.download_sofr()
        definitions = self.download_definitions()
        results = self.download_weekly_statistics(definitions)
        return {
            "rate_path": str(rate_path),
            "condition_path": str(condition_path),
            "definition_rows": len(definitions),
            "analysis_dates": len(results),
            "completed_dates": sum(item["option_symbols"] > 0 for item in results),
        }


def load_rate_curve(config: MonitorConfig) -> pd.DataFrame:
    path = config.paths.raw / "rates" / "sofr.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "rate"])
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["rate"] = pd.to_numeric(frame["rate_percent"], errors="coerce") / 100.0
    return frame.dropna(subset=["date", "rate"]).sort_values("date")[["date", "rate"]]


def rate_as_of(curve: pd.DataFrame, as_of: pd.Timestamp, default: float) -> float:
    if curve.empty:
        return float(default)
    eligible = curve[curve["date"].le(pd.Timestamp(as_of).tz_localize(None))]
    return float(eligible.iloc[-1]["rate"]) if not eligible.empty else float(default)
