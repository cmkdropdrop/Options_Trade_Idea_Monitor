from __future__ import annotations

import logging
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import HuberRegressor

from .config import MonitorConfig
from .data import (
    STAT_DELTA,
    STAT_OPEN_INTEREST,
    STAT_SETTLEMENT,
    STAT_VOLATILITY,
    STAT_VOLUME,
    load_rate_curve,
    rate_as_of,
)
from .pricing import black76_delta, black76_price, implied_volatility
from .provenance import write_surface_manifest

LOGGER = logging.getLogger(__name__)


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def _normalise_venue_iv(values: pd.Series) -> pd.Series:
    result = pd.to_numeric(values, errors="coerce").astype(float)
    result = result.where(result.abs().le(5.0), result / 100.0)
    return result


def _normalise_venue_delta(values: pd.Series) -> pd.Series:
    result = pd.to_numeric(values, errors="coerce").astype(float)
    result = result.where(result.abs().le(2.0), result / 100.0)
    return result


def pivot_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["symbol"])
    price_types = {
        STAT_SETTLEMENT: "settlement",
        STAT_VOLATILITY: "venue_iv",
        STAT_DELTA: "venue_delta",
    }
    quantity_types = {
        STAT_VOLUME: "volume",
        STAT_OPEN_INTEREST: "open_interest",
    }
    pieces: list[pd.DataFrame] = []
    for stat_type, name in price_types.items():
        values = frame.loc[frame["stat_type"].eq(stat_type), ["symbol", "price"]].rename(
            columns={"price": name}
        )
        pieces.append(values.drop_duplicates("symbol", keep="last").set_index("symbol"))
    for stat_type, name in quantity_types.items():
        values = frame.loc[frame["stat_type"].eq(stat_type), ["symbol", "quantity"]].rename(
            columns={"quantity": name}
        )
        pieces.append(values.drop_duplicates("symbol", keep="last").set_index("symbol"))
    result = pd.concat(pieces, axis=1).reset_index()
    if "venue_iv" in result:
        result["venue_iv"] = _normalise_venue_iv(result["venue_iv"])
    if "venue_delta" in result:
        result["venue_delta"] = _normalise_venue_delta(result["venue_delta"])
    for column in ("volume", "open_interest"):
        if column in result:
            result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)
    return result


def robust_scale(values: np.ndarray) -> tuple[float, float]:
    center = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - center)))
    scale = max(1.4826 * mad, 1e-6)
    return center, scale


@dataclass(frozen=True)
class SurfaceFit:
    intercept: float
    linear: float
    quadratic: float
    min_iv: float
    max_iv: float

    def volatility(self, log_moneyness: float | np.ndarray) -> float | np.ndarray:
        x = np.asarray(log_moneyness, dtype=float)
        value = self.intercept + self.linear * x + self.quadratic * x**2
        value = np.clip(value, self.min_iv, self.max_iv)
        return float(value) if value.ndim == 0 else value


def fit_robust_smile(
    log_moneyness: np.ndarray,
    implied_volatility_values: np.ndarray,
    weights: np.ndarray,
    *,
    min_iv: float = 0.03,
    max_iv: float = 3.0,
    epsilon: float = 1.35,
) -> SurfaceFit:
    x = np.asarray(log_moneyness, dtype=float)
    y = np.asarray(implied_volatility_values, dtype=float)
    sample_weight = np.asarray(weights, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(sample_weight) & (sample_weight > 0)
    x, y, sample_weight = x[finite], y[finite], sample_weight[finite]
    if len(x) < 3:
        raise ValueError("At least three finite smile observations are required")
    design = np.column_stack([x, x**2])
    try:
        model = HuberRegressor(epsilon=epsilon, alpha=1e-5, max_iter=500, tol=1e-7)
        model.fit(design, y, sample_weight=sample_weight)
        intercept = float(model.intercept_)
        linear, quadratic = map(float, model.coef_)
    except ValueError:
        coefficients = np.polyfit(x, y, 2, w=np.sqrt(sample_weight))
        quadratic, linear, intercept = map(float, coefficients)
    return SurfaceFit(intercept, linear, quadratic, min_iv, max_iv)


def _target_delta_log_moneyness(
    fit: SurfaceFit,
    futures: float,
    time: float,
    rate: float,
    kind: str,
    target: float = 0.25,
) -> float:
    def objective(x: float) -> float:
        strike = futures * math.exp(x)
        volatility = float(fit.volatility(x))
        delta = abs(black76_delta(futures, strike, time, rate, volatility, kind))
        return delta - target

    bracket = (0.0, 1.2) if kind == "C" else (-1.2, 0.0)
    left, right = objective(bracket[0]), objective(bracket[1])
    if left * right > 0:
        grid = np.linspace(*bracket, 241)
        return float(grid[np.argmin(np.abs([objective(value) for value in grid]))])
    return float(brentq(objective, *bracket, xtol=1e-8))


def _observed_target_delta(
    work: pd.DataFrame,
    fit: SurfaceFit,
    futures: float,
    time: float,
    rate: float,
    kind: str,
    target: float = 0.25,
) -> tuple[float, float, bool]:
    side = work[work["instrument_class"].eq(kind)].copy()
    if side.empty:
        raise ValueError(f"No {kind} observations for target delta")
    side["model_abs_delta"] = [
        abs(black76_delta(futures, float(strike), time, rate, float(volatility), kind))
        for strike, volatility in zip(side["strike_price"], side["implied_vol"], strict=True)
    ]
    side = side[
        side["model_abs_delta"].between(0.02, 0.70) & side["model_abs_delta"].notna()
    ].sort_values("model_abs_delta")
    if side.empty:
        raise ValueError(f"No finite {kind} deltas")
    below = side[side["model_abs_delta"].le(target)].tail(1)
    above = side[side["model_abs_delta"].ge(target)].head(1)
    bracketed = not below.empty and not above.empty
    if bracketed:
        pair = pd.concat([below, above]).drop_duplicates("raw_symbol")
        if len(pair) == 1:
            x_target = float(pair.iloc[0]["log_moneyness"])
            observed_iv = float(pair.iloc[0]["implied_vol"])
        else:
            pair = pair.sort_values("model_abs_delta")
            deltas = pair["model_abs_delta"].to_numpy(dtype=float)
            x_target = float(np.interp(target, deltas, pair["log_moneyness"]))
            observed_iv = float(np.interp(target, deltas, pair["implied_vol"]))
    else:
        nearest = side.iloc[(side["model_abs_delta"] - target).abs().argmin()]
        x_target = float(nearest["log_moneyness"])
        observed_iv = float(nearest["implied_vol"])
    fitted_iv = float(fit.volatility(x_target))
    # Blend a smooth fitted value with the local observed interpolation and
    # prevent the polynomial from escaping the actually observed wing range.
    local = side.iloc[(side["model_abs_delta"] - target).abs().argsort()[:6]]
    local_low = float(local["implied_vol"].min()) - 0.03
    local_high = float(local["implied_vol"].max()) + 0.03
    target_iv = float(np.clip(0.70 * fitted_iv + 0.30 * observed_iv, local_low, local_high))
    return x_target, target_iv, bracketed


def _price_shape_violations(
    fit: SurfaceFit,
    futures: float,
    time: float,
    rate: float,
    minimum_log_moneyness: float,
    maximum_log_moneyness: float,
) -> tuple[int, int]:
    lower = max(float(minimum_log_moneyness), -0.55)
    upper = min(float(maximum_log_moneyness), 0.55)
    if upper - lower < 0.05:
        return 0, 0
    x_grid = np.linspace(lower, upper, 101)
    strikes = futures * np.exp(x_grid)
    prices = np.array(
        [
            black76_price(futures, strike, time, rate, float(fit.volatility(x)), "C")
            for strike, x in zip(strikes, x_grid, strict=True)
        ]
    )
    monotonic = int(np.sum(np.diff(prices) > 1e-8))
    slopes = np.diff(prices) / np.diff(strikes)
    convex = int(np.sum(np.diff(slopes) < -1e-7))
    return monotonic, convex


def fit_expiry_surface(
    group: pd.DataFrame, config: MonitorConfig
) -> tuple[dict[str, Any], pd.DataFrame]:
    settings = config.surface
    work = group.copy()
    work["log_moneyness"] = np.log(work["strike_price"] / work["futures_price"])
    # Use the OTM side, plus the nearest strike on each side, to avoid noisy
    # deep-ITM settlement inversion while preserving the ATM neighborhood.
    otm = ((work["instrument_class"] == "C") & (work["strike_price"] >= work["futures_price"])) | (
        (work["instrument_class"] == "P") & (work["strike_price"] <= work["futures_price"])
    )
    work = work[
        otm
        & work["implied_vol"].between(float(settings["min_iv"]), float(settings["max_iv"]))
        & work["log_moneyness"].abs().le(float(settings["max_abs_log_moneyness"]))
    ].copy()
    work = work[work["open_interest"].fillna(0).ge(float(settings["min_open_interest"]))]
    if len(work) < int(settings["min_points"]):
        raise ValueError(f"Only {len(work)} valid OTM observations")

    work["liquidity_weight"] = (
        1.0
        + np.sqrt(work["open_interest"].clip(lower=0))
        + 0.35 * np.sqrt(work["volume"].clip(lower=0))
    )
    weight_cap = work["liquidity_weight"].quantile(0.95)
    work["liquidity_weight"] = work["liquidity_weight"].clip(upper=weight_cap)
    fit = fit_robust_smile(
        work["log_moneyness"].to_numpy(),
        work["implied_vol"].to_numpy(),
        work["liquidity_weight"].to_numpy(),
        min_iv=float(settings["min_iv"]),
        max_iv=float(settings["max_iv"]),
        epsilon=float(settings["robust_huber_epsilon"]),
    )
    work["fitted_iv"] = fit.volatility(work["log_moneyness"].to_numpy())
    residual = work["implied_vol"] - work["fitted_iv"]
    weighted_rmse = float(np.sqrt(np.average(residual**2, weights=work["liquidity_weight"])))
    center, residual_scale = robust_scale(residual.to_numpy())
    del center

    first = work.iloc[0]
    futures = float(first["futures_price"])
    time = float(first["time_years"])
    rate = float(first["rate"])
    call_x, call_iv, call_bracketed = _observed_target_delta(work, fit, futures, time, rate, "C")
    put_x, put_iv, put_bracketed = _observed_target_delta(work, fit, futures, time, rate, "P")
    atm_iv = float(fit.volatility(0.0))
    monotonic_violations, convexity_violations = _price_shape_violations(
        fit,
        futures,
        time,
        rate,
        float(work["log_moneyness"].min()),
        float(work["log_moneyness"].max()),
    )
    coverage = float(work["log_moneyness"].max() - work["log_moneyness"].min())
    quality = (
        min(len(work) / 25.0, 1.0)
        * math.exp(-weighted_rmse / 0.04)
        * min(coverage / 0.35, 1.0)
        * (1.0 if call_bracketed and put_bracketed else 0.65)
        * (0.5 if monotonic_violations or convexity_violations else 1.0)
    )
    result = {
        "analysis_date": first["analysis_date"],
        "asset": first["asset"],
        "expiration": first["expiration"],
        "underlying": first["underlying"],
        "futures_price": futures,
        "dte": float(first["dte"]),
        "rate": rate,
        "atm_iv": atm_iv,
        "put25_iv": put_iv,
        "call25_iv": call_iv,
        "downside_skew": put_iv - atm_iv,
        "butterfly": 0.5 * (put_iv + call_iv) - atm_iv,
        "put25_log_moneyness": put_x,
        "call25_log_moneyness": call_x,
        "put25_bracketed": put_bracketed,
        "call25_bracketed": call_bracketed,
        "n_points": len(work),
        "open_interest": float(work["open_interest"].sum()),
        "volume": float(work["volume"].sum()),
        "weighted_rmse": weighted_rmse,
        "robust_residual_scale": residual_scale,
        "log_moneyness_coverage": coverage,
        "monotonicity_violations": monotonic_violations,
        "convexity_violations": convexity_violations,
        "quality_score": float(np.clip(quality, 0.0, 1.0)),
        "fit_intercept": fit.intercept,
        "fit_linear": fit.linear,
        "fit_quadratic": fit.quadratic,
    }
    return result, work


def interpolate_constant_maturity(
    expiry_surfaces: pd.DataFrame,
    target_dtes: list[int],
    *,
    max_extrapolation_days: int = 0,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    variance_columns = ["atm_iv", "put25_iv", "call25_iv"]
    for (analysis_date, asset), group in expiry_surfaces.groupby(
        ["analysis_date", "asset"], sort=True
    ):
        group = group.sort_values("dte").drop_duplicates("dte")
        dtes = group["dte"].to_numpy(dtype=float)
        if len(dtes) < 2:
            continue
        for target in target_dtes:
            interpolation_mode = "interpolated"
            if target < dtes.min():
                if dtes.min() - target > max_extrapolation_days:
                    continue
                left_index, right_index = 0, 1
                interpolation_mode = "near_extrapolation"
            elif target > dtes.max():
                if target - dtes.max() > max_extrapolation_days:
                    continue
                left_index, right_index = len(dtes) - 2, len(dtes) - 1
                interpolation_mode = "near_extrapolation"
            else:
                left_index = max(int(np.searchsorted(dtes, target, side="right")) - 1, 0)
                right_index = min(left_index + 1, len(group) - 1)
            values: dict[str, float] = {}
            for column in variance_columns:
                total_variance = group[column].to_numpy(dtype=float) ** 2 * dtes / 365.0
                x0, x1 = dtes[left_index], dtes[right_index]
                y0, y1 = total_variance[left_index], total_variance[right_index]
                weight = 0.0 if x1 == x0 else (target - x0) / (x1 - x0)
                interpolated_variance = float(y0 + weight * (y1 - y0))
                values[column] = math.sqrt(max(interpolated_variance * 365.0 / target, 0.0))
            quality = float(
                min(
                    group.iloc[left_index]["quality_score"],
                    group.iloc[right_index]["quality_score"],
                )
            )
            if interpolation_mode == "near_extrapolation":
                quality *= 0.75
            rows.append(
                {
                    "analysis_date": analysis_date,
                    "asset": asset,
                    "tenor_dte": int(target),
                    **values,
                    "downside_skew": values["put25_iv"] - values["atm_iv"],
                    "butterfly": 0.5 * (values["put25_iv"] + values["call25_iv"])
                    - values["atm_iv"],
                    "quality_score": quality,
                    "left_listed_dte": float(dtes[left_index]),
                    "right_listed_dte": float(dtes[right_index]),
                    "interpolation_mode": interpolation_mode,
                }
            )
    return pd.DataFrame(rows)


def make_feature_matrix(
    constant_maturity: pd.DataFrame, *, min_quality: float = 0.0
) -> pd.DataFrame:
    if constant_maturity.empty:
        return pd.DataFrame()
    work = constant_maturity.copy()
    low_quality = work["quality_score"].lt(min_quality)
    pieces: list[pd.DataFrame] = []
    for metric in ("atm_iv", "downside_skew", "butterfly"):
        work.loc[low_quality, metric] = np.nan
        pivot = work.pivot_table(
            index="analysis_date", columns=["asset", "tenor_dte"], values=metric
        )
        pivot.columns = [f"{asset}_{metric}_{int(tenor)}" for asset, tenor in pivot.columns]
        pieces.append(pivot)
    quality = work.pivot_table(
        index="analysis_date", columns=["asset", "tenor_dte"], values="quality_score"
    )
    quality.columns = [f"{asset}_quality_{int(tenor)}" for asset, tenor in quality.columns]
    pieces.append(quality)
    return pd.concat(pieces, axis=1).sort_index().reset_index()


class SurfacePipeline:
    def __init__(self, config: MonitorConfig) -> None:
        self.config = config
        self.rates = load_rate_curve(config)

    def _load_chain(self, date_key: str) -> pd.DataFrame:
        selection_path = self.config.paths.raw / "universe" / f"{date_key}.parquet"
        statistics_path = self.config.paths.raw / "statistics" / "options" / f"{date_key}.parquet"
        if not selection_path.exists() or not statistics_path.exists():
            return pd.DataFrame()
        selection = pd.read_parquet(selection_path)
        statistics = pd.read_parquet(statistics_path)
        settlement_rows = statistics["stat_type"].eq(STAT_SETTLEMENT)
        settlement_reference = pd.to_datetime(statistics["ts_ref"], utc=True).dt.date
        stale_settlement = settlement_rows & settlement_reference.ne(pd.Timestamp(date_key).date())
        statistics = statistics.loc[~stale_settlement].copy()
        pivot = pivot_statistics(statistics)
        chain = selection.merge(pivot, left_on="raw_symbol", right_on="symbol", how="left")
        for column in ("open_interest", "volume"):
            chain[column] = chain.get(column, 0.0).fillna(0.0)
        chain["analysis_date"] = pd.Timestamp(date_key)
        chain["expiration"] = pd.to_datetime(chain["expiration"], utc=True)
        valuation_time = pd.Timestamp(date_key, tz="UTC") + pd.Timedelta(hours=18, minutes=30)
        chain["time_years"] = (
            (chain["expiration"] - valuation_time).dt.total_seconds() / (365.0 * 86_400.0)
        ).clip(lower=1e-8)
        rate = rate_as_of(
            self.rates,
            pd.Timestamp(date_key),
            float(self.config.pricing["default_rate"]),
        )
        chain["rate"] = rate
        chain["implied_vol"] = chain.get("venue_iv", np.nan)
        valid_venue = chain["implied_vol"].between(
            float(self.config.surface["min_iv"]), float(self.config.surface["max_iv"])
        )
        chain["iv_source"] = np.where(valid_venue, "venue_settlement", "missing")

        # Missing venue IVs are uncommon. Invert only plausible settlement
        # prices with the American tree, preserving runtime for the long study.
        missing = chain.index[
            ~valid_venue
            & chain.get("settlement", pd.Series(index=chain.index, dtype=float)).notna()
            & chain["futures_price"].gt(0)
            & chain["strike_price"].gt(0)
        ]
        for index in missing:
            row = chain.loc[index]
            value = implied_volatility(
                float(row["settlement"]),
                float(row["futures_price"]),
                float(row["strike_price"]),
                float(row["time_years"]),
                rate,
                str(row["instrument_class"]),
                american=True,
                steps=min(int(self.config.pricing["tree_steps"]), 80),
                lower=float(self.config.pricing["iv_lower"]),
                upper=float(self.config.pricing["iv_upper"]),
            )
            if np.isfinite(value):
                chain.at[index, "implied_vol"] = value
                chain.at[index, "iv_source"] = "american_tree"
        return chain

    def _process_date(
        self, date_key: str
    ) -> tuple[pd.DataFrame, list[dict[str, Any]], list[pd.DataFrame], list[dict[str, Any]]]:
        chain = self._load_chain(date_key)
        surface_rows: list[dict[str, Any]] = []
        fitted_points: list[pd.DataFrame] = []
        rejected: list[dict[str, Any]] = []
        if chain.empty:
            return chain, surface_rows, fitted_points, rejected
        for keys, group in chain.groupby(["asset", "expiration"], sort=True):
            try:
                row, points = fit_expiry_surface(group, self.config)
                surface_rows.append(row)
                fitted_points.append(points)
            except (ValueError, ArithmeticError) as exc:
                rejected.append(
                    {
                        "analysis_date": date_key,
                        "asset": keys[0],
                        "expiration": str(keys[1]),
                        "reason": str(exc),
                    }
                )
        return chain, surface_rows, fitted_points, rejected

    def run(self) -> dict[str, int]:
        selection_dir = self.config.paths.raw / "universe"
        date_keys = sorted(path.stem for path in selection_dir.glob("*.parquet"))
        condition_path = self.config.paths.raw / "dataset_conditions.parquet"
        excluded_dates = pd.DataFrame(columns=["date", "condition", "reason"])
        if condition_path.exists():
            conditions = pd.read_parquet(condition_path)
            conditions["date"] = pd.to_datetime(conditions["date"])
            requested = conditions[conditions["date"].dt.strftime("%Y-%m-%d").isin(date_keys)]
            excluded_dates = requested[requested["condition"].ne("available")].copy()
            excluded_dates["reason"] = "Databento dataset condition is not available"
            excluded_keys = set(excluded_dates["date"].dt.strftime("%Y-%m-%d"))
            date_keys = [value for value in date_keys if value not in excluded_keys]
        chains: list[pd.DataFrame] = []
        surface_rows: list[dict[str, Any]] = []
        fitted_points: list[pd.DataFrame] = []
        rejected: list[dict[str, Any]] = []
        workers = min(int(self.config.data.get("max_workers", 4)), len(date_keys))
        with ProcessPoolExecutor(max_workers=max(workers, 1)) as pool:
            futures = {
                pool.submit(_process_surface_date, self.config, date_key): date_key
                for date_key in date_keys
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                chain, rows, points, rejections = future.result()
                if not chain.empty:
                    chains.append(chain)
                surface_rows.extend(rows)
                fitted_points.extend(points)
                rejected.extend(rejections)
                LOGGER.info(
                    "surface progress: %s/%s (%s)", completed, len(date_keys), futures[future]
                )

        chain_frame = pd.concat(chains, ignore_index=True) if chains else pd.DataFrame()
        expiry_frame = pd.DataFrame(surface_rows)
        point_frame = (
            pd.concat(fitted_points, ignore_index=True) if fitted_points else pd.DataFrame()
        )
        if not chain_frame.empty:
            chain_frame = chain_frame.sort_values(
                ["analysis_date", "asset", "expiration", "strike_price", "instrument_class"]
            ).reset_index(drop=True)
        if not expiry_frame.empty:
            expiry_frame = expiry_frame.sort_values(
                ["analysis_date", "asset", "expiration"]
            ).reset_index(drop=True)
        if not point_frame.empty:
            point_frame = point_frame.sort_values(
                ["analysis_date", "asset", "expiration", "strike_price", "instrument_class"]
            ).reset_index(drop=True)
        constant = (
            interpolate_constant_maturity(
                expiry_frame,
                [int(value) for value in self.config.universe["target_dtes"]],
                max_extrapolation_days=int(
                    self.config.surface.get("max_constant_maturity_extrapolation_days", 0)
                ),
            )
            if not expiry_frame.empty
            else pd.DataFrame()
        )
        features = make_feature_matrix(
            constant,
            min_quality=float(self.config.surface.get("min_quality_for_signal", 0.0)),
        )
        rejection_frame = pd.DataFrame(rejected)
        outputs = {
            "option_chain": chain_frame,
            "expiry_surfaces": expiry_frame,
            "surface_points": point_frame,
            "constant_maturity": constant,
            "feature_matrix": features,
            "surface_rejections": rejection_frame,
            "excluded_dates": excluded_dates,
        }
        for name, frame in outputs.items():
            _atomic_parquet(frame, self.config.paths.processed / f"{name}.parquet")
        write_surface_manifest(self.config)
        return {name: len(frame) for name, frame in outputs.items()}


def _process_surface_date(
    config: MonitorConfig, date_key: str
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[pd.DataFrame], list[dict[str, Any]]]:
    """Spawn-safe entry point for one CPU-bound valuation date."""

    return SurfacePipeline(config)._process_date(date_key)
