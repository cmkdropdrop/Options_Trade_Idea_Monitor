"""Receiver-safe diagnostics for the current listed-expiry volatility-smile fits.

The trade-idea feature panel is built from daily BBO option snapshots.  This module
recreates that same liquidity-weighted robust quadratic fit from the already loaded
snapshot rows, then publishes only rounded bins and aggregate calibration metrics.
Symbols, strikes, quotes, sizes and market timestamps never leave the local calculation.

The fit is a compact monitoring parameterisation, not an arbitrage-free SVI/SABR model.
Its metrics describe in-sample calibration and approximate leave-one-out residuals; they
are not out-of-sample forecasting statistics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

FIT_METHOD_VERSION: Final = "LIQUIDITY_WEIGHTED_HUBER_QUADRATIC_V1"
ASSET_LABELS: Final[Mapping[str, str]] = {"LO": "WTI", "ON": "Henry Hub"}

_REQUIRED_COLUMNS: Final = {
    "analysis_date",
    "asset",
    "expiration",
    "instrument_class",
    "strike_price",
    "futures_price",
    "dte",
    "mid",
    "implied_vol",
    "bid_iv",
    "ask_iv",
    "iv_spread",
    "log_moneyness",
    "relative_spread",
    "quote_coverage",
    "bid_size",
    "ask_size",
}


class SurfaceFitDiagnosticError(ValueError):
    """Raised when a current BBO snapshot cannot support a fit diagnostic."""


def _weighted_average(values: pd.Series, weights: pd.Series) -> float:
    clean = np.isfinite(values.to_numpy(dtype=float)) & np.isfinite(
        weights.to_numpy(dtype=float)
    )
    if not bool(clean.any()):
        return float("nan")
    value_array = values.to_numpy(dtype=float)[clean]
    weight_array = np.maximum(weights.to_numpy(dtype=float)[clean], 1e-12)
    return float(np.average(value_array, weights=weight_array))


def _fit_robust_quadratic(
    log_moneyness: np.ndarray,
    implied_volatility: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    design = np.column_stack(
        [np.ones(len(log_moneyness)), log_moneyness, log_moneyness**2]
    )
    safe_weights = np.maximum(np.asarray(weights, dtype=float), 1e-8)
    model = HuberRegressor(
        fit_intercept=False,
        epsilon=1.35,
        alpha=1e-5,
        max_iter=300,
        tol=1e-8,
    )
    try:
        model.fit(design, implied_volatility, sample_weight=safe_weights)
        coefficients = np.asarray(model.coef_, dtype=float)
    except ValueError:
        weighted_design = design * np.sqrt(safe_weights[:, None])
        weighted_target = implied_volatility * np.sqrt(safe_weights)
        coefficients = np.linalg.lstsq(
            weighted_design, weighted_target, rcond=None
        )[0]
    fitted = design @ coefficients
    residual = implied_volatility - fitted
    weighted_rmse = math.sqrt(float(np.average(residual**2, weights=safe_weights)))
    center = float(np.median(residual))
    residual_scale = 1.4826 * float(np.median(np.abs(residual - center)))
    return coefficients, fitted, weighted_rmse, residual_scale


def _approximate_loo_residuals(
    log_moneyness: np.ndarray,
    observed: np.ndarray,
    weights: np.ndarray,
    fitted: np.ndarray,
) -> np.ndarray:
    """Weighted linear-model PRESS residuals around the robust fitted shape."""

    design = np.column_stack(
        [np.ones(len(log_moneyness)), log_moneyness, log_moneyness**2]
    )
    safe_weights = np.maximum(np.asarray(weights, dtype=float), 1e-10)
    inverse = np.linalg.pinv(design.T @ (safe_weights[:, None] * design))
    leverage = safe_weights * np.einsum("ij,jk,ik->i", design, inverse, design)
    return (observed - fitted) / np.maximum(1.0 - leverage, 0.05)


def _listed_quote_shape_violations(group: pd.DataFrame) -> tuple[int, int]:
    monotonicity = 0
    convexity = 0
    for kind, side in group.groupby("instrument_class", sort=False):
        ordered = (
            side.groupby("strike_price", as_index=False)["mid"]
            .median()
            .sort_values("strike_price")
        )
        if len(ordered) < 3:
            continue
        price_change = np.diff(ordered["mid"].to_numpy(dtype=float))
        tolerance = max(float(ordered["mid"].median()) * 0.002, 1e-8)
        if kind == "C":
            monotonicity += int(np.sum(price_change > tolerance))
        else:
            monotonicity += int(np.sum(price_change < -tolerance))
        strike_change = np.diff(ordered["strike_price"].to_numpy(dtype=float))
        slopes = price_change / np.maximum(strike_change, 1e-12)
        convexity += int(np.sum(np.diff(slopes) < -tolerance))
    return monotonicity, convexity


def _composite_quality(
    group: pd.DataFrame,
    *,
    weighted_rmse: float,
    shape_violations: int,
) -> float:
    unique_strikes = int(group["strike_price"].nunique())
    coverage = float(group["log_moneyness"].max() - group["log_moneyness"].min())
    n_score = min(unique_strikes / 16.0, 1.0)
    coverage_score = min(coverage / 0.45, 1.0)
    rmse_score = math.exp(-weighted_rmse / 0.035)
    spread_score = math.exp(-float(group["relative_spread"].median()) / 0.30)
    quote_score = float(group["quote_coverage"].median())
    shape_score = math.exp(-0.25 * shape_violations)
    return float(
        np.clip(
            0.20 * n_score
            + 0.18 * coverage_score
            + 0.22 * rmse_score
            + 0.15 * spread_score
            + 0.15 * quote_score
            + 0.10 * shape_score,
            0.0,
            1.0,
        )
    )


def _aggregate_bins(frame: pd.DataFrame, *, bins: int) -> list[dict[str, Any]]:
    unique_x = int(frame["log_moneyness"].nunique())
    bin_count = max(1, min(int(bins), unique_x))
    lower = float(frame["log_moneyness"].min())
    upper = float(frame["log_moneyness"].max())
    if math.isclose(lower, upper):
        categories = pd.Series(np.zeros(len(frame), dtype=int), index=frame.index)
    else:
        edges = np.linspace(lower, upper, bin_count + 1)
        categories = pd.cut(
            frame["log_moneyness"],
            bins=edges,
            labels=False,
            include_lowest=True,
            duplicates="drop",
        )
    work = frame.assign(_bin=categories)
    rows: list[dict[str, Any]] = []
    for (_, option_kind), sample in work.groupby(
        ["_bin", "instrument_class"], sort=True, observed=True
    ):
        weights = sample["liquidity_weight"]
        observed_iv = _weighted_average(sample["implied_vol"], weights)
        fitted_iv = _weighted_average(sample["fitted_iv"], weights)
        inside = float(sample["fit_inside_iv_band"].mean())
        rows.append(
            {
                "option_side": "CALL" if str(option_kind) == "C" else "PUT",
                "log_moneyness": round(
                    _weighted_average(sample["log_moneyness"], weights), 5
                ),
                "observed_iv_vol_points": round(100.0 * observed_iv, 4),
                "fitted_iv_vol_points": round(100.0 * fitted_iv, 4),
                "residual_vol_points": round(100.0 * (observed_iv - fitted_iv), 4),
                "fit_inside_iv_band_fraction": round(inside, 4),
                "observations": int(len(sample)),
            }
        )
    return rows


def _fit_one_smile(
    group: pd.DataFrame,
    *,
    bins: int,
    curve_points: int,
    min_iv: float,
    max_iv: float,
    max_abs_log_moneyness: float,
    min_points: int,
    min_side_points: int,
) -> tuple[dict[str, Any], pd.DataFrame] | None:
    valid = group[
        group["implied_vol"].between(min_iv, max_iv)
        & group["log_moneyness"].abs().le(max_abs_log_moneyness)
        & group["relative_spread"].lt(2.0)
    ].copy()
    otm = (
        valid["instrument_class"].eq("C")
        & valid["strike_price"].ge(0.995 * valid["futures_price"])
    ) | (
        valid["instrument_class"].eq("P")
        & valid["strike_price"].le(1.005 * valid["futures_price"])
    )
    valid = valid[otm].copy()
    if len(valid) < min_points or any(
        int(valid["instrument_class"].eq(kind).sum()) < min_side_points
        for kind in ("C", "P")
    ):
        return None
    valid["liquidity_weight"] = (
        valid["quote_coverage"]
        * np.sqrt(
            valid["bid_size"].clip(lower=0)
            + valid["ask_size"].clip(lower=0)
            + 1.0
        )
        / valid["relative_spread"].clip(lower=0.002)
    ).clip(upper=1_000.0)

    x = valid["log_moneyness"].to_numpy(dtype=float)
    observed = valid["implied_vol"].to_numpy(dtype=float)
    weights = valid["liquidity_weight"].to_numpy(dtype=float)
    coefficients, fitted, weighted_rmse, residual_scale = _fit_robust_quadratic(
        x, observed, weights
    )
    valid["fitted_iv"] = fitted
    valid["residual"] = observed - fitted
    valid["loo_residual"] = _approximate_loo_residuals(
        x, observed, weights, fitted
    )
    finite_band = valid["bid_iv"].notna() & valid["ask_iv"].notna()
    valid["fit_inside_iv_band"] = finite_band & valid["fitted_iv"].between(
        valid["bid_iv"], valid["ask_iv"]
    )
    band_sample = valid[finite_band]
    inside_fraction = (
        float(band_sample["fit_inside_iv_band"].mean())
        if not band_sample.empty
        else 0.0
    )
    loo_rmse = math.sqrt(
        float(np.average(valid["loo_residual"] ** 2, weights=weights))
    )
    monotonicity, convexity = _listed_quote_shape_violations(valid)
    quality = _composite_quality(
        valid,
        weighted_rmse=weighted_rmse,
        shape_violations=monotonicity + convexity,
    )
    curve_x = np.linspace(float(x.min()), float(x.max()), int(curve_points))
    curve_design = np.column_stack(
        [np.ones(len(curve_x)), curve_x, curve_x**2]
    )
    curve_iv = np.clip(curve_design @ coefficients, min_iv, max_iv)
    asset = str(valid["asset"].iloc[0])
    dte = float(valid["dte"].median())
    result = {
        "smile_id": f"{asset}-{int(round(dte))}D-LISTED-SMILE",
        "market": ASSET_LABELS.get(asset, asset),
        "dte_days": round(dte, 2),
        "n_observations": int(len(valid)),
        "n_strikes": int(valid["strike_price"].nunique()),
        "weighted_rmse_vol_points": round(100.0 * weighted_rmse, 4),
        "approximate_loo_rmse_vol_points": round(100.0 * loo_rmse, 4),
        "robust_residual_scale_vol_points": round(100.0 * residual_scale, 4),
        "median_absolute_residual_vol_points": round(
            100.0 * float(valid["residual"].abs().median()), 4
        ),
        "p90_absolute_residual_vol_points": round(
            100.0 * float(valid["residual"].abs().quantile(0.90)), 4
        ),
        "median_iv_band_width_vol_points": round(
            100.0 * float(valid["iv_spread"].median()), 4
        ),
        "fit_inside_iv_band_fraction": round(float(inside_fraction), 4),
        "log_moneyness_coverage": round(float(x.max() - x.min()), 5),
        "composite_data_quality_score": round(quality, 4),
        "listed_quote_monotonicity_violations": int(monotonicity),
        "listed_quote_convexity_violations": int(convexity),
        "binned_observations": _aggregate_bins(valid, bins=bins),
        "fit_curve": [
            {
                "log_moneyness": round(float(grid_x), 5),
                "fitted_iv_vol_points": round(100.0 * float(grid_iv), 4),
            }
            for grid_x, grid_iv in zip(curve_x, curve_iv, strict=True)
        ],
    }
    return result, valid


def build_current_surface_fit_diagnostics(
    option_snapshots: pd.DataFrame,
    *,
    as_of: str | pd.Timestamp,
    bins: int = 10,
    curve_points: int = 81,
    min_iv: float = 0.03,
    max_iv: float = 3.0,
    max_abs_log_moneyness: float = 0.75,
    min_points: int = 8,
    min_side_points: int = 3,
) -> dict[str, Any]:
    """Fit every listed smile on ``as_of`` and return rounded public aggregates."""

    if not isinstance(option_snapshots, pd.DataFrame) or option_snapshots.empty:
        raise SurfaceFitDiagnosticError("option_snapshots must be a non-empty DataFrame")
    missing = sorted(_REQUIRED_COLUMNS - set(option_snapshots.columns))
    if missing:
        raise SurfaceFitDiagnosticError(
            f"option_snapshots are missing fit-diagnostic columns: {missing}"
        )
    if bins < 2 or curve_points < 3:
        raise SurfaceFitDiagnosticError("fit diagnostics require at least two bins and three curve points")
    target = pd.Timestamp(as_of)
    if target.tzinfo is not None:
        target = target.tz_localize(None)
    target = target.normalize()
    dates = pd.to_datetime(option_snapshots["analysis_date"], errors="coerce", utc=True)
    dates = dates.dt.tz_convert(None).dt.normalize()
    current = option_snapshots[dates.eq(target)].copy()
    if current.empty:
        raise SurfaceFitDiagnosticError(
            f"no option snapshot rows exist for requested as_of {target.date().isoformat()}"
        )

    smiles: list[dict[str, Any]] = []
    fit_frames: list[pd.DataFrame] = []
    rejected = 0
    for _, group in current.groupby(["asset", "expiration"], sort=True):
        fitted = _fit_one_smile(
            group,
            bins=bins,
            curve_points=curve_points,
            min_iv=float(min_iv),
            max_iv=float(max_iv),
            max_abs_log_moneyness=float(max_abs_log_moneyness),
            min_points=int(min_points),
            min_side_points=int(min_side_points),
        )
        if fitted is None:
            rejected += 1
            continue
        summary, fit_frame = fitted
        smiles.append(summary)
        fit_frames.append(fit_frame)
    if not smiles:
        raise SurfaceFitDiagnosticError(
            f"no listed smile passed fit requirements on {target.date().isoformat()}"
        )
    order = {label: index for index, label in enumerate(ASSET_LABELS.values())}
    smiles.sort(key=lambda row: (order.get(str(row["market"]), 999), row["dte_days"]))
    all_points = pd.concat(fit_frames, ignore_index=True)
    all_weights = all_points["liquidity_weight"].to_numpy(dtype=float)
    aggregate_rmse = math.sqrt(
        float(np.average(all_points["residual"] ** 2, weights=all_weights))
    )
    aggregate_loo_rmse = math.sqrt(
        float(np.average(all_points["loo_residual"] ** 2, weights=all_weights))
    )
    finite_band = all_points["bid_iv"].notna() & all_points["ask_iv"].notna()
    aggregate_inside = float(
        all_points.loc[finite_band, "fit_inside_iv_band"].mean()
    )
    return {
        "as_of": target.date().isoformat(),
        "scope": "CURRENT_LISTED_EXPIRY_SMILE_CALIBRATION_DIAGNOSTIC",
        "method": "Liquidity-weighted robust quadratic Huber fit in log-moneyness",
        "method_version": FIT_METHOD_VERSION,
        "interpretation": (
            "Observed points are rounded liquidity-weighted moneyness-bin aggregates. "
            "RMSE is in-sample calibration error; approximate LOO RMSE is a local stability "
            "diagnostic. Neither is out-of-sample forecast performance."
        ),
        "parameterization_boundary": (
            "Compact monitoring fit, not a fully arbitrage-free SVI/SABR surface. Listed-quote "
            "shape violations and the composite data-quality score are reported separately."
        ),
        "data_boundary": {
            "individual_option_rows_included": False,
            "observations_are_binned_aggregates": True,
            "symbols_strikes_quotes_sizes_or_timestamps_included": False,
        },
        "aggregate": {
            "listed_smiles": int(len(smiles)),
            "fit_observations": int(len(all_points)),
            "rejected_listed_smiles": int(rejected),
            "weighted_rmse_vol_points": round(100.0 * aggregate_rmse, 4),
            "approximate_loo_rmse_vol_points": round(
                100.0 * aggregate_loo_rmse, 4
            ),
            "fit_inside_iv_band_fraction": round(float(aggregate_inside), 4),
            "listed_quote_shape_violations": int(
                sum(
                    row["listed_quote_monotonicity_violations"]
                    + row["listed_quote_convexity_violations"]
                    for row in smiles
                )
            ),
        },
        "smiles": smiles,
    }


def write_surface_fit_diagnostic_figure(
    diagnostics: Mapping[str, Any], output_path: str | Path
) -> Path:
    """Render all current listed smiles from the receiver-safe aggregate payload."""

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    smiles = diagnostics.get("smiles")
    if not isinstance(smiles, list) or not smiles:
        raise SurfaceFitDiagnosticError("fit diagnostics contain no smiles to plot")
    if len(smiles) > 7:
        raise SurfaceFitDiagnosticError("static fit overview supports at most seven smiles")
    figure, axes = plt.subplots(2, 4, figsize=(18, 9.5))
    flat_axes = list(axes.flat)
    figure.patch.set_facecolor("#f7f8fa")
    for axis in flat_axes:
        axis.set_facecolor("white")

    side_style = {
        "PUT": ("o", "#277da1"),
        "CALL": ("s", "#43aa8b"),
    }
    for axis, smile in zip(flat_axes, smiles, strict=False):
        curve = smile["fit_curve"]
        bins = smile["binned_observations"]
        curve_x = [row["log_moneyness"] for row in curve]
        curve_y = [row["fitted_iv_vol_points"] for row in curve]
        axis.plot(curve_x, curve_y, color="#f3722c", linewidth=2.2, zorder=2)
        for row in bins:
            x = float(row["log_moneyness"])
            observed = float(row["observed_iv_vol_points"])
            fitted = float(row["fitted_iv_vol_points"])
            inside = float(row["fit_inside_iv_band_fraction"])
            axis.plot(
                [x, x],
                [fitted, observed],
                color="#d73027" if inside < 0.5 else "#aeb6bf",
                alpha=0.65,
                linewidth=1.1,
                zorder=1,
            )
            marker, color = side_style.get(str(row["option_side"]), ("o", "#555555"))
            axis.scatter(
                [x],
                [observed],
                marker=marker,
                s=26 + 5 * math.sqrt(int(row["observations"])),
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
        axis.axvline(0.0, color="#c8cdd3", linewidth=0.8, linestyle="--")
        axis.grid(color="#e4e7eb", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.set_title(
            f"{smile['market']} · listed ~{smile['dte_days']:.0f}D",
            loc="left",
            fontsize=10.5,
            weight="bold",
        )
        axis.text(
            0.02,
            0.98,
            (
                f"n={smile['n_observations']} · RMSE "
                f"{smile['weighted_rmse_vol_points']:.2f} vol pts\n"
                f"approx. LOO {smile['approximate_loo_rmse_vol_points']:.2f} · "
                f"inside band {smile['fit_inside_iv_band_fraction']:.0%}"
            ),
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            color="#4f5964",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2},
        )
        axis.set_xlabel("Log-moneyness log(K/F)", fontsize=8.5)
        axis.set_ylabel("Implied volatility (vol points)", fontsize=8.5)
        axis.tick_params(labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)

    summary_axis = flat_axes[-1]
    labels = [f"{row['market']} ~{row['dte_days']:.0f}D" for row in smiles]
    y = np.arange(len(smiles), dtype=float)
    rmse = [float(row["weighted_rmse_vol_points"]) for row in smiles]
    loo = [float(row["approximate_loo_rmse_vol_points"]) for row in smiles]
    summary_axis.barh(y + 0.17, rmse, height=0.30, color="#577590", label="In-sample RMSE")
    summary_axis.barh(y - 0.17, loo, height=0.30, color="#f94144", label="Approx. LOO RMSE")
    summary_axis.set_yticks(y, labels=labels, fontsize=8)
    summary_axis.invert_yaxis()
    summary_axis.set_xlabel("Calibration error (vol points)", fontsize=8.5)
    summary_axis.set_title(
        "Fit error across every listed smile", loc="left", weight="bold", pad=28
    )
    summary_axis.grid(axis="x", color="#e4e7eb", linewidth=0.7)
    summary_axis.set_axisbelow(True)
    summary_axis.legend(frameon=False, fontsize=8, loc="lower right")
    summary_axis.spines[["top", "right", "left"]].set_visible(False)
    aggregate = diagnostics["aggregate"]
    summary_axis.text(
        0.0,
        1.015,
        (
            f"All smiles: RMSE {aggregate['weighted_rmse_vol_points']:.2f} · "
            f"approx. LOO {aggregate['approximate_loo_rmse_vol_points']:.2f} · "
            f"inside band {aggregate['fit_inside_iv_band_fraction']:.0%} · "
            f"shape violations {aggregate['listed_quote_shape_violations']}"
        ),
        transform=summary_axis.transAxes,
        fontsize=7.7,
        color="#4f5964",
        va="bottom",
    )

    legend = [
        Line2D([0], [0], color="#f3722c", linewidth=2.2, label="Robust fitted smile"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#277da1",
            markeredgecolor="white",
            label="Binned put IV",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="#43aa8b",
            markeredgecolor="white",
            label="Binned call IV",
        ),
        Line2D([0], [0], color="#d73027", linewidth=1.2, label="Mostly outside IV band"),
    ]
    figure.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        frameon=False,
        ncol=2,
        fontsize=8.5,
    )
    figure.suptitle(
        f"Current listed-expiry volatility-smile fits — {diagnostics['as_of']}",
        x=0.045,
        y=0.985,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    figure.text(
        0.045,
        0.948,
        (
            "Dots are liquidity-weighted aggregates, not individual quotes. Vertical segments "
            "show observed-minus-fitted differences; red highlights bins mostly outside the "
            "underlying IV band."
        ),
        ha="left",
        fontsize=9.0,
        color="#4f5964",
    )
    figure.text(
        0.045,
        0.012,
        (
            "Calibration diagnostic only: the robust quadratic is compact and transparent but "
            "not a fully arbitrage-free SVI/SABR parameterisation. Composite quality is not "
            "the same as fit accuracy."
        ),
        ha="left",
        fontsize=8.2,
        color="#4f5964",
    )
    figure.subplots_adjust(top=0.91, bottom=0.075, left=0.06, right=0.985, hspace=0.34, wspace=0.25)
    target = Path(output_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return target
