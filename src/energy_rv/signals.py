from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .config import MonitorConfig
from .provenance import write_signal_manifest

LOGGER = logging.getLogger(__name__)
FEATURE_PATTERN = re.compile(r"^(LO|ON)_(atm_iv|downside_skew|butterfly)_(\d+)$")
FEATURE_EVENT_COLUMNS = [
    "event_id",
    "event_date",
    "feature",
    "asset",
    "metric",
    "tenor_dte",
    "event_score",
    "diagnostic_direction",
    "event_value",
    "quality_score",
]
MARKOUT_COLUMNS = [
    "event_date",
    "event_id",
    "feature",
    "asset",
    "metric",
    "tenor_dte",
    "event_score",
    "diagnostic_direction",
    "horizon_observations",
    "future_observation_date",
    "event_value",
    "future_observation_value",
    "markout",
    "markout_vol_points",
    "future_observation_score",
    "moved_toward_zero",
    "direction_consistent",
    "quality_score",
]


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def _mad(values: np.ndarray, axis: int = 0) -> np.ndarray:
    median = np.nanmedian(values, axis=axis)
    deviations = np.nanmedian(np.abs(values - median), axis=axis)
    return np.maximum(1.4826 * deviations, 1e-6)


def parse_feature(feature: str) -> tuple[str, str, int]:
    match = FEATURE_PATTERN.match(feature)
    if not match:
        raise ValueError(f"Not a surface feature: {feature}")
    return match.group(1), match.group(2), int(match.group(3))


def value_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if FEATURE_PATTERN.match(str(column))]


def _seasonal_design(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    month = pd.DatetimeIndex(dates).month.to_numpy(dtype=float)
    angle = 2.0 * np.pi * (month - 1.0) / 12.0
    return np.column_stack([np.ones(len(month)), np.sin(angle), np.cos(angle)])


@dataclass
class FeatureTransform:
    fill: np.ndarray
    seasonal_coefficients: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    is_seasonal: np.ndarray

    def seasonal_expected(self, dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        design = _seasonal_design(dates)
        harmonic = design @ self.seasonal_coefficients
        constant = np.broadcast_to(self.seasonal_coefficients[0], harmonic.shape)
        return np.where(self.is_seasonal[None, :], harmonic, constant)

    def transform(self, values: np.ndarray, dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        filled = np.where(np.isfinite(values), values, self.fill)
        residual = filled - self.seasonal_expected(dates)
        return (residual - self.center) / self.scale

    def inverse_expected(
        self, standardized: np.ndarray, dates: pd.Series | pd.DatetimeIndex
    ) -> np.ndarray:
        return self.seasonal_expected(dates) + self.center + standardized * self.scale


def fit_feature_transform(
    values: np.ndarray,
    dates: pd.Series | pd.DatetimeIndex,
    columns: list[str],
    *,
    seasonal_harmonics: bool,
) -> FeatureTransform:
    fill = np.nanmedian(values, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    filled = np.where(np.isfinite(values), values, fill)
    design = _seasonal_design(dates)
    coefficients = np.zeros((design.shape[1], filled.shape[1]), dtype=float)
    is_seasonal = np.array(
        [seasonal_harmonics and column.startswith("ON_") for column in columns], dtype=bool
    )
    for column_index in range(filled.shape[1]):
        if is_seasonal[column_index]:
            coefficients[:, column_index] = np.linalg.lstsq(
                design, filled[:, column_index], rcond=None
            )[0]
        else:
            coefficients[0, column_index] = np.nanmedian(filled[:, column_index])
    seasonal = design @ coefficients
    constant = np.broadcast_to(coefficients[0], seasonal.shape)
    expected = np.where(is_seasonal[None, :], seasonal, constant)
    residual = filled - expected
    center = np.nanmedian(residual, axis=0)
    scale = _mad(residual, axis=0)
    return FeatureTransform(fill, coefficients, center, scale, is_seasonal)


class RollingFactorModel:
    def __init__(self, config: MonitorConfig) -> None:
        self.config = config

    def fit_predict(self, feature_matrix: pd.DataFrame) -> pd.DataFrame:
        frame = feature_matrix.copy().sort_values("analysis_date").reset_index(drop=True)
        frame["analysis_date"] = pd.to_datetime(frame["analysis_date"])
        columns = value_columns(frame)
        if not columns:
            return pd.DataFrame()
        values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        window = int(self.config.signals["training_observations"])
        minimum = int(self.config.signals["min_training_observations"])
        requested_components = int(self.config.signals["pca_components"])
        seasonal = bool(self.config.signals.get("seasonal_harmonics", True))
        rows: list[dict[str, Any]] = []
        for current_index in range(minimum, len(frame)):
            start_index = max(0, current_index - window)
            train_values = values[start_index:current_index]
            train_dates = frame.loc[start_index : current_index - 1, "analysis_date"]
            current_values = values[current_index : current_index + 1]
            current_date = frame.loc[current_index, "analysis_date"]
            transform = fit_feature_transform(
                train_values,
                train_dates,
                columns,
                seasonal_harmonics=seasonal,
            )
            train_standardized = transform.transform(train_values, train_dates)
            current_standardized = transform.transform(
                current_values, pd.DatetimeIndex([current_date])
            )
            component_count = max(
                1,
                min(
                    requested_components,
                    train_standardized.shape[0] - 1,
                    train_standardized.shape[1] - 1,
                ),
            )
            model = PCA(n_components=component_count, svd_solver="full")
            model.fit(train_standardized)
            train_reconstructed = model.inverse_transform(model.transform(train_standardized))
            current_reconstructed = model.inverse_transform(model.transform(current_standardized))
            train_factor_residual = train_standardized - train_reconstructed
            factor_residual_scale = np.maximum(_mad(train_factor_residual, axis=0), 0.10)
            current_factor_residual = current_standardized[0] - current_reconstructed[0]
            scores = current_factor_residual / factor_residual_scale
            expected_raw = transform.inverse_expected(
                current_reconstructed, pd.DatetimeIndex([current_date])
            )[0]
            raw_residual_scale = factor_residual_scale * transform.scale
            explained = float(model.explained_variance_ratio_.sum())

            for column_index, feature in enumerate(columns):
                observed = current_values[0, column_index]
                if not np.isfinite(observed):
                    continue
                asset, metric, tenor = parse_feature(feature)
                quality_column = f"{asset}_quality_{tenor}"
                quality = (
                    frame.loc[current_index, quality_column]
                    if quality_column in frame
                    else math.nan
                )
                rows.append(
                    {
                        "analysis_date": current_date,
                        "feature": feature,
                        "asset": asset,
                        "metric": metric,
                        "tenor_dte": tenor,
                        "observed": float(observed),
                        "expected": float(expected_raw[column_index]),
                        "residual": float(observed - expected_raw[column_index]),
                        "residual_scale": float(raw_residual_scale[column_index]),
                        "score": float(scores[column_index]),
                        "quality_score": float(quality) if np.isfinite(quality) else math.nan,
                        "training_start": frame.loc[start_index, "analysis_date"],
                        "training_end": frame.loc[current_index - 1, "analysis_date"],
                        "training_observations": current_index - start_index,
                        "pca_components": component_count,
                        "factor_variance_explained": explained,
                    }
                )
        return pd.DataFrame(rows)


def _validate_event_parameters(
    diagnostic_horizons: list[int],
    event_threshold_z: float,
    reset_threshold_z: float,
) -> list[int]:
    horizons = [int(value) for value in diagnostic_horizons]
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("diagnostic_horizons must contain positive observation counts")
    if len(set(horizons)) != len(horizons):
        raise ValueError("diagnostic_horizons must not contain duplicates")
    if not np.isfinite(event_threshold_z) or event_threshold_z <= 0:
        raise ValueError("event_threshold_z must be finite and positive")
    if (
        not np.isfinite(reset_threshold_z)
        or reset_threshold_z < 0
        or reset_threshold_z >= event_threshold_z
    ):
        raise ValueError(
            "reset_threshold_z must be finite, non-negative and below event_threshold_z"
        )
    return horizons


def build_feature_events(
    signals: pd.DataFrame,
    diagnostic_horizons: list[int],
    event_threshold_z: float,
    reset_threshold_z: float = 0.5,
) -> pd.DataFrame:
    """Select feature events causally, without requiring a future observation.

    De-clustering is a sequential state rule. A feature can emit another event after
    its score has reset or after the longest diagnostic horizon has elapsed. Neither
    future markout availability nor a future response value determines whether the
    event itself is retained.
    """
    horizons = _validate_event_parameters(
        diagnostic_horizons,
        event_threshold_z,
        reset_threshold_z,
    )
    if signals.empty:
        return pd.DataFrame(columns=FEATURE_EVENT_COLUMNS)
    work = signals.sort_values(["feature", "analysis_date"]).copy()
    rows: list[dict[str, Any]] = []
    for feature, group in work.groupby("feature", sort=False):
        group = group.reset_index(drop=True)
        index = 0
        event_number = 0
        maximum_horizon = max(horizons)
        while index < len(group):
            row = group.iloc[index]
            score = float(row["score"])
            if not np.isfinite(score) or abs(score) < event_threshold_z:
                index += 1
                continue
            event_number += 1
            diagnostic_direction = int(-np.sign(score))
            rows.append(
                {
                    "event_id": f"{feature}-{event_number:03d}",
                    "event_date": row["analysis_date"],
                    "feature": feature,
                    "asset": row["asset"],
                    "metric": row["metric"],
                    "tenor_dte": int(row["tenor_dte"]),
                    "event_score": score,
                    "diagnostic_direction": diagnostic_direction,
                    "event_value": float(row["observed"]),
                    "quality_score": row["quality_score"],
                }
            )
            release_index = min(index + maximum_horizon, len(group) - 1)
            for future_index in range(index + 1, release_index + 1):
                if abs(float(group.iloc[future_index]["score"])) <= reset_threshold_z:
                    release_index = future_index
                    break
            index = release_index + 1
    return pd.DataFrame(rows, columns=FEATURE_EVENT_COLUMNS)


def build_markouts(
    signals: pd.DataFrame,
    feature_events: pd.DataFrame,
    diagnostic_horizons: list[int],
) -> pd.DataFrame:
    """Attach subsequent feature observations to already-selected causal events."""
    horizons = [int(value) for value in diagnostic_horizons]
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("diagnostic_horizons must contain positive observation counts")
    if len(set(horizons)) != len(horizons):
        raise ValueError("diagnostic_horizons must not contain duplicates")
    if signals.empty or feature_events.empty:
        return pd.DataFrame(columns=MARKOUT_COLUMNS)

    work = signals.sort_values(["feature", "analysis_date"]).copy()
    work["analysis_date"] = pd.to_datetime(work["analysis_date"])
    events = feature_events.copy()
    events["event_date"] = pd.to_datetime(events["event_date"])
    signal_groups = {
        str(feature): group.reset_index(drop=True)
        for feature, group in work.groupby("feature", sort=False)
    }
    rows: list[dict[str, Any]] = []
    for event in events.itertuples(index=False):
        group = signal_groups.get(str(event.feature))
        if group is None:
            raise ValueError(f"No signal history for feature event {event.event_id}")
        matches = group.index[group["analysis_date"].eq(pd.Timestamp(event.event_date))].tolist()
        if len(matches) != 1:
            raise ValueError(
                f"Expected one signal row for feature event {event.event_id}; found {len(matches)}"
            )
        event_index = matches[0]
        for horizon in horizons:
            future_index = event_index + horizon
            if future_index >= len(group):
                continue
            future = group.iloc[future_index]
            markout = int(event.diagnostic_direction) * (
                float(future["observed"]) - float(event.event_value)
            )
            rows.append(
                {
                    "event_date": event.event_date,
                    "event_id": event.event_id,
                    "feature": event.feature,
                    "asset": event.asset,
                    "metric": event.metric,
                    "tenor_dte": int(event.tenor_dte),
                    "event_score": float(event.event_score),
                    "diagnostic_direction": int(event.diagnostic_direction),
                    "horizon_observations": horizon,
                    "future_observation_date": future["analysis_date"],
                    "event_value": float(event.event_value),
                    "future_observation_value": float(future["observed"]),
                    "markout": markout,
                    "markout_vol_points": markout * 100.0,
                    "future_observation_score": float(future["score"]),
                    "moved_toward_zero": abs(float(future["score"]))
                    < abs(float(event.event_score)),
                    "direction_consistent": markout > 0,
                    "quality_score": event.quality_score,
                }
            )
    return pd.DataFrame(rows, columns=MARKOUT_COLUMNS)


def _moving_block_mean_interval(
    values: np.ndarray, seed: int, samples: int = 2_000
) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return math.nan, math.nan
    generator = np.random.default_rng(seed)
    block_length = min(max(2, int(round(math.sqrt(len(values))))), len(values))
    block_count = math.ceil(len(values) / block_length)
    offsets = np.arange(block_length)
    means = np.empty(samples, dtype=float)
    for sample in range(samples):
        starts = generator.integers(0, len(values), size=block_count)
        indices = ((starts[:, None] + offsets[None, :]) % len(values)).ravel()
        means[sample] = values[indices[: len(values)]].mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_markouts(markouts: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    if markouts.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    group_columns = ["asset", "metric", "tenor_dte", "horizon_observations"]
    for index, (keys, group) in enumerate(markouts.groupby(group_columns, sort=True)):
        values = group["markout_vol_points"].to_numpy(dtype=float)
        lower, upper = _moving_block_mean_interval(values, seed + index)
        rows.append(
            {
                **dict(zip(group_columns, keys, strict=True)),
                "signals": len(group),
                "mean_markout_vol_points": float(np.mean(values)),
                "median_markout_vol_points": float(np.median(values)),
                "direction_response_rate": float(group["direction_consistent"].mean()),
                "moved_toward_zero_rate": float(group["moved_toward_zero"].mean()),
                "mean_ci_2_5": lower,
                "mean_ci_97_5": upper,
            }
        )
    return pd.DataFrame(rows)


class SignalPipeline:
    def __init__(self, config: MonitorConfig) -> None:
        self.config = config

    def run(self) -> dict[str, int]:
        feature_path = self.config.paths.processed / "feature_matrix.parquet"
        if not feature_path.exists():
            raise FileNotFoundError("Run the surface pipeline before the signal pipeline")
        features = pd.read_parquet(feature_path)
        signals = RollingFactorModel(self.config).fit_predict(features)
        diagnostic_horizons = [int(value) for value in self.config.signals["diagnostic_horizons"]]
        feature_events = build_feature_events(
            signals,
            diagnostic_horizons,
            float(self.config.signals["event_threshold_z"]),
            float(self.config.signals["reset_threshold_z"]),
        )
        markouts = build_markouts(
            signals,
            feature_events,
            diagnostic_horizons,
        )
        summary = summarize_markouts(
            markouts, seed=int(self.config.raw["project"].get("random_seed", 42))
        )
        for name, frame in {
            "signals": signals,
            "feature_events": feature_events,
            "markouts": markouts,
            "markout_summary": summary,
        }.items():
            _atomic_parquet(frame, self.config.paths.processed / f"{name}.parquet")
        write_signal_manifest(self.config)
        return {
            "signals": len(signals),
            "feature_events": len(feature_events),
            "markouts": len(markouts),
            "summary_rows": len(summary),
        }
