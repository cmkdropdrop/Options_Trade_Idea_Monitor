from __future__ import annotations

import hashlib
import html
import json
import logging
import math
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import shap
import xgboost as xgb
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import mean_absolute_error

from .config import MonitorConfig

LOGGER = logging.getLogger(__name__)
IDENTIFIERS = ["analysis_date", "asset", "tenor_dte"]


STATE_TARGETS: dict[str, tuple[str, str, str, str]] = {
    "atm_iv_repricing": ("atm_iv", "ATM implied volatility", "surface_shape", "IV"),
    "downside_skew_repricing": (
        "downside_skew",
        "25-delta downside skew",
        "surface_shape",
        "IV",
    ),
    "butterfly_iv_repricing": ("bf25", "25-delta butterfly", "surface_shape", "IV"),
    "put_wing_iv_repricing": ("put_wing", "10D-25D put wing", "surface_shape", "IV"),
    "atm_total_variance_repricing": (
        "atm_total_variance",
        "ATM total variance",
        "surface_shape",
        "total variance",
    ),
    "atm_total_variance_skew_repricing": (
        "atm_total_variance_skew",
        "ATM total-variance skew",
        "surface_shape",
        "total variance per log-moneyness",
    ),
    "atm_iv_skew_repricing": (
        "atm_iv_skew",
        "local ATM IV skew",
        "surface_shape",
        "IV per log-moneyness",
    ),
    "atm_curvature_repricing": (
        "atm_total_variance_curvature",
        "local ATM curvature",
        "surface_shape",
        "total variance per log-moneyness squared",
    ),
    "put_wing_curvature_repricing": (
        "put25_total_variance_curvature",
        "25-delta put-wing curvature",
        "surface_shape",
        "total variance per log-moneyness squared",
    ),
    "left_wing_slope_repricing": (
        "left_wing_steepness",
        "observed left-wing steepness",
        "surface_shape",
        "total variance per log-moneyness",
    ),
    "right_wing_slope_repricing": (
        "right_wing_slope",
        "observed right-wing slope",
        "surface_shape",
        "total variance per log-moneyness",
    ),
    "relative_put_wing_repricing": (
        "relative_put_wing",
        "relative put wing",
        "surface_shape",
        "ratio",
    ),
    "surface_dislocation_repricing": (
        "max_abs_spread_scaled_surface_residual",
        "spread-scaled surface dislocation",
        "surface_shape",
        "spread units",
    ),
    "risk_neutral_skew_repricing": (
        "risk_neutral_skew",
        "risk-neutral skew",
        "implied_distribution",
        "standardized third moment",
    ),
    "risk_neutral_kurtosis_repricing": (
        "risk_neutral_excess_kurtosis",
        "risk-neutral excess kurtosis",
        "implied_distribution",
        "excess fourth moment",
    ),
    "downside_variance_share_repricing": (
        "downside_variance_share",
        "downside variance share",
        "implied_distribution",
        "share",
    ),
    "deep_tail_90_share_repricing": (
        "deep_tail_variance_share_90",
        "sub-90% forward tail-variance share",
        "implied_distribution",
        "share",
    ),
    "deep_tail_80_share_repricing": (
        "deep_tail_variance_share_80",
        "sub-80% forward tail-variance share",
        "implied_distribution",
        "share",
    ),
    "residual_skew_repricing": (
        "residual_skew",
        "regime-residual skew",
        "skew_dynamics",
        "total variance per log-moneyness",
    ),
}

# Older local snapshots also fitted ``rr25_repricing``. In the imported source
# panel, ``rr25`` is exactly the negative of ``downside_skew``; fitting both
# double-counts one economic quantity and lets stochastic learners select two
# different champions for a sign convention. Keep the definition only so old
# audit artifacts can still be read; new target builds use STATE_TARGETS above.
LEGACY_STATE_TARGETS: dict[str, tuple[str, str, str, str]] = {
    "rr25_repricing": ("rr25", "25-delta risk reversal", "surface_shape", "IV")
}

PREMIUM_TARGETS: dict[str, tuple[str, str]] = {
    "total_variance_risk_premium": ("Total variance risk premium", "annualized variance"),
    "downside_variance_risk_premium": (
        "Downside variance risk premium",
        "annualized variance",
    ),
}

SOURCE_FILES = {
    "skew_ml_feature_panel.parquet": "daily_feature_panel.parquet",
    "skew_ml_feature_manifest.parquet": "daily_feature_manifest.parquet",
    "skew_ml_target_registry.parquet": "daily_source_target_registry.parquet",
}


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_seed(base: int, *parts: object) -> int:
    """Derive a process-independent NumPy/XGBoost seed from semantic identifiers."""
    payload = "|".join([str(base), *(str(part) for part in parts)]).encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
    return derived % (2**32 - 1)


class LocalForecastDataBuilder:
    """Copy only existing local artifacts into the RV monitor; no network client exists here."""

    def __init__(self, config: MonitorConfig) -> None:
        self.config = config

    def source_dir(self) -> Path:
        configured = Path(str(self.config.forecast["local_source_dir"]))
        return (
            configured.resolve()
            if configured.is_absolute()
            else (self.config.paths.root / configured).resolve()
        )

    def run(self) -> dict[str, Any]:
        source_dir = self.source_dir()
        rows: list[dict[str, Any]] = []
        for source_name, local_name in SOURCE_FILES.items():
            source = source_dir / source_name
            if not source.exists():
                raise FileNotFoundError(f"Required local forecast source is missing: {source}")
            target = self.config.paths.processed / local_name
            source_hash = _sha256(source)
            if not target.exists() or _sha256(target) != source_hash:
                shutil.copy2(source, target)
            rows.append(
                {
                    "source": str(source),
                    "local_copy": str(target),
                    "bytes": target.stat().st_size,
                    "sha256": source_hash,
                }
            )
        panel = pd.read_parquet(self.config.paths.processed / "daily_feature_panel.parquet")
        payload = {
            "databento_requests": 0,
            "source_kind": "existing_local_artifacts",
            "source_directory": str(source_dir),
            "rows": len(panel),
            "start": str(pd.to_datetime(panel["analysis_date"]).min().date()),
            "end": str(pd.to_datetime(panel["analysis_date"]).max().date()),
            "files": rows,
        }
        _write_json(payload, self.config.paths.outputs / "forecast_source_manifest.json")
        return payload


def build_forecast_targets(
    panel: pd.DataFrame,
    config: MonitorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = panel.sort_values(["asset", "tenor_dte", "analysis_date"]).copy()
    work["analysis_date"] = pd.to_datetime(work["analysis_date"])
    grouped = work.groupby(["asset", "tenor_dte"], sort=False)
    quality_floor = float(config.forecast["min_quality"])
    rows: list[pd.DataFrame] = []
    registry_rows: list[dict[str, Any]] = []
    for target, (metric, display_name, family, unit) in STATE_TARGETS.items():
        registry_rows.append(
            {
                "target": target,
                "target_metric": metric,
                "display_name": display_name,
                "target_family": family,
                "target_unit": unit,
                "target_kind": "constant_maturity_change",
                "definition": "Future fixed-tenor state minus current state.",
            }
        )
    for target, (display_name, unit) in PREMIUM_TARGETS.items():
        registry_rows.append(
            {
                "target": target,
                "target_metric": target,
                "display_name": display_name,
                "target_family": "risk_premium",
                "target_unit": unit,
                "target_kind": "future_realized_minus_current_implied",
                "definition": "Future annualized realized variation minus current observed-strip implied variation.",
            }
        )

    for horizon in [int(value) for value in config.forecast["horizons"]]:
        future_date = grouped["analysis_date"].shift(-horizon)
        future_quality = grouped["quality_score"].shift(-horizon)
        for target, (metric, _display, family, unit) in STATE_TARGETS.items():
            future_value = grouped[metric].shift(-horizon)
            frame = work[IDENTIFIERS + ["quality_score", metric]].copy()
            frame["future_date"] = future_date
            frame["future_quality_score"] = future_quality
            frame["target"] = target
            frame["target_metric"] = metric
            frame["target_family"] = family
            frame["target_unit"] = unit
            frame["target_kind"] = "constant_maturity_change"
            frame["horizon"] = horizon
            frame["current_value"] = frame[metric]
            frame["target_value"] = future_value - frame[metric]
            frame["executable"] = (
                frame["quality_score"].ge(quality_floor)
                & frame["future_quality_score"].ge(quality_floor)
                & frame["target_value"].notna()
            )
            rows.append(frame.drop(columns=[metric]))

        returns = grouped["futures_log_return"]
        forward_returns = pd.concat(
            [returns.shift(-step) for step in range(1, horizon + 1)], axis=1
        )
        realized_total = forward_returns.pow(2).sum(axis=1, min_count=horizon) * 252.0 / horizon
        realized_downside = (
            forward_returns.where(forward_returns.lt(0), 0.0).pow(2).sum(axis=1, min_count=horizon)
            * 252.0
            / horizon
        )
        for target, realized, implied in (
            (
                "total_variance_risk_premium",
                realized_total,
                work["truncated_total_implied_variance"],
            ),
            (
                "downside_variance_risk_premium",
                realized_downside,
                work["truncated_downside_implied_variance"],
            ),
        ):
            frame = work[IDENTIFIERS + ["quality_score"]].copy()
            frame["future_date"] = future_date
            frame["future_quality_score"] = future_quality
            frame["target"] = target
            frame["target_metric"] = target
            frame["target_family"] = "risk_premium"
            frame["target_unit"] = "annualized variance"
            frame["target_kind"] = "future_realized_minus_current_implied"
            frame["horizon"] = horizon
            frame["current_value"] = math.nan
            frame["target_value"] = realized - implied
            frame["executable"] = (
                frame["quality_score"].ge(quality_floor)
                & frame["future_date"].notna()
                & frame["target_value"].notna()
            )
            rows.append(frame)
    targets = pd.concat(rows, ignore_index=True).dropna(subset=["future_date", "target_value"])
    targets = targets.sort_values(
        ["analysis_date", "asset", "tenor_dte", "target", "horizon"]
    ).reset_index(drop=True)
    targets.insert(0, "target_row_id", np.arange(len(targets), dtype=int))
    return targets, pd.DataFrame(registry_rows)


@dataclass(frozen=True)
class NumericPreprocessor:
    features: list[str]
    medians: dict[str, float]
    lower: dict[str, float]
    upper: dict[str, float]

    @classmethod
    def fit(cls, frame: pd.DataFrame, features: list[str]) -> NumericPreprocessor:
        numeric = frame[features].replace([np.inf, -np.inf], np.nan).astype(float)
        medians = numeric.median().fillna(0.0).to_dict()
        lower = numeric.quantile(0.01).fillna(pd.Series(medians)).to_dict()
        upper = numeric.quantile(0.99).fillna(pd.Series(medians)).to_dict()
        return cls(features, medians, lower, upper)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        output = frame[self.features].replace([np.inf, -np.inf], np.nan).astype(float).copy()
        for feature in self.features:
            output[feature] = (
                output[feature]
                .fillna(self.medians[feature])
                .clip(self.lower[feature], self.upper[feature])
            )
        return output


@dataclass(frozen=True)
class TargetScaler:
    center: float
    scale: float

    @classmethod
    def fit(cls, values: pd.Series | np.ndarray) -> TargetScaler:
        array = np.asarray(values, dtype=float)
        center = float(np.median(array))
        mad = float(np.median(np.abs(array - center)))
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale < 1e-10:
            scale = float(np.std(array, ddof=1))
        if not np.isfinite(scale) or scale < 1e-10:
            scale = 1.0
        return cls(center, scale)

    def encode(self, values: pd.Series | np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - self.center) / self.scale

    def decode(self, values: pd.Series | np.ndarray) -> np.ndarray:
        return self.center + self.scale * np.asarray(values, dtype=float)


@dataclass
class FittedFold:
    model: xgb.XGBRegressor
    preprocessor: NumericPreprocessor
    scaler: TargetScaler
    features: list[str]
    estimators: int

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        transformed = self.preprocessor.transform(frame)[self.features]
        return self.scaler.decode(self.model.predict(transformed))


def _make_xgb(
    config: MonitorConfig,
    *,
    estimators: int,
    seed: int,
    early_stopping: bool,
) -> xgb.XGBRegressor:
    settings = config.forecast
    return xgb.XGBRegressor(
        objective="reg:pseudohubererror",
        eval_metric="mae",
        n_estimators=max(int(estimators), 1),
        learning_rate=float(settings["learning_rate"]),
        max_depth=int(settings["max_depth"]),
        min_child_weight=float(settings["min_child_weight"]),
        subsample=float(settings["subsample"]),
        colsample_bytree=float(settings["colsample_bytree"]),
        reg_lambda=float(settings["reg_lambda"]),
        reg_alpha=float(settings["reg_alpha"]),
        tree_method="hist",
        n_jobs=1,
        random_state=int(seed),
        verbosity=0,
        early_stopping_rounds=(int(settings["early_stopping_rounds"]) if early_stopping else None),
    )


def _fit_full_fold(
    train: pd.DataFrame,
    features: list[str],
    config: MonitorConfig,
    seed: int,
) -> FittedFold:
    dates = pd.DatetimeIndex(sorted(train["analysis_date"].unique()))
    validation_dates = max(15, int(round(0.15 * len(dates))))
    validation_start = dates[-validation_dates]
    inner = train[
        train["analysis_date"].lt(validation_start) & train["future_date"].lt(validation_start)
    ]
    validation = train[train["analysis_date"].ge(validation_start)]
    estimators = int(config.forecast["estimators"])
    if len(inner) >= 50 and len(validation) >= 20:
        tuning_preprocessor = NumericPreprocessor.fit(inner, features)
        tuning_scaler = TargetScaler.fit(inner["target_value"])
        tuning = _make_xgb(config, estimators=estimators, seed=seed, early_stopping=True)
        tuning.fit(
            tuning_preprocessor.transform(inner)[features],
            tuning_scaler.encode(inner["target_value"]),
            eval_set=[
                (
                    tuning_preprocessor.transform(validation)[features],
                    tuning_scaler.encode(validation["target_value"]),
                )
            ],
            verbose=False,
        )
        best = getattr(tuning, "best_iteration", None)
        if best is not None:
            estimators = max(int(best) + 1, 20)
    preprocessor = NumericPreprocessor.fit(train, features)
    transformed = preprocessor.transform(train)
    scaler = TargetScaler.fit(train["target_value"])
    model = _make_xgb(config, estimators=estimators, seed=seed, early_stopping=False)
    model.fit(transformed, scaler.encode(train["target_value"]), verbose=False)
    return FittedFold(model, preprocessor, scaler, features, estimators)


def _fit_reduced_fold(
    train: pd.DataFrame,
    keep: list[str],
    preprocessor: NumericPreprocessor,
    scaler: TargetScaler,
    estimators: int,
    config: MonitorConfig,
    seed: int,
) -> xgb.XGBRegressor:
    model = _make_xgb(config, estimators=estimators, seed=seed, early_stopping=False)
    model.fit(
        preprocessor.transform(train)[keep],
        scaler.encode(train["target_value"]),
        verbose=False,
    )
    return model


def expanding_date_folds(
    dates: pd.Series,
    config: MonitorConfig,
    horizon: int,
) -> list[dict[str, Any]]:
    unique_dates = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
    holdout_start = pd.Timestamp(config.forecast["final_holdout_start"])
    development = unique_dates[unique_dates < holdout_start]
    holdout = unique_dates[unique_dates >= holdout_start]
    minimum = int(config.forecast["min_train_dates"])
    test_size = int(config.forecast["test_dates"])
    embargo = int(config.forecast["embargo_days"])
    folds: list[dict[str, Any]] = []
    test_start_index = minimum + embargo + int(horizon)
    fold_number = 1
    while test_start_index < len(development):
        test_dates = development[test_start_index : test_start_index + test_size]
        if not len(test_dates):
            break
        folds.append(
            {
                "fold": f"wf_{fold_number:02d}",
                "train_dates": development[: test_start_index - embargo],
                "test_dates": test_dates,
                "is_final_holdout": False,
            }
        )
        fold_number += 1
        test_start_index += test_size
    if len(holdout) and len(development) >= minimum:
        folds.append(
            {
                "fold": "final_holdout",
                "train_dates": development[: max(len(development) - embargo, 0)],
                "test_dates": holdout,
                "is_final_holdout": True,
            }
        )
    return folds


def _safe_spearman(first: np.ndarray | pd.Series, second: np.ndarray | pd.Series) -> float:
    left = np.asarray(first, dtype=float)
    right = np.asarray(second, dtype=float)
    finite = np.isfinite(left) & np.isfinite(right)
    if finite.sum() < 3 or np.unique(left[finite]).size < 2 or np.unique(right[finite]).size < 2:
        return math.nan
    return float(spearmanr(left[finite], right[finite]).statistic)


def _point_metrics(frame: pd.DataFrame) -> dict[str, float]:
    clean = frame.dropna(subset=["actual", "prediction", "baseline_prediction"])
    if len(clean) < 3:
        return {
            "observations": len(clean),
            "mae": math.nan,
            "baseline_mae": math.nan,
            "oos_r2": math.nan,
            "zero_oos_r2": math.nan,
            "rank_ic": math.nan,
            "directional_accuracy": math.nan,
        }
    actual = clean["actual"].to_numpy(dtype=float)
    prediction = clean["prediction"].to_numpy(dtype=float)
    baseline = clean["baseline_prediction"].to_numpy(dtype=float)
    sse = float(np.sum((actual - prediction) ** 2))
    baseline_sse = float(np.sum((actual - baseline) ** 2))
    zero_sse = float(np.sum(actual**2))
    return {
        "observations": len(clean),
        "mae": float(mean_absolute_error(actual, prediction)),
        "baseline_mae": float(mean_absolute_error(actual, baseline)),
        "oos_r2": 1.0 - sse / baseline_sse if baseline_sse > 0 else math.nan,
        "zero_oos_r2": 1.0 - sse / zero_sse if zero_sse > 0 else math.nan,
        "rank_ic": _safe_spearman(actual, prediction),
        "directional_accuracy": float(np.mean(np.sign(actual) == np.sign(prediction))),
    }


def _expected_calibration_error(probability: np.ndarray, outcome: np.ndarray) -> float:
    errors: list[float] = []
    weights: list[int] = []
    for lower in np.linspace(0.0, 0.8, 5):
        upper = lower + 0.2
        mask = (probability >= lower) & (
            probability <= upper if upper >= 1.0 else probability < upper
        )
        if mask.any():
            errors.append(float(abs(probability[mask].mean() - outcome[mask].mean())))
            weights.append(int(mask.sum()))
    return float(np.average(errors, weights=weights)) if weights else math.nan


def _probability_metrics(frame: pd.DataFrame) -> dict[str, float]:
    clean = frame.dropna(
        subset=[
            "actual",
            "probability_up",
            "baseline_probability_up",
            "interval_low",
            "interval_high",
        ]
    )
    if len(clean) < 20:
        return {
            "probability_observations": len(clean),
            "brier_score": math.nan,
            "baseline_brier_score": math.nan,
            "brier_skill": math.nan,
            "probability_directional_accuracy": math.nan,
            "calibration_error": math.nan,
            "interval_coverage": math.nan,
            "mean_interval_width": math.nan,
        }
    outcome = clean["actual"].gt(0).to_numpy(dtype=float)
    probability = clean["probability_up"].to_numpy(dtype=float)
    baseline = clean["baseline_probability_up"].to_numpy(dtype=float)
    brier = float(np.mean((probability - outcome) ** 2))
    baseline_brier = float(np.mean((baseline - outcome) ** 2))
    return {
        "probability_observations": len(clean),
        "brier_score": brier,
        "baseline_brier_score": baseline_brier,
        "brier_skill": 1.0 - brier / baseline_brier if baseline_brier > 0 else math.nan,
        "probability_directional_accuracy": float(
            np.mean((probability >= 0.5) == outcome.astype(bool))
        ),
        "calibration_error": _expected_calibration_error(probability, outcome),
        "interval_coverage": float(
            clean["actual"].between(clean["interval_low"], clean["interval_high"]).mean()
        ),
        "mean_interval_width": float((clean["interval_high"] - clean["interval_low"]).mean()),
    }


@dataclass(frozen=True)
class SynchronizedBlockPermuter:
    row_date_index: np.ndarray
    group_positions: tuple[np.ndarray, ...]
    date_blocks: tuple[np.ndarray, ...]

    @classmethod
    def from_metadata(
        cls,
        metadata: pd.DataFrame,
        block_days: int,
    ) -> SynchronizedBlockPermuter:
        work = metadata.reset_index(drop=True).copy()
        work["analysis_date"] = pd.to_datetime(work["analysis_date"])
        dates = pd.DatetimeIndex(sorted(work["analysis_date"].unique()))
        date_lookup = {date: index for index, date in enumerate(dates)}
        row_date_index = work["analysis_date"].map(date_lookup).to_numpy(dtype=int)
        work["_position"] = np.arange(len(work), dtype=int)
        groups = tuple(
            group.sort_values("analysis_date")["_position"].to_numpy(dtype=int)
            for _, group in work.groupby(["asset", "tenor_dte"], sort=False)
        )
        width = max(1, min(int(block_days), max(len(dates) // 2, 1)))
        blocks = tuple(
            np.arange(start, min(start + width, len(dates)), dtype=int)
            for start in range(0, len(dates), width)
        )
        return cls(row_date_index, groups, blocks)

    def draw_with_diagnostics(self, rng: np.random.Generator) -> tuple[np.ndarray, int]:
        """Draw one date-block permutation and count unavailable exact date mappings.

        Complete contract series receive the identical global target-date to source-date
        mapping. For an incomplete series, exact mappings are retained whenever the global
        source date exists. Remaining target rows are paired bijectively with the remaining
        source rows, and each such assignment is reported as a fallback.
        """
        positions = np.arange(len(self.row_date_index), dtype=int)
        order = rng.permutation(len(self.date_blocks))
        date_order = np.concatenate([self.date_blocks[index] for index in order])
        source_rank = np.empty(len(date_order), dtype=int)
        source_rank[date_order] = np.arange(len(date_order), dtype=int)
        source_fallbacks = 0
        for group in self.group_positions:
            target = group[np.argsort(self.row_date_index[group], kind="stable")]
            sources_by_date: dict[int, list[int]] = {}
            for source_position in group:
                sources_by_date.setdefault(int(self.row_date_index[source_position]), []).append(
                    int(source_position)
                )

            used_sources: set[int] = set()
            fallback_targets: list[int] = []
            for target_position in target:
                target_date = int(self.row_date_index[target_position])
                desired_source_date = int(date_order[target_date])
                candidates = sources_by_date.get(desired_source_date, [])
                source_position = next(
                    (candidate for candidate in candidates if candidate not in used_sources),
                    None,
                )
                if source_position is None:
                    fallback_targets.append(int(target_position))
                    continue
                positions[target_position] = source_position
                used_sources.add(source_position)

            remaining_sources = [
                int(source_position)
                for source_position in group[
                    np.argsort(source_rank[self.row_date_index[group]], kind="stable")
                ]
                if int(source_position) not in used_sources
            ]
            if len(fallback_targets) != len(remaining_sources):
                raise RuntimeError("Incomplete synchronized permutation assignment")
            for target_position, source_position in zip(
                fallback_targets, remaining_sources, strict=True
            ):
                positions[target_position] = source_position
            source_fallbacks += len(fallback_targets)
        return positions, source_fallbacks

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        positions, _source_fallbacks = self.draw_with_diagnostics(rng)
        return positions


def _apply_distribution_pool(
    specification: pd.DataFrame,
    indices: pd.Index,
    residual_pool: list[float],
    outcome_pool: list[float],
    minimum: int,
    lower_quantile: float,
    upper_quantile: float,
) -> None:
    """Apply only the residual history supplied by the caller to a forecast slice."""
    if len(residual_pool) < minimum:
        return
    residuals = np.asarray(residual_pool, dtype=float)
    historical_outcomes = np.asarray(outcome_pool, dtype=float)
    q_low, q_high = np.quantile(residuals, [lower_quantile, upper_quantile])
    material_z = float(np.quantile(np.abs(historical_outcomes), 0.60))
    for index in indices:
        row = specification.loc[index]
        scale = float(row["target_scale"])
        predicted_z = float(row["prediction"]) / scale
        simulated_z = predicted_z + residuals
        specification.at[index, "probability_up"] = (0.5 + float((simulated_z > 0).sum())) / (
            len(simulated_z) + 1.0
        )
        specification.at[index, "baseline_probability_up"] = (
            1.0 + float((historical_outcomes > 0).sum())
        ) / (len(historical_outcomes) + 2.0)
        specification.at[index, "interval_low"] = float(row["prediction"]) + scale * q_low
        specification.at[index, "interval_high"] = float(row["prediction"]) + scale * q_high
        specification.at[index, "material_move_probability"] = (
            0.5 + float((np.abs(simulated_z) > material_z).sum())
        ) / (len(simulated_z) + 1.0)
        specification.at[index, "material_threshold"] = scale * material_z
        specification.at[index, "calibration_observations"] = len(residuals)


def add_sequential_distribution_forecasts(
    predictions: pd.DataFrame,
    config: MonitorConfig,
) -> pd.DataFrame:
    output = predictions.copy()
    for column in (
        "probability_up",
        "baseline_probability_up",
        "interval_low",
        "interval_high",
        "material_move_probability",
        "material_threshold",
        "calibration_observations",
    ):
        output[column] = math.nan
    minimum = int(config.forecast["calibration_min_observations"])
    lower_quantile = float(config.forecast["interval_lower"])
    upper_quantile = float(config.forecast["interval_upper"])
    pieces: list[pd.DataFrame] = []
    for _, specification in output.groupby(["target", "horizon"], sort=False):
        specification = specification.copy()
        residual_pool: list[float] = []
        outcome_pool: list[float] = []
        development = specification[~specification["is_final_holdout"]]
        fold_order = development.groupby("fold")["analysis_date"].min().sort_values().index.tolist()

        for fold in fold_order:
            indices = specification.index[specification["fold"].eq(fold)]
            _apply_distribution_pool(
                specification,
                indices,
                residual_pool,
                outcome_pool,
                minimum,
                lower_quantile,
                upper_quantile,
            )
            sample = specification.loc[indices]
            residual_pool.extend(
                ((sample["actual"] - sample["prediction"]) / sample["target_scale"]).tolist()
            )
            outcome_pool.extend((sample["actual"] / sample["target_scale"]).tolist())
        holdout_indices = specification.index[specification["is_final_holdout"]]
        _apply_distribution_pool(
            specification,
            holdout_indices,
            residual_pool,
            outcome_pool,
            minimum,
            lower_quantile,
            upper_quantile,
        )
        pieces.append(specification)
    return pd.concat(pieces).sort_index()


def _prepare_forecast_data(
    config: MonitorConfig,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[str],
    dict[str, str],
    pd.DataFrame,
]:
    panel = pd.read_parquet(config.paths.processed / "daily_feature_panel.parquet")
    manifest = pd.read_parquet(config.paths.processed / "daily_feature_manifest.parquet")
    panel["analysis_date"] = pd.to_datetime(panel["analysis_date"])
    targets, registry = build_forecast_targets(panel, config)
    selected = manifest[manifest["selected"]].copy()
    selected = selected[selected["feature"].isin(panel.columns)].head(
        int(config.forecast["max_features"])
    )
    features = selected["feature"].tolist()
    feature_groups = selected.set_index("feature")["loco_group"].to_dict()
    data = targets.merge(panel[[*IDENTIFIERS, *features]], on=IDENTIFIERS, how="left")
    data = data[data["executable"] & data["target_value"].notna()].copy()
    return data, panel, targets, features, feature_groups, registry


def _run_group_pfi(
    fitted: FittedFold,
    test: pd.DataFrame,
    transformed_test: pd.DataFrame,
    prediction: np.ndarray,
    feature_groups: dict[str, str],
    config: MonitorConfig,
    *,
    target: str,
    horizon: int,
    fold: str,
    is_final_holdout: bool,
    seed: int,
) -> pd.DataFrame:
    groups = {
        group: [feature for feature in fitted.features if feature_groups[feature] == group]
        for group in sorted({feature_groups[feature] for feature in fitted.features})
    }
    actual = test["target_value"].to_numpy(dtype=float)
    baseline_mae = float(mean_absolute_error(actual, prediction))
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    metadata = test[IDENTIFIERS].reset_index(drop=True)
    clean = transformed_test.reset_index(drop=True)
    permuter = SynchronizedBlockPermuter.from_metadata(
        metadata, int(config.forecast["pfi_block_days"])
    )
    for repeat in range(int(config.forecast["pfi_repeats"])):
        source_positions, source_fallbacks = permuter.draw_with_diagnostics(rng)
        for group, columns in groups.items():
            permuted = clean.copy()
            permuted.loc[:, columns] = clean.iloc[source_positions][columns].to_numpy()
            permuted_prediction = fitted.scaler.decode(fitted.model.predict(permuted))
            permuted_mae = float(mean_absolute_error(actual, permuted_prediction))
            rows.append(
                {
                    "target": target,
                    "horizon": int(horizon),
                    "fold": fold,
                    "is_final_holdout": bool(is_final_holdout),
                    "period": "final_holdout" if is_final_holdout else "development",
                    "repeat": repeat,
                    "feature_group": group,
                    "group_features": len(columns),
                    "observations": len(test),
                    "source_fallbacks": source_fallbacks,
                    "baseline_mae": baseline_mae,
                    "permuted_mae": permuted_mae,
                    "delta_mae": permuted_mae - baseline_mae,
                }
            )
    return pd.DataFrame(rows)


def _run_specification(
    sample: pd.DataFrame,
    target: str,
    horizon: int,
    features: list[str],
    feature_groups: dict[str, str],
    config: MonitorConfig,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    pfi_rows: list[pd.DataFrame] = []
    for fold_index, fold in enumerate(
        expanding_date_folds(sample["analysis_date"], config, horizon)
    ):
        test_start = pd.Timestamp(fold["test_dates"].min())
        train = sample[
            sample["analysis_date"].isin(fold["train_dates"]) & sample["future_date"].lt(test_start)
        ].copy()
        test = sample[sample["analysis_date"].isin(fold["test_dates"])].copy()
        if len(train) < 60 or len(test) < 10:
            continue
        fold_seed = seed + fold_index * 100
        fitted = _fit_full_fold(train, features, config, fold_seed)
        transformed_test = fitted.preprocessor.transform(test)[features]
        prediction = fitted.scaler.decode(fitted.model.predict(transformed_test))
        baseline = np.full(len(test), float(train["target_value"].mean()))
        frame = test[
            [
                "target_row_id",
                "analysis_date",
                "future_date",
                "asset",
                "tenor_dte",
                "target_family",
                "target_unit",
                "target_kind",
                "current_value",
                "quality_score",
            ]
        ].copy()
        frame["target"] = target
        frame["horizon"] = int(horizon)
        frame["fold"] = str(fold["fold"])
        frame["is_final_holdout"] = bool(fold["is_final_holdout"])
        frame["actual"] = test["target_value"].to_numpy(dtype=float)
        frame["prediction"] = prediction
        frame["baseline_prediction"] = baseline
        frame["target_scale"] = fitted.scaler.scale
        frame["estimators"] = fitted.estimators
        frame["model_seed_base"] = seed
        predictions.append(frame)
        fold_rows.append(
            {
                "target": target,
                "horizon": int(horizon),
                "fold": str(fold["fold"]),
                "is_final_holdout": bool(fold["is_final_holdout"]),
                "train_start": train["analysis_date"].min(),
                "train_end": train["analysis_date"].max(),
                "max_train_future_date": train["future_date"].max(),
                "test_start": test["analysis_date"].min(),
                "test_end": test["analysis_date"].max(),
                "train_observations": len(train),
                "test_observations": len(test),
                "estimators": fitted.estimators,
                "model_seed_base": seed,
                **_point_metrics(frame),
            }
        )
        pfi_rows.append(
            _run_group_pfi(
                fitted,
                test,
                transformed_test,
                prediction,
                feature_groups,
                config,
                target=target,
                horizon=horizon,
                fold=str(fold["fold"]),
                is_final_holdout=bool(fold["is_final_holdout"]),
                seed=fold_seed + 50,
            )
        )
    return (
        pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(),
        pd.DataFrame(fold_rows),
        pd.concat(pfi_rows, ignore_index=True) if pfi_rows else pd.DataFrame(),
    )


def _benjamini_hochberg(values: pd.Series) -> pd.Series:
    valid = values.dropna().sort_values()
    if valid.empty:
        return pd.Series(math.nan, index=values.index, dtype=float)
    count = len(valid)
    raw = valid.to_numpy(dtype=float) * count / np.arange(1, count + 1)
    adjusted = np.minimum.accumulate(raw[::-1])[::-1].clip(max=1.0)
    result = pd.Series(math.nan, index=values.index, dtype=float)
    result.loc[valid.index] = adjusted
    return result


def _block_rank_null(
    sample: pd.DataFrame,
    config: MonitorConfig,
    seed: int,
    block_days: int,
) -> tuple[pd.DataFrame, float]:
    development = sample[~sample["is_final_holdout"]].copy()
    development = development.sort_values(IDENTIFIERS).reset_index(drop=True)
    actual = development["actual"].to_numpy(dtype=float)
    prediction = development["prediction"].to_numpy(dtype=float)
    actual_rank = rankdata(actual, method="average")
    prediction_rank = rankdata(prediction, method="average")
    actual_rank = (actual_rank - actual_rank.mean()) / max(actual_rank.std(ddof=0), 1e-12)
    prediction_rank = (prediction_rank - prediction_rank.mean()) / max(
        prediction_rank.std(ddof=0), 1e-12
    )
    observed = float(np.mean(actual_rank * prediction_rank))
    permuter = SynchronizedBlockPermuter.from_metadata(development[IDENTIFIERS], int(block_days))
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for iteration in range(int(config.forecast["null_permutations"])):
        positions, source_fallbacks = permuter.draw_with_diagnostics(rng)
        null_rank_ic = float(np.mean(actual_rank[positions] * prediction_rank))
        rows.append(
            {
                "iteration": iteration,
                "rank_ic": null_rank_ic,
                "block_days": int(block_days),
                "effective_date_blocks": len(permuter.date_blocks),
                "source_fallbacks": source_fallbacks,
            }
        )
    null = pd.DataFrame(rows)
    p_value = (1.0 + float(null["rank_ic"].abs().ge(abs(observed)).sum())) / (len(null) + 1.0)
    return null, p_value


def _build_model_metrics(
    predictions: pd.DataFrame,
    config: MonitorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    null_frames: list[pd.DataFrame] = []
    for index, ((target, horizon), sample) in enumerate(
        predictions.groupby(["target", "horizon"], sort=True)
    ):
        development = sample[~sample["is_final_holdout"]]
        holdout = sample[sample["is_final_holdout"]]
        block_settings = {
            "primary": int(config.forecast["null_block_days"]),
            "confirmation": int(config.forecast["null_confirmation_block_days"]),
            "stress": int(config.forecast["null_stress_block_days"]),
        }
        null_results: dict[str, tuple[float, int]] = {}
        for block_index, (role, block_days) in enumerate(block_settings.items()):
            null, p_value = _block_rank_null(
                sample,
                config,
                int(config.raw["project"]["random_seed"]) + index * 10 + block_index,
                block_days,
            )
            null["target"] = target
            null["horizon"] = int(horizon)
            null["null_role"] = role
            null_frames.append(null)
            null_results[role] = (p_value, int(null["effective_date_blocks"].iloc[0]))
        rows.append(
            {
                "target": target,
                "horizon": int(horizon),
                "model_seed_base": int(sample["model_seed_base"].iloc[0]),
                **{
                    f"development_{key}": value
                    for key, value in {
                        **_point_metrics(development),
                        **_probability_metrics(development),
                    }.items()
                },
                **{
                    f"holdout_{key}": value
                    for key, value in {
                        **_point_metrics(holdout),
                        **_probability_metrics(holdout),
                    }.items()
                },
                "development_null_rank_ic_p_value": null_results["primary"][0],
                "development_null_confirmation_p_value": null_results["confirmation"][0],
                "development_null_stress_p_value": null_results["stress"][0],
                "development_null_primary_blocks": null_results["primary"][1],
                "development_null_confirmation_blocks": null_results["confirmation"][1],
                "development_null_stress_blocks": null_results["stress"][1],
            }
        )
        LOGGER.info("forecast null progress: %s (%s %sD)", index + 1, target, horizon)
    metrics = pd.DataFrame(rows)
    metrics["development_null_fdr_q_value"] = _benjamini_hochberg(
        metrics["development_null_rank_ic_p_value"]
    )
    metrics["development_null_confirmation_fdr_q_value"] = _benjamini_hochberg(
        metrics["development_null_confirmation_p_value"]
    )
    metrics["development_null_stress_fdr_q_value"] = _benjamini_hochberg(
        metrics["development_null_stress_p_value"]
    )
    settings = config.forecast
    metrics["development_gate"] = (
        metrics["development_oos_r2"].gt(float(settings["development_gate_r2"]))
        & metrics["development_rank_ic"].abs().gt(float(settings["development_gate_abs_rank_ic"]))
        & metrics["development_null_fdr_q_value"].le(float(settings["development_gate_fdr_q"]))
        & metrics["development_null_confirmation_fdr_q_value"].le(
            float(settings["development_gate_fdr_q"])
        )
        & metrics["development_brier_skill"].gt(float(settings["development_gate_brier_skill"]))
    )
    metrics["holdout_confirmed"] = (
        metrics["holdout_oos_r2"].gt(float(settings["holdout_gate_r2"]))
        & metrics["holdout_rank_ic"].gt(float(settings["holdout_gate_rank_ic"]))
        & metrics["holdout_brier_skill"].gt(float(settings["holdout_gate_brier_skill"]))
    )
    metrics["live_model_eligible"] = metrics["development_gate"] & metrics["holdout_confirmed"]
    metrics["evidence_status"] = np.select(
        [metrics["live_model_eligible"], metrics["development_gate"]],
        ["development_and_holdout_confirmed", "development_only_not_holdout_confirmed"],
        default="no_development_edge",
    )
    metrics["development_rank"] = metrics["development_oos_r2"].rank(method="min", ascending=False)
    return metrics, pd.concat(null_frames, ignore_index=True)


def _summarize_pfi(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    repeat_rows: list[dict[str, Any]] = []
    keys = ["target", "horizon", "period", "feature_group", "repeat"]
    for key, sample in raw.groupby(keys, sort=False):
        weights = sample["observations"].to_numpy(dtype=float)
        repeat_rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "folds": sample["fold"].nunique(),
                "observations": int(sample["observations"].sum()),
                "delta_mae": float(np.average(sample["delta_mae"], weights=weights)),
            }
        )
    repeats = pd.DataFrame(repeat_rows)
    rows: list[dict[str, Any]] = []
    for key, sample in repeats.groupby(
        ["target", "horizon", "period", "feature_group"], sort=False
    ):
        rows.append(
            {
                **dict(
                    zip(
                        ["target", "horizon", "period", "feature_group"],
                        key,
                        strict=True,
                    )
                ),
                "folds": int(sample["folds"].max()),
                "observations": int(sample["observations"].max()),
                "permutation_repeats": len(sample),
                "mean_delta_mae": float(sample["delta_mae"].mean()),
                "delta_mae_low": float(sample["delta_mae"].quantile(0.025)),
                "delta_mae_high": float(sample["delta_mae"].quantile(0.975)),
                "positive_fraction": float(sample["delta_mae"].gt(0).mean()),
            }
        )
    result = pd.DataFrame(rows)
    result["importance_rank"] = result.groupby(["target", "horizon", "period"])[
        "mean_delta_mae"
    ].rank(method="min", ascending=False)
    return result.sort_values(["target", "horizon", "period", "importance_rank"])


def _run_loco_specification(
    sample: pd.DataFrame,
    target: str,
    horizon: int,
    features: list[str],
    feature_groups: dict[str, str],
    predictions: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    config: MonitorConfig,
) -> pd.DataFrame:
    groups = sorted({feature_groups[feature] for feature in features})
    rows: list[pd.DataFrame] = []
    seed_base = int(
        fold_metrics[fold_metrics["target"].eq(target) & fold_metrics["horizon"].eq(horizon)][
            "model_seed_base"
        ].iloc[0]
    )
    for fold_index, fold in enumerate(
        expanding_date_folds(sample["analysis_date"], config, horizon)
    ):
        test_start = pd.Timestamp(fold["test_dates"].min())
        train = sample[
            sample["analysis_date"].isin(fold["train_dates"]) & sample["future_date"].lt(test_start)
        ].copy()
        test = sample[sample["analysis_date"].isin(fold["test_dates"])].copy()
        if len(train) < 60 or len(test) < 10:
            continue
        fold_name = str(fold["fold"])
        stored = predictions[
            predictions["target"].eq(target)
            & predictions["horizon"].eq(horizon)
            & predictions["fold"].eq(fold_name)
        ].set_index("target_row_id")
        fold_info = fold_metrics[
            fold_metrics["target"].eq(target)
            & fold_metrics["horizon"].eq(horizon)
            & fold_metrics["fold"].eq(fold_name)
        ].iloc[0]
        preprocessor = NumericPreprocessor.fit(train, features)
        scaler = TargetScaler.fit(train["target_value"])
        transformed_test = preprocessor.transform(test)
        actual = test["target_value"].to_numpy(dtype=float)
        full_prediction = stored.loc[test["target_row_id"], "prediction"].to_numpy(dtype=float)
        fold_seed = seed_base + fold_index * 100
        for group in groups:
            keep = [feature for feature in features if feature_groups[feature] != group]
            reduced = _fit_reduced_fold(
                train,
                keep,
                preprocessor,
                scaler,
                int(fold_info["estimators"]),
                config,
                fold_seed,
            )
            reduced_prediction = scaler.decode(reduced.predict(transformed_test[keep]))
            frame = test[["target_row_id", "analysis_date", "asset", "tenor_dte"]].copy()
            frame["target"] = target
            frame["horizon"] = int(horizon)
            frame["fold"] = fold_name
            frame["period"] = "final_holdout" if fold["is_final_holdout"] else "development"
            frame["feature_group"] = group
            frame["actual"] = actual
            frame["full_prediction"] = full_prediction
            frame["reduced_prediction"] = reduced_prediction
            frame["loss_difference"] = np.abs(actual - reduced_prediction) - np.abs(
                actual - full_prediction
            )
            rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _moving_block_statistics(
    frame: pd.DataFrame,
    config: MonitorConfig,
    seed: int,
) -> tuple[float, float, float]:
    daily = (
        frame.groupby("analysis_date")["loss_difference"].mean().sort_index().to_numpy(dtype=float)
    )
    if len(daily) < 3:
        return math.nan, math.nan, math.nan
    width = max(1, min(int(config.forecast["loco_bootstrap_block_days"]), len(daily)))
    rng = np.random.default_rng(seed)
    statistics: list[float] = []
    for _ in range(int(config.forecast["loco_bootstrap_replicates"])):
        draw: list[float] = []
        while len(draw) < len(daily):
            start = int(rng.integers(0, len(daily)))
            draw.extend(daily[(start + np.arange(width)) % len(daily)].tolist())
        statistics.append(float(np.mean(draw[: len(daily)])))
    distribution = np.asarray(statistics)
    p_value = (1.0 + float((distribution <= 0).sum())) / (len(distribution) + 1.0)
    return (
        float(np.quantile(distribution, 0.025)),
        float(np.quantile(distribution, 0.975)),
        p_value,
    )


def _summarize_loco(
    raw: pd.DataFrame,
    metrics: pd.DataFrame,
    pfi: pd.DataFrame,
    config: MonitorConfig,
) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for key, sample in raw.groupby(["target", "horizon", "period", "feature_group"], sort=True):
        sample = sample.sort_values(
            ["analysis_date", "asset", "tenor_dte", "fold", "target_row_id"]
        ).reset_index(drop=True)
        fold_effect = sample.groupby("fold")["loss_difference"].mean()
        bootstrap_seed = _stable_seed(int(config.raw["project"]["random_seed"]), "loco", *key)
        low, high, p_value = _moving_block_statistics(sample, config, bootstrap_seed)
        rows.append(
            {
                **dict(
                    zip(
                        ["target", "horizon", "period", "feature_group"],
                        key,
                        strict=True,
                    )
                ),
                "observations": sample["target_row_id"].nunique(),
                "folds": sample["fold"].nunique(),
                "mean_delta_mae": float(sample["loss_difference"].mean()),
                "delta_mae_ci_low": low,
                "delta_mae_ci_high": high,
                "positive_fold_fraction": float(fold_effect.gt(0).mean()),
                "positive_bootstrap_p_value": p_value,
                "bootstrap_seed": bootstrap_seed,
            }
        )
    result = pd.DataFrame(rows)
    result["loco_fdr_q_value"] = math.nan
    development = result["period"].eq("development")
    for _, indices in result[development].groupby(["target", "horizon"]).groups.items():
        result.loc[indices, "loco_fdr_q_value"] = _benjamini_hochberg(
            result.loc[indices, "positive_bootstrap_p_value"]
        )
    result["development_loco_promoted"] = (
        development
        & result["delta_mae_ci_low"].gt(0)
        & result["positive_fold_fraction"].ge(0.60)
        & result["loco_fdr_q_value"].le(float(config.forecast["loco_fdr_q"]))
    )
    gate = metrics.set_index(["target", "horizon"])["development_gate"]
    result["target_development_gate"] = [
        bool(gate.loc[(target, int(horizon))])
        for target, horizon in zip(result["target"], result["horizon"], strict=True)
    ]
    result["development_loco_promoted"] &= result["target_development_gate"]

    development_pfi = pfi[pfi["period"].eq("development")][
        ["target", "horizon", "feature_group", "delta_mae_low"]
    ].rename(columns={"delta_mae_low": "development_pfi_low"})
    holdout_pfi = pfi[pfi["period"].eq("final_holdout")][
        ["target", "horizon", "feature_group", "delta_mae_low"]
    ].rename(columns={"delta_mae_low": "holdout_pfi_low"})
    holdout_loco = result[result["period"].eq("final_holdout")][
        ["target", "horizon", "feature_group", "delta_mae_ci_low"]
    ].rename(columns={"delta_mae_ci_low": "holdout_loco_ci_low"})
    result = result.merge(development_pfi, on=["target", "horizon", "feature_group"], how="left")
    result = result.merge(holdout_pfi, on=["target", "horizon", "feature_group"], how="left")
    result = result.merge(holdout_loco, on=["target", "horizon", "feature_group"], how="left")
    result["strong_group_confirmation"] = (
        result["development_loco_promoted"]
        & result["development_pfi_low"].gt(0)
        & result["holdout_pfi_low"].gt(0)
        & result["holdout_loco_ci_low"].gt(0)
    )
    result["importance_rank"] = result.groupby(["target", "horizon", "period"])[
        "mean_delta_mae"
    ].rank(method="min", ascending=False)
    return result.sort_values(["target", "horizon", "period", "importance_rank"])


def _temporal_stratified_sample(frame: pd.DataFrame, rows: int) -> pd.DataFrame:
    if len(frame) <= rows:
        return frame.copy()
    ordered = frame.sort_values(IDENTIFIERS)
    strata = list(ordered.groupby(["asset", "tenor_dte"], sort=True))
    allocation = max(rows // max(len(strata), 1), 1)
    pieces: list[pd.DataFrame] = []
    for _, group in strata:
        positions = np.linspace(0, len(group) - 1, min(allocation, len(group))).round().astype(int)
        pieces.append(group.iloc[np.unique(positions)])
    sample = pd.concat(pieces).drop_duplicates("target_row_id")
    if len(sample) < rows:
        remaining = ordered[~ordered["target_row_id"].isin(sample["target_row_id"])]
        positions = np.linspace(0, len(remaining) - 1, min(rows - len(sample), len(remaining)))
        sample = pd.concat([sample, remaining.iloc[np.unique(positions.round().astype(int))]])
    return sample.head(rows).copy()


def _run_shap_explanations(
    data: pd.DataFrame,
    features: list[str],
    feature_groups: dict[str, str],
    explanation_specs: pd.DataFrame,
    predictions: pd.DataFrame,
    config: MonitorConfig,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for spec in explanation_specs.itertuples():
        target = str(spec.target)
        horizon = int(spec.horizon)
        sample = data[data["target"].eq(target) & data["horizon"].eq(horizon)].copy()
        for fold_index, fold in enumerate(
            expanding_date_folds(sample["analysis_date"], config, horizon)
        ):
            test_start = pd.Timestamp(fold["test_dates"].min())
            train = sample[
                sample["analysis_date"].isin(fold["train_dates"])
                & sample["future_date"].lt(test_start)
            ].copy()
            test = sample[sample["analysis_date"].isin(fold["test_dates"])].copy()
            if len(train) < 60 or len(test) < 10:
                continue
            seed = int(spec.model_seed_base) + fold_index * 100
            fitted = _fit_full_fold(train, features, config, seed)
            explain = _temporal_stratified_sample(test, int(config.forecast["shap_rows_per_fold"]))
            transformed = fitted.preprocessor.transform(explain)[features]
            explainer = shap.TreeExplainer(fitted.model, feature_perturbation="tree_path_dependent")
            explanation = explainer(transformed, check_additivity=True)
            values = np.asarray(explanation.values, dtype=float) * fitted.scaler.scale
            base = (
                fitted.scaler.center
                + np.asarray(explanation.base_values, dtype=float) * fitted.scaler.scale
            )
            model_prediction = fitted.predict(explain)
            reconstruction = base + values.sum(axis=1)
            reference = predictions[
                predictions["target"].eq(target)
                & predictions["horizon"].eq(horizon)
                & predictions["fold"].eq(str(fold["fold"]))
            ].set_index("target_row_id")["prediction"]
            for row_position, (index, observation) in enumerate(explain.iterrows()):
                reproduction = abs(
                    model_prediction[row_position]
                    - float(reference.loc[int(observation["target_row_id"])])
                )
                for feature_position, feature in enumerate(features):
                    rows.append(
                        {
                            "target_row_id": int(observation["target_row_id"]),
                            "analysis_date": observation["analysis_date"],
                            "asset": observation["asset"],
                            "tenor_dte": int(observation["tenor_dte"]),
                            "target": target,
                            "horizon": horizon,
                            "fold": str(fold["fold"]),
                            "period": (
                                "final_holdout" if bool(fold["is_final_holdout"]) else "development"
                            ),
                            "feature": feature,
                            "feature_group": feature_groups[feature],
                            "feature_value": float(transformed.loc[index, feature]),
                            "shap_value": float(values[row_position, feature_position]),
                            "abs_shap_value": float(abs(values[row_position, feature_position])),
                            "base_value": float(base[row_position]),
                            "model_prediction": float(model_prediction[row_position]),
                            "additivity_error": float(
                                abs(reconstruction[row_position] - model_prediction[row_position])
                            ),
                            "prediction_reproduction_error": float(reproduction),
                            "evidence_status": str(spec.evidence_status),
                        }
                    )
            LOGGER.info("forecast SHAP: %s %sD %s", target, horizon, fold["fold"])
    return pd.DataFrame(rows)


def _summarize_shap(values: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    if values.empty:
        return pd.DataFrame()
    fold = values.groupby(
        ["target", "horizon", "period", "fold", "feature", "feature_group"],
        as_index=False,
    ).agg(mean_abs_shap=("abs_shap_value", "mean"))
    fold["fold_rank"] = fold.groupby(["target", "horizon", "period", "fold"])["mean_abs_shap"].rank(
        method="min", ascending=False
    )
    fold["fold_top_k"] = fold["fold_rank"].le(top_k)
    rows: list[dict[str, Any]] = []
    for key, sample in values.groupby(
        ["target", "horizon", "period", "feature", "feature_group"], sort=False
    ):
        target, horizon, period, feature, group = key
        fold_sample = fold[
            fold["target"].eq(target)
            & fold["horizon"].eq(horizon)
            & fold["period"].eq(period)
            & fold["feature"].eq(feature)
        ]
        rows.append(
            {
                "target": target,
                "horizon": int(horizon),
                "period": period,
                "feature": feature,
                "feature_group": group,
                "observations": sample["target_row_id"].nunique(),
                "folds": sample["fold"].nunique(),
                "mean_abs_shap": float(sample["abs_shap_value"].mean()),
                "mean_shap": float(sample["shap_value"].mean()),
                "feature_shap_spearman": _safe_spearman(
                    sample["feature_value"], sample["shap_value"]
                ),
                "fold_top_k_frequency": float(fold_sample["fold_top_k"].mean()),
                "evidence_status": str(sample["evidence_status"].iloc[0]),
            }
        )
    result = pd.DataFrame(rows)
    result["importance_share"] = result["mean_abs_shap"] / result.groupby(
        ["target", "horizon", "period"]
    )["mean_abs_shap"].transform("sum")
    result["importance_rank"] = result.groupby(["target", "horizon", "period"])[
        "mean_abs_shap"
    ].rank(method="min", ascending=False)
    return result.sort_values(["target", "horizon", "period", "importance_rank"])


def _build_feature_usability(
    shap_summary: pd.DataFrame,
    loco_summary: pd.DataFrame,
    metrics: pd.DataFrame,
    config: MonitorConfig,
) -> pd.DataFrame:
    if shap_summary.empty:
        return pd.DataFrame()
    development = shap_summary[shap_summary["period"].eq("development")].copy()
    if loco_summary.empty:
        development["strong_group_confirmation"] = False
    else:
        group_evidence = loco_summary[loco_summary["period"].eq("development")][
            ["target", "horizon", "feature_group", "strong_group_confirmation"]
        ].drop_duplicates()
        development = development.merge(
            group_evidence, on=["target", "horizon", "feature_group"], how="left"
        )
        development["strong_group_confirmation"] = development["strong_group_confirmation"].fillna(
            False
        )
    target_evidence = metrics[
        ["target", "horizon", "development_gate", "holdout_confirmed", "live_model_eligible"]
    ]
    development = development.merge(target_evidence, on=["target", "horizon"], how="left")
    holdout = shap_summary[shap_summary["period"].eq("final_holdout")][
        [
            "target",
            "horizon",
            "feature",
            "importance_share",
            "fold_top_k_frequency",
            "feature_shap_spearman",
        ]
    ].rename(
        columns={
            "importance_share": "holdout_importance_share",
            "fold_top_k_frequency": "holdout_top_k_frequency",
            "feature_shap_spearman": "holdout_feature_shap_spearman",
        }
    )
    development = development.merge(holdout, on=["target", "horizon", "feature"], how="left")
    settings = config.forecast
    development["predictively_usable"] = (
        development["live_model_eligible"]
        & development["strong_group_confirmation"]
        & development["fold_top_k_frequency"].ge(
            float(settings["shap_development_min_top_k_frequency"])
        )
        & development["importance_share"].ge(
            float(settings["shap_development_min_importance_share"])
        )
        & development["holdout_top_k_frequency"].ge(1.0)
        & development["holdout_importance_share"].ge(
            float(settings["shap_holdout_min_importance_share"])
        )
    )
    minimum_direction = float(settings["shap_min_abs_direction_spearman"])
    development["directionally_stable"] = (
        development["feature_shap_spearman"].abs().ge(minimum_direction)
        & development["holdout_feature_shap_spearman"].abs().ge(minimum_direction)
        & development["feature_shap_spearman"]
        .mul(development["holdout_feature_shap_spearman"])
        .gt(0)
    )
    development["usable_for_live"] = (
        development["predictively_usable"] & development["directionally_stable"]
    )
    development["usability_status"] = np.select(
        [
            development["usable_for_live"],
            development["predictively_usable"],
            development["live_model_eligible"],
            development["development_gate"],
        ],
        [
            "live_usable_direction_stable",
            "predictive_but_direction_unstable",
            "model_valid_group_not_confirmed",
            "development_only",
        ],
        default="no_valid_target_model",
    )
    return development.sort_values(
        ["usable_for_live", "target", "horizon", "importance_rank"],
        ascending=[False, True, True, True],
    )


def _expected_latest_session(now: pd.Timestamp) -> pd.Timestamp:
    normalized = now.tz_convert("UTC").tz_localize(None).normalize()
    candidate = normalized if now.hour >= 18 else normalized - pd.offsets.BDay(1)
    while candidate.weekday() >= 5:
        candidate -= pd.offsets.BDay(1)
    return pd.Timestamp(candidate).normalize()


def _business_staleness(latest: pd.Timestamp, expected: pd.Timestamp) -> int:
    if latest >= expected:
        return 0
    return int(
        np.busday_count(
            (latest + pd.Timedelta(days=1)).date(),
            (expected + pd.Timedelta(days=1)).date(),
        )
    )


def _latest_distribution(
    point_prediction: float,
    target_scale: float,
    prediction_history: pd.DataFrame,
    config: MonitorConfig,
) -> dict[str, float]:
    history = prediction_history.dropna(subset=["actual", "prediction", "target_scale"])
    residuals = ((history["actual"] - history["prediction"]) / history["target_scale"]).to_numpy(
        dtype=float
    )
    outcomes = (history["actual"] / history["target_scale"]).to_numpy(dtype=float)
    if len(residuals) < int(config.forecast["calibration_min_observations"]):
        return {
            key: math.nan
            for key in (
                "probability_up",
                "baseline_probability_up",
                "interval_low",
                "interval_high",
                "material_move_probability",
                "material_threshold",
                "calibration_observations",
            )
        }
    predicted_z = point_prediction / target_scale
    simulated = predicted_z + residuals
    material_z = float(np.quantile(np.abs(outcomes), 0.60))
    return {
        "probability_up": (0.5 + float((simulated > 0).sum())) / (len(simulated) + 1.0),
        "baseline_probability_up": (1.0 + float((outcomes > 0).sum())) / (len(outcomes) + 2.0),
        "interval_low": point_prediction
        + target_scale * float(np.quantile(residuals, float(config.forecast["interval_lower"]))),
        "interval_high": point_prediction
        + target_scale * float(np.quantile(residuals, float(config.forecast["interval_upper"]))),
        "material_move_probability": (0.5 + float((np.abs(simulated) > material_z).sum()))
        / (len(simulated) + 1.0),
        "material_threshold": target_scale * material_z,
        "calibration_observations": float(len(residuals)),
    }


def _probability_for_point_direction(
    point_prediction: float, probability_up: float
) -> tuple[float, bool]:
    """Return the probability of the point-forecast direction and agreement flag."""
    if not np.isfinite(point_prediction) or not np.isfinite(probability_up):
        return math.nan, False
    point_is_up = point_prediction >= 0
    probability = probability_up if point_is_up else 1.0 - probability_up
    probability_agrees = (probability_up >= 0.5) == point_is_up
    return float(probability), bool(probability_agrees)


def _run_latest_forecasts(
    data: pd.DataFrame,
    panel: pd.DataFrame,
    features: list[str],
    feature_groups: dict[str, str],
    metrics: pd.DataFrame,
    registry: pd.DataFrame,
    predictions: pd.DataFrame,
    usability: pd.DataFrame,
    loco_summary: pd.DataFrame,
    config: MonitorConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    latest_date = pd.Timestamp(panel["analysis_date"].max())
    now = pd.Timestamp.now(tz="UTC")
    expected_session = _expected_latest_session(now)
    staleness = _business_staleness(latest_date, expected_session)
    candidates = (
        metrics[metrics["development_gate"]]
        .sort_values(["live_model_eligible", "development_oos_r2"], ascending=[False, False])
        .head(int(config.forecast["explain_max_specs"]))
    )
    if candidates.empty:
        candidates = metrics.nlargest(3, "development_oos_r2")
    latest_panel = panel[panel["analysis_date"].eq(latest_date)].copy()
    registry_map = registry.set_index("target").to_dict("index")
    usable_keys = (
        {
            (str(row.target), int(row.horizon), str(row.feature))
            for row in usability[usability["usable_for_live"]].itertuples()
        }
        if not usability.empty
        else set()
    )
    confirmed_group_keys = (
        {
            (str(row.target), int(row.horizon), str(row.feature_group))
            for row in loco_summary[
                loco_summary["period"].eq("development") & loco_summary["strong_group_confirmation"]
            ].itertuples()
        }
        if not loco_summary.empty
        else set()
    )
    driver_eligible_specs = {(target, horizon) for target, horizon, _ in usable_keys}
    forecast_rows: list[dict[str, Any]] = []
    driver_rows: list[dict[str, Any]] = []
    for spec in candidates.itertuples():
        target = str(spec.target)
        horizon = int(spec.horizon)
        sample = data[data["target"].eq(target) & data["horizon"].eq(horizon)].copy()
        train = sample[sample["future_date"].le(latest_date)].copy()
        if len(train) < 60:
            continue
        seed = int(spec.model_seed_base) + 900_000
        fitted = _fit_full_fold(train, features, config, seed)
        current = latest_panel[[*IDENTIFIERS, "quality_score", *features]].copy()
        transformed = fitted.preprocessor.transform(current)[features]
        point_prediction = fitted.scaler.decode(fitted.model.predict(transformed))
        explainer = shap.TreeExplainer(fitted.model, feature_perturbation="tree_path_dependent")
        explanation = explainer(transformed, check_additivity=True)
        shap_values = np.asarray(explanation.values, dtype=float) * fitted.scaler.scale
        target_info = registry_map[target]
        metric_name = str(target_info["target_metric"])
        current_values = (
            latest_panel[metric_name].to_numpy(dtype=float)
            if metric_name in latest_panel
            else np.full(len(latest_panel), np.nan)
        )
        history = predictions[predictions["target"].eq(target) & predictions["horizon"].eq(horizon)]
        for row_position, observation in current.reset_index(drop=True).iterrows():
            distribution = _latest_distribution(
                float(point_prediction[row_position]), fitted.scaler.scale, history, config
            )
            probability_up = float(distribution["probability_up"])
            expected_change = float(point_prediction[row_position])
            probability_direction, probability_direction_agrees = _probability_for_point_direction(
                expected_change, probability_up
            )
            expected_change_scale = expected_change / fitted.scaler.scale
            live_eligible = bool(spec.live_model_eligible)
            live_driver_eligible = (target, horizon) in driver_eligible_specs
            trigger = bool(
                probability_direction_agrees
                and np.isfinite(probability_direction)
                and probability_direction >= float(config.forecast["live_probability_threshold"])
                and abs(expected_change_scale)
                >= float(config.forecast["live_min_expected_move_scale"])
            )
            if not live_eligible:
                status = "RESEARCH_ONLY"
            elif not live_driver_eligible:
                status = "RESEARCH_ONLY_UNCONFIRMED_DRIVERS"
            elif staleness > int(config.forecast["max_live_staleness_business_days"]):
                status = "STALE_VALIDATED_SIGNAL" if trigger else "STALE_VALID_MODEL"
            elif trigger:
                status = "LIVE_WATCH"
            else:
                status = "VALID_MODEL_NO_CURRENT_TRIGGER"
            current_value = (
                float(current_values[row_position])
                if np.isfinite(current_values[row_position])
                else math.nan
            )
            quality = float(observation["quality_score"])
            confidence = (
                max(2.0 * (probability_direction - 0.5), 0.0)
                * min(abs(expected_change_scale), 2.0)
                / 2.0
                * max(min(quality, 1.0), 0.0)
                if np.isfinite(probability_direction)
                else 0.0
            )
            forecast_id = (
                f"{target}_{horizon}D_{observation['asset']}_{int(observation['tenor_dte'])}D"
            )
            forecast_rows.append(
                {
                    "forecast_id": forecast_id,
                    "analysis_date": latest_date,
                    "expected_latest_session": expected_session,
                    "staleness_business_days": staleness,
                    "asset": observation["asset"],
                    "tenor_dte": int(observation["tenor_dte"]),
                    "target": target,
                    "display_name": target_info["display_name"],
                    "target_family": target_info["target_family"],
                    "target_unit": target_info["target_unit"],
                    "horizon": horizon,
                    "current_value": current_value,
                    "expected_change": expected_change,
                    "expected_change_scale": expected_change_scale,
                    "expected_future_value": (
                        current_value + expected_change if np.isfinite(current_value) else math.nan
                    ),
                    "forecast_direction": "UP" if expected_change >= 0 else "DOWN",
                    "probability_up": probability_up,
                    "probability_down": 1.0 - probability_up
                    if np.isfinite(probability_up)
                    else math.nan,
                    "probability_direction": probability_direction,
                    "probability_direction_agrees_with_point": probability_direction_agrees,
                    **distribution,
                    "quality_score": quality,
                    "development_oos_r2": float(spec.development_oos_r2),
                    "development_rank_ic": float(spec.development_rank_ic),
                    "development_brier_skill": float(spec.development_brier_skill),
                    "holdout_oos_r2": float(spec.holdout_oos_r2),
                    "holdout_rank_ic": float(spec.holdout_rank_ic),
                    "holdout_brier_skill": float(spec.holdout_brier_skill),
                    "development_gate": bool(spec.development_gate),
                    "holdout_confirmed": bool(spec.holdout_confirmed),
                    "live_model_eligible": live_eligible,
                    "live_driver_eligible": live_driver_eligible,
                    "current_trigger": trigger,
                    "forecast_status": status,
                    "confidence_score": confidence,
                    "model_estimators": fitted.estimators,
                    "databento_requests": 0,
                }
            )
            history_rows = panel[
                panel["asset"].eq(observation["asset"])
                & panel["tenor_dte"].eq(int(observation["tenor_dte"]))
                & panel["analysis_date"].lt(latest_date)
            ].tail(60)
            order = np.argsort(np.abs(shap_values[row_position]))[::-1][:8]
            for rank, feature_position in enumerate(order, start=1):
                feature = features[int(feature_position)]
                raw_value = float(latest_panel.reset_index(drop=True).loc[row_position, feature])
                history_values = history_rows[feature].replace([np.inf, -np.inf], np.nan).dropna()
                median = float(history_values.median()) if not history_values.empty else math.nan
                mad = (
                    float(np.median(np.abs(history_values - median)))
                    if not history_values.empty
                    else math.nan
                )
                state_z = (
                    (raw_value - median) / (1.4826 * mad)
                    if np.isfinite(mad) and mad > 1e-12
                    else math.nan
                )
                contribution = float(shap_values[row_position, feature_position])
                driver_rows.append(
                    {
                        "forecast_id": forecast_id,
                        "analysis_date": latest_date,
                        "asset": observation["asset"],
                        "tenor_dte": int(observation["tenor_dte"]),
                        "target": target,
                        "horizon": horizon,
                        "driver_rank": rank,
                        "feature": feature,
                        "feature_group": feature_groups[feature],
                        "strong_group_confirmation": (
                            target,
                            horizon,
                            feature_groups[feature],
                        )
                        in confirmed_group_keys,
                        "feature_usable_for_live": (target, horizon, feature) in usable_keys,
                        "feature_value": raw_value,
                        "feature_state_robust_z": state_z,
                        "shap_contribution": contribution,
                        "contribution_direction": "UP" if contribution >= 0 else "DOWN",
                    }
                )
    forecasts = pd.DataFrame(forecast_rows)
    if not forecasts.empty:
        forecasts = forecasts.sort_values(
            ["forecast_status", "confidence_score"], ascending=[True, False]
        ).reset_index(drop=True)
    return forecasts, pd.DataFrame(driver_rows)


def _render_forecast_report(
    metrics: pd.DataFrame,
    latest: pd.DataFrame,
    drivers: pd.DataFrame,
    usability: pd.DataFrame,
    loco: pd.DataFrame,
    summary: dict[str, Any],
) -> str:
    lines = [
        "# 1–5 Day Energy Options ML Feature-Discovery Monitor",
        "",
        "> Discovery layer only: these XGBoost gates do not include the Trader-Ridge/"
        "Elastic-Net benchmark, parsimony, cluster or feature-LOFO gates. The primary "
        "decision result is summarized in the repository README. No Databento "
        "request and no synthetic observation.",
        "",
        "## Broad-model discovery result",
        "",
        f"The screen evaluates `{summary['target_specifications']}` target/horizon specifications. "
        f"`{summary['development_gate_passes']}` pass the purged development gate and "
        f"`{summary['live_model_eligible']}` also pass the fixed research-confirmation gate.",
        "",
        f"`{summary['live_driver_eligible_specifications']}` specifications additionally have at "
        f"least one direction-stable discovery attribution supported by development/holdout "
        f"SHAP recurrence and group ablation evidence.",
        "",
        f"There are `{summary['live_watch_rows']}` current LIVE_WATCH rows, "
        f"`{summary['stale_signal_rows']}` stale discovery signals and "
        f"`{summary['usable_features']}` feature/target pairs that satisfy the discovery-layer "
        f"usability rule.",
        "",
        "The stored row tokens `STALE_VALIDATED_SIGNAL` and `STALE_VALID_MODEL` are legacy "
        "discovery-layer shorthand: they mean that an XGBoost discovery gate (and, for the "
        "signal token, trigger) passed before freshness was applied. They do not mean "
        "decision-layer, natural-benchmark, capital or trade validation.",
        "",
        "A forecast is not an order. A separate downstream listed-structure, quote, cost and "
        "scenario-risk assessment is required before candidate review. The weekly RV monitor "
        "is independent diagnostic context, not a gate on or confirmation of these daily "
        "forecasts.",
        "",
        "## Model evidence",
        "",
    ]
    top_metrics = metrics.sort_values(
        ["live_model_eligible", "development_oos_r2"], ascending=[False, False]
    ).head(25)
    lines.extend(
        [
            f"*Showing the top `{len(top_metrics)}` of `{len(metrics)}` specifications, sorted "
            "first by discovery-gate status and then by Development OOS R-squared. The complete "
            "table remains a local Parquet artifact.*",
            "",
            "*The `*_fdr_q_value` headings are legacy schema names. The stored values are used "
            "as BH-adjusted exploratory multiplicity screens; they are not presented as proof "
            "that a formal false-discovery rate is controlled.*",
            "",
            top_metrics[
                [
                    "target",
                    "horizon",
                    "development_oos_r2",
                    "development_rank_ic",
                    "development_brier_skill",
                    "development_null_fdr_q_value",
                    "development_null_confirmation_fdr_q_value",
                    "development_null_stress_fdr_q_value",
                    "holdout_oos_r2",
                    "holdout_rank_ic",
                    "holdout_brier_skill",
                    "live_model_eligible",
                ]
            ].to_markdown(index=False, floatfmt=".4f"),
            "",
            "## Latest probability-ranked forecasts",
            "",
        ]
    )
    if latest.empty:
        lines.extend(["No latest forecasts were generated.", ""])
    else:
        display = latest.sort_values("confidence_score", ascending=False).head(30)
        lines.extend(
            [
                f"*Showing the top `{len(display)}` of `{len(latest)}` current rows by the "
                "discovery-layer confidence score.*",
                "",
                display[
                    [
                        "analysis_date",
                        "asset",
                        "tenor_dte",
                        "display_name",
                        "horizon",
                        "forecast_direction",
                        "expected_change",
                        "expected_change_scale",
                        "probability_direction",
                        "interval_low",
                        "interval_high",
                        "forecast_status",
                    ]
                ].to_markdown(index=False, floatfmt=".4f"),
                "",
            ]
        )
        for forecast in display.head(10).itertuples():
            forecast_drivers = drivers[drivers["forecast_id"].eq(forecast.forecast_id)]
            selected = forecast_drivers[forecast_drivers["feature_usable_for_live"]].head(4)
            driver_evidence = "discovery-supported attributions"
            if selected.empty:
                selected = forecast_drivers.head(4)
                driver_evidence = "model-only, unconfirmed attributions"
            driver_text = "; ".join(
                f"{row.feature} (state z={row.feature_state_robust_z:.2f}, "
                f"SHAP {row.shap_contribution:+.4g})"
                for row in selected.itertuples()
            )
            lines.extend(
                [
                    f"- **{forecast.asset} {forecast.tenor_dte}D · {forecast.display_name} · "
                    f"{forecast.horizon}D:** {forecast.forecast_direction}, "
                    f"p={forecast.probability_direction:.1%}, expected move "
                    f"{forecast.expected_change:+.4g}. {driver_evidence}: {driver_text}",
                ]
            )
        lines.append("")
    lines.extend(["## Discovery-screened feature attributions", ""])
    usable = usability[usability["usable_for_live"]].head(50) if not usability.empty else usability
    if usable.empty:
        lines.extend(
            [
                "No individual feature clears the discovery layer's target, group-ablation and "
                "cross-fold SHAP recurrence rules simultaneously. The monitor still reports "
                "model diagnostics but promotes no decision-layer or live feature claim.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                usable[
                    [
                        "target",
                        "horizon",
                        "feature",
                        "feature_group",
                        "importance_share",
                        "fold_top_k_frequency",
                        "holdout_importance_share",
                        "feature_shap_spearman",
                        "holdout_feature_shap_spearman",
                    ]
                ].to_markdown(index=False, floatfmt=".4f"),
                "",
            ]
        )
    strong_groups = (
        loco[loco["strong_group_confirmation"] & loco["period"].eq("development")]
        if not loco.empty
        else loco
    )
    lines.extend(["## Discovery group-ablation evidence", ""])
    lines.extend(
        [
            (
                strong_groups[
                    [
                        "target",
                        "horizon",
                        "feature_group",
                        "mean_delta_mae",
                        "delta_mae_ci_low",
                        "development_pfi_low",
                        "holdout_loco_ci_low",
                        "holdout_pfi_low",
                    ]
                ].to_markdown(index=False, floatfmt=".5f")
                if not strong_groups.empty
                else "No information group passed all development/holdout LOCO and PFI checks."
            ),
            "",
            "## Integrity and limitations",
            "",
            f"- Forecast source: `{summary['source_start']}` to `{summary['source_end']}`.",
            f"- OOS predictions: `{summary['oos_predictions']}`.",
            f"- Null permutations per specification: `{summary['null_permutations']}`.",
            f"- Required null blocks: `{summary['null_primary_block_days']}` and "
            f"`{summary['null_confirmation_block_days']}` trading days; the "
            f"`{summary['null_stress_block_days']}`-day result is a low-power stress diagnostic.",
            f"- PFI source fallbacks: `{summary['pfi_source_fallbacks']}`.",
            f"- Maximum SHAP additivity error: `{summary['max_shap_additivity_error']:.3e}`.",
            f"- Maximum stored-prediction reproduction error: "
            f"`{summary['max_prediction_reproduction_error']:.3e}`.",
            "- Probabilities and intervals are empirical OOS-residual calibrations; one year is "
            "too short for a regime-invariant coverage guarantee.",
            "- Deep-tail and moment targets are observed-strike, truncated-strip quantities—not "
            "full-support tail probabilities.",
            "- Databento requests: `0`.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_forecast_html(
    latest: pd.DataFrame,
    metrics: pd.DataFrame,
    summary: dict[str, Any],
    path: Path,
) -> None:
    """Write a self-contained discovery report with an explicit claim boundary."""

    def latest_date(column: str, fallback: Any = None) -> str:
        if not latest.empty and column in latest:
            values = pd.to_datetime(latest[column], errors="coerce", utc=True).dropna()
            if not values.empty:
                return values.max().date().isoformat()
        return str(fallback if fallback is not None else "n/a")

    as_of = latest_date("analysis_date", summary.get("source_end"))
    expected_session = latest_date("expected_latest_session", "n/a")
    staleness_business_days = 0
    if not latest.empty and "staleness_business_days" in latest:
        staleness = pd.to_numeric(latest["staleness_business_days"], errors="coerce").dropna()
        if not staleness.empty:
            staleness_business_days = int(staleness.max())

    live_watches = int(summary.get("live_watch_rows", 0))
    stale_rows = int(summary.get("stale_rows", 0))
    if not latest.empty and "forecast_status" in latest:
        live_watches = int(latest["forecast_status"].eq("LIVE_WATCH").sum())
        stale_rows = int(latest["forecast_status"].str.startswith("STALE").sum())

    stale_snapshot = staleness_business_days > 0 or stale_rows > 0
    freshness_label = "STALE SNAPSHOT" if stale_snapshot else "NOT TRADE-QUALIFIED"
    expected_detail = (
        f" versus expected session {html.escape(expected_session)}"
        if expected_session != "n/a"
        else ""
    )
    staleness_detail = (
        f" ({staleness_business_days} business days stale)" if staleness_business_days > 0 else ""
    )

    figures: list[str] = []
    if not latest.empty:
        plot = latest.sort_values("confidence_score", ascending=False).head(24).copy()
        asset_labels = {"LO": "WTI", "ON": "Henry Hub"}
        plot["label"] = (
            plot["asset"].map(asset_labels).fillna(plot["asset"].astype(str))
            + " "
            + plot["tenor_dte"].astype(str)
            + "D · "
            + plot["display_name"]
            + " · "
            + plot["horizon"].astype(str)
            + "D"
        )
        status_labels = {
            "LIVE_WATCH": "CURRENT DISCOVERY WATCH — NOT TRADE-QUALIFIED",
            "VALID_MODEL_NO_CURRENT_TRIGGER": "CURRENT DISCOVERY MODEL — NO TRIGGER",
            "STALE_VALIDATED_SIGNAL": "STALE DISCOVERY TRIGGER — NOT DECISION-ELIGIBLE",
            "STALE_VALID_MODEL": "STALE DISCOVERY MODEL — NO CURRENT TRIGGER",
            "RESEARCH_ONLY_UNCONFIRMED_DRIVERS": "RESEARCH ONLY — DRIVERS UNCONFIRMED",
            "RESEARCH_ONLY": "RESEARCH ONLY — DISCOVERY GATES NOT MET",
        }
        plot["display_status"] = (
            plot["forecast_status"]
            .map(status_labels)
            .fillna("DISCOVERY OUTPUT — NOT TRADE-QUALIFIED")
        )
        plot["probability_label"] = plot["probability_direction"].map(lambda value: f"{value:.0%}")
        figure = px.bar(
            plot,
            x="probability_direction",
            y="label",
            color="display_status",
            orientation="h",
            text="probability_label",
            hover_data={
                "expected_change": ":.4g",
                "interval_low": ":.4g",
                "interval_high": ":.4g",
                "confidence_score": ":.3f",
                "display_status": True,
                "probability_label": False,
            },
            color_discrete_map={
                "CURRENT DISCOVERY WATCH — NOT TRADE-QUALIFIED": "#2563EB",
                "CURRENT DISCOVERY MODEL — NO TRIGGER": "#64748B",
                "STALE DISCOVERY TRIGGER — NOT DECISION-ELIGIBLE": "#6B7280",
                "STALE DISCOVERY MODEL — NO CURRENT TRIGGER": "#9CA3AF",
                "RESEARCH ONLY — DRIVERS UNCONFIRMED": "#D97706",
                "RESEARCH ONLY — DISCOVERY GATES NOT MET": "#B45309",
                "DISCOVERY OUTPUT — NOT TRADE-QUALIFIED": "#64748B",
            },
            labels={
                "probability_direction": "Model directional probability (not probability of profit)",
                "label": "",
                "display_status": "Research status",
            },
            title="Stale discovery probabilities — not trade probabilities",
        )
        figure.add_vline(x=0.5, line_dash="dash")
        figure.update_traces(textposition="outside", cliponaxis=False)
        figure.update_layout(
            height=max(620, 29 * len(plot)),
            margin={"l": 80, "r": 40, "t": 70, "b": 50},
            legend={"orientation": "h", "y": -0.16},
        )
        figure.update_yaxes(
            categoryorder="array",
            categoryarray=plot["label"].tolist()[::-1],
        )
        figures.append(
            "<section class='panel'><h2>Latest stored discovery rows</h2>"
            "<p class='note'>Rows are ranked for research inspection only. The probabilities "
            "refer to target direction, not profit, execution, or trade approval.</p>"
            + pio.to_html(figure, full_html=False, include_plotlyjs=True)
            + "</section>"
        )
    if not metrics.empty:
        metric_plot = (
            metrics.sort_values(
                ["live_model_eligible", "development_oos_r2"],
                ascending=[False, False],
            )
            .head(25)
            .copy()
        )
        metric_plot["label"] = (
            metric_plot["target"] + " · " + metric_plot["horizon"].astype(str) + "D"
        )
        metric_plot["discovery_screen"] = np.where(
            metric_plot["live_model_eligible"],
            "PASSES DISCOVERY SCREEN ONLY",
            "DOES NOT PASS DISCOVERY SCREEN",
        )
        figure = px.bar(
            metric_plot,
            x="development_oos_r2",
            y="label",
            color="discovery_screen",
            orientation="h",
            color_discrete_map={
                "PASSES DISCOVERY SCREEN ONLY": "#7C3AED",
                "DOES NOT PASS DISCOVERY SCREEN": "#CBD5E1",
            },
            labels={
                "development_oos_r2": "Purged Development OOS R²",
                "label": "",
                "discovery_screen": "Discovery-only result",
            },
            title="Purged Development OOS R² — discovery screen only",
        )
        figure.add_vline(x=0, line_dash="dash")
        figure.update_layout(
            height=max(620, 27 * len(metric_plot)),
            margin={"l": 80, "r": 40, "t": 70, "b": 50},
            legend={"orientation": "h", "y": -0.14},
        )
        figure.update_yaxes(
            categoryorder="array",
            categoryarray=metric_plot["label"].tolist()[::-1],
        )
        figures.append(
            "<section class='panel'><h2>Broad-model research evidence</h2>"
            "<p class='note'>This XGBoost screen omits the decision layer's Trader-Ridge/"
            "Elastic-Net comparison, natural benchmark, parsimony, portability, and "
            "feature-LOFO requirements.</p>"
            + pio.to_html(figure, full_html=False, include_plotlyjs=not figures)
            + "</section>"
        )

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Energy Options ML Discovery Report</title>
<style>
body{{font-family:Inter,Segoe UI,Arial,sans-serif;max-width:1320px;margin:0 auto;padding:28px;color:#17202a;background:#f6f7f9}}
h1,h2{{color:#102a43}} .hero,.panel{{background:white;border:1px solid #d9e2ec;border-radius:10px;padding:22px;margin:18px 0;box-shadow:0 2px 8px #102a4312}}
.eyebrow{{font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;color:#7c3aed;font-weight:800}}
.verdict{{background:#fff4e5;border-left:5px solid #d97706;padding:16px 18px;margin:16px 0;border-radius:6px;line-height:1.5}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}}
.kpi{{background:#eef2f6;padding:14px;border-radius:8px}} .kpi b{{font-size:1.25rem;display:block;margin-top:5px}}
.note{{color:#52606d;line-height:1.5}} a{{color:#155a8a}}
</style></head><body>
<section class="hero"><div class="eyebrow">Discovery layer only</div>
<h1>1–5 Day Energy Options ML Discovery Report</h1>
<div class="verdict"><strong>DISCOVERY ONLY · {freshness_label} · NO_TRADE.</strong>
This snapshot is as of {html.escape(as_of)}{expected_detail}{staleness_detail}. It contains
<strong>{live_watches} LIVE_WATCH</strong> rows. No row in this report has passed the complete
decision, natural-benchmark, listed-structure, quote, cost, or risk path.</div>
<div class="kpis">
<div class="kpi"><span>As of</span><b>{html.escape(as_of)}</b></div>
<div class="kpi"><span>Stale discovery rows</span><b>{stale_rows}</b></div>
<div class="kpi"><span>LIVE_WATCH rows</span><b>{live_watches}</b><small>research watch, never trade approval</small></div>
<div class="kpi"><span>Candidate boundary</span><b>NO_TRADE</b></div>
</div>
<p class="note">The source status tokens are legacy discovery-schema fields. Display labels below
deliberately avoid calling them validated trade signals. See
<a href="../README.md">the repository README</a> for the primary model comparison and
post-hoc natural-benchmark downgrade.</p></section>
{"".join(figures)}
<section class="panel"><h2>Claim boundary</h2><ul>
<li>Directional probability is not probability of profit.</li>
<li>Discovery attribution is not an incremental or causal driver claim.</li>
<li>A stale research row is not a live signal.</li>
<li>A forecast is not a listed option package, executable quote, or order.</li>
</ul></section>
</body></html>"""
    path.write_text(document, encoding="utf-8")


def _forecast_summary(
    *,
    source_summary: dict[str, Any],
    features: list[str],
    registry: pd.DataFrame,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    loco_summary: pd.DataFrame,
    usability: pd.DataFrame,
    latest: pd.DataFrame,
    pfi_raw: pd.DataFrame,
    null: pd.DataFrame,
    explanation_specs: pd.DataFrame,
    shap_values: pd.DataFrame,
    config: MonitorConfig,
) -> dict[str, Any]:
    return {
        "databento_requests": 0,
        "source_start": source_summary["start"],
        "source_end": source_summary["end"],
        "source_rows": source_summary["rows"],
        "features": len(features),
        "target_quantities": len(registry),
        "target_specifications": len(metrics),
        "oos_predictions": len(predictions),
        "development_gate_passes": int(metrics["development_gate"].sum()),
        "holdout_confirmations": int(metrics["holdout_confirmed"].sum()),
        "live_model_eligible": int(metrics["live_model_eligible"].sum()),
        "development_loco_promotions": (
            int(loco_summary["development_loco_promoted"].sum()) if not loco_summary.empty else 0
        ),
        "strong_group_confirmations": (
            int(loco_summary["strong_group_confirmation"].sum()) if not loco_summary.empty else 0
        ),
        "usable_features": (int(usability["usable_for_live"].sum()) if not usability.empty else 0),
        "predictively_usable_features": (
            int(usability["predictively_usable"].sum()) if not usability.empty else 0
        ),
        "live_driver_eligible_specifications": (
            int(
                usability[usability["usable_for_live"]][["target", "horizon"]]
                .drop_duplicates()
                .shape[0]
            )
            if not usability.empty
            else 0
        ),
        "latest_forecast_rows": len(latest),
        "live_watch_rows": (
            int(latest["forecast_status"].eq("LIVE_WATCH").sum()) if not latest.empty else 0
        ),
        "stale_rows": (
            int(latest["forecast_status"].str.startswith("STALE").sum()) if not latest.empty else 0
        ),
        "stale_signal_rows": (
            int(latest["forecast_status"].eq("STALE_VALIDATED_SIGNAL").sum())
            if not latest.empty
            else 0
        ),
        "pfi_source_fallbacks": int(pfi_raw["source_fallbacks"].sum()),
        "null_permutations": int(config.forecast["null_permutations"]),
        "null_primary_block_days": int(config.forecast["null_block_days"]),
        "null_confirmation_block_days": int(config.forecast["null_confirmation_block_days"]),
        "null_stress_block_days": int(config.forecast["null_stress_block_days"]),
        "null_distribution_rows": len(null),
        "explained_specifications": len(explanation_specs),
        "shap_attributions": len(shap_values),
        "max_shap_additivity_error": (
            float(shap_values["additivity_error"].max()) if not shap_values.empty else math.nan
        ),
        "max_prediction_reproduction_error": (
            float(shap_values["prediction_reproduction_error"].max())
            if not shap_values.empty
            else math.nan
        ),
    }


def _write_forecast_reports(
    metrics: pd.DataFrame,
    latest: pd.DataFrame,
    latest_drivers: pd.DataFrame,
    usability: pd.DataFrame,
    loco_summary: pd.DataFrame,
    summary: dict[str, Any],
    config: MonitorConfig,
) -> dict[str, Any]:
    html_path = config.paths.outputs / "ml_discovery_report.html"
    _write_forecast_html(latest, metrics, summary, html_path)
    summary["report"] = "README.md"
    summary["interactive_report"] = html_path.relative_to(config.paths.root).as_posix()
    _write_json(summary, config.paths.outputs / "ml_forecast_summary.json")
    return summary


class ForecastPipeline:
    def __init__(self, config: MonitorConfig) -> None:
        self.config = config

    def refresh_evidence(self) -> dict[str, Any]:
        """Rebuild deterministic evidence summaries/latest cards from stored full-run artifacts."""
        source_summary = json.loads(
            (self.config.paths.outputs / "forecast_source_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        data, panel, _targets, features, feature_groups, registry = _prepare_forecast_data(
            self.config
        )
        processed = self.config.paths.processed
        predictions = pd.read_parquet(processed / "forecast_predictions.parquet")
        metrics = pd.read_parquet(processed / "forecast_model_metrics.parquet")
        pfi_raw = pd.read_parquet(processed / "forecast_group_pfi_raw.parquet")
        loco_raw = pd.read_parquet(processed / "forecast_loco_raw.parquet")
        explanation_specs = pd.read_parquet(processed / "forecast_explanation_specs.parquet")
        shap_values = pd.read_parquet(processed / "forecast_shap_values.parquet")
        null = pd.read_parquet(processed / "forecast_null_distribution.parquet")

        pfi_summary = _summarize_pfi(pfi_raw)
        loco_summary = _summarize_loco(loco_raw, metrics, pfi_summary, self.config)
        shap_summary = _summarize_shap(shap_values, top_k=int(self.config.forecast["shap_top_k"]))
        usability = _build_feature_usability(shap_summary, loco_summary, metrics, self.config)
        latest, latest_drivers = _run_latest_forecasts(
            data,
            panel,
            features,
            feature_groups,
            metrics,
            registry,
            predictions,
            usability,
            loco_summary,
            self.config,
        )
        for name, frame in {
            "forecast_group_pfi_summary.parquet": pfi_summary,
            "forecast_loco_summary.parquet": loco_summary,
            "forecast_shap_summary.parquet": shap_summary,
            "forecast_feature_usability.parquet": usability,
            "latest_ml_forecasts.parquet": latest,
            "latest_ml_forecast_drivers.parquet": latest_drivers,
        }.items():
            _atomic_parquet(frame, processed / name)
        summary = _forecast_summary(
            source_summary=source_summary,
            features=features,
            registry=registry,
            metrics=metrics,
            predictions=predictions,
            loco_summary=loco_summary,
            usability=usability,
            latest=latest,
            pfi_raw=pfi_raw,
            null=null,
            explanation_specs=explanation_specs,
            shap_values=shap_values,
            config=self.config,
        )
        return _write_forecast_reports(
            metrics,
            latest,
            latest_drivers,
            usability,
            loco_summary,
            summary,
            self.config,
        )

    def run(self) -> dict[str, Any]:
        source_summary = LocalForecastDataBuilder(self.config).run()
        data, panel, targets, features, feature_groups, registry = _prepare_forecast_data(
            self.config
        )
        _atomic_parquet(targets, self.config.paths.processed / "forecast_targets.parquet")
        _atomic_parquet(registry, self.config.paths.processed / "forecast_target_registry.parquet")
        coverage = targets.groupby(["target", "horizon"], as_index=False).agg(
            observations=("target_value", "size"),
            dates=("analysis_date", "nunique"),
            assets=("asset", "nunique"),
            tenors=("tenor_dte", "nunique"),
            mean=("target_value", "mean"),
            std=("target_value", "std"),
        )
        _atomic_parquet(coverage, self.config.paths.processed / "forecast_target_coverage.parquet")
        specifications = sorted(
            set(zip(data["target"], data["horizon"], strict=False)),
            key=lambda value: (str(value[0]), int(value[1])),
        )
        results: dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
        workers = min(int(self.config.forecast["workers"]), len(specifications))
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            futures = {}
            for index, (target, horizon) in enumerate(specifications):
                sample = data[data["target"].eq(target) & data["horizon"].eq(horizon)].copy()
                future = pool.submit(
                    _run_specification,
                    sample,
                    str(target),
                    int(horizon),
                    features,
                    feature_groups,
                    self.config,
                    int(self.config.raw["project"]["random_seed"]) + index * 10_000,
                )
                futures[future] = (index, target, horizon)
            for completed, future in enumerate(as_completed(futures), start=1):
                index, target, horizon = futures[future]
                results[index] = future.result()
                LOGGER.info(
                    "forecast model progress: %s/%s (%s %sD)",
                    completed,
                    len(specifications),
                    target,
                    horizon,
                )
        ordered = [results[index] for index in sorted(results)]
        predictions = pd.concat(
            [item[0] for item in ordered if not item[0].empty], ignore_index=True
        )
        fold_metrics = pd.concat(
            [item[1] for item in ordered if not item[1].empty], ignore_index=True
        )
        pfi_raw = pd.concat([item[2] for item in ordered if not item[2].empty], ignore_index=True)
        predictions = add_sequential_distribution_forecasts(predictions, self.config)
        metrics, null = _build_model_metrics(predictions, self.config)
        pfi_summary = _summarize_pfi(pfi_raw)

        gate_specs = metrics[metrics["development_gate"]]
        loco_results: dict[tuple[str, int], pd.DataFrame] = {}
        if not gate_specs.empty:
            with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
                futures = {}
                for spec in gate_specs.itertuples():
                    sample = data[
                        data["target"].eq(spec.target) & data["horizon"].eq(spec.horizon)
                    ].copy()
                    future = pool.submit(
                        _run_loco_specification,
                        sample,
                        str(spec.target),
                        int(spec.horizon),
                        features,
                        feature_groups,
                        predictions,
                        fold_metrics,
                        self.config,
                    )
                    futures[future] = (spec.target, spec.horizon)
                for completed, future in enumerate(as_completed(futures), start=1):
                    frame = future.result()
                    if not frame.empty:
                        target, horizon = futures[future]
                        loco_results[(str(target), int(horizon))] = frame
                    LOGGER.info("forecast LOCO progress: %s/%s", completed, len(futures))
        loco_raw = (
            pd.concat([loco_results[key] for key in sorted(loco_results)], ignore_index=True)
            if loco_results
            else pd.DataFrame()
        )
        loco_summary = (
            _summarize_loco(loco_raw, metrics, pfi_summary, self.config)
            if not loco_raw.empty
            else pd.DataFrame()
        )

        explanation_specs = (
            metrics[metrics["development_gate"]]
            .sort_values(["live_model_eligible", "development_oos_r2"], ascending=[False, False])
            .head(int(self.config.forecast["explain_max_specs"]))
        )
        if explanation_specs.empty:
            explanation_specs = metrics.nlargest(3, "development_oos_r2")
        shap_values = _run_shap_explanations(
            data,
            features,
            feature_groups,
            explanation_specs,
            predictions,
            self.config,
        )
        shap_summary = _summarize_shap(shap_values, top_k=int(self.config.forecast["shap_top_k"]))
        usability = _build_feature_usability(shap_summary, loco_summary, metrics, self.config)
        latest, latest_drivers = _run_latest_forecasts(
            data,
            panel,
            features,
            feature_groups,
            metrics,
            registry,
            predictions,
            usability,
            loco_summary,
            self.config,
        )

        artifacts = {
            "forecast_predictions.parquet": predictions,
            "forecast_fold_metrics.parquet": fold_metrics,
            "forecast_model_metrics.parquet": metrics,
            "forecast_null_distribution.parquet": null,
            "forecast_group_pfi_raw.parquet": pfi_raw,
            "forecast_group_pfi_summary.parquet": pfi_summary,
            "forecast_loco_raw.parquet": loco_raw,
            "forecast_loco_summary.parquet": loco_summary,
            "forecast_explanation_specs.parquet": explanation_specs,
            "forecast_shap_values.parquet": shap_values,
            "forecast_shap_summary.parquet": shap_summary,
            "forecast_feature_usability.parquet": usability,
            "latest_ml_forecasts.parquet": latest,
            "latest_ml_forecast_drivers.parquet": latest_drivers,
        }
        for name, frame in artifacts.items():
            _atomic_parquet(frame, self.config.paths.processed / name)
        summary = _forecast_summary(
            source_summary=source_summary,
            features=features,
            registry=registry,
            metrics=metrics,
            predictions=predictions,
            loco_summary=loco_summary,
            usability=usability,
            latest=latest,
            pfi_raw=pfi_raw,
            null=null,
            explanation_specs=explanation_specs,
            shap_values=shap_values,
            config=self.config,
        )
        return _write_forecast_reports(
            metrics,
            latest,
            latest_drivers,
            usability,
            loco_summary,
            summary,
            self.config,
        )
