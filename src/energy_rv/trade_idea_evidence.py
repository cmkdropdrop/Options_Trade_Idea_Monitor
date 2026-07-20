"""Validation gates for the classic-trade repricing models."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .forecast import SynchronizedBlockPermuter
from .trade_idea_interactions import benjamini_hochberg


def _stable_seed(base: int, *parts: object) -> int:
    payload = "|".join([str(base), *(str(part) for part in parts)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**32 - 1)


def _safe_rank_ic(actual: np.ndarray, prediction: np.ndarray) -> float:
    finite = np.isfinite(actual) & np.isfinite(prediction)
    if finite.sum() < 3 or np.unique(actual[finite]).size < 2 or np.unique(
        prediction[finite]
    ).size < 2:
        return math.nan
    return float(spearmanr(actual[finite], prediction[finite]).statistic)


def _date_equal_error(frame: pd.DataFrame, prediction: str, power: int = 1) -> float:
    error = np.abs(frame["actual"] - frame[prediction]) ** int(power)
    return float(
        pd.DataFrame({"signal_date": frame["signal_date"], "error": error})
        .groupby("signal_date", sort=True)["error"]
        .mean()
        .mean()
    )


def _point_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    if frame.empty:
        return {
            "observations": 0,
            "signal_dates": 0,
            "date_equal_mae": math.nan,
            "surface_date_equal_mae": math.nan,
            "mean_date_equal_mae": math.nan,
            "zero_date_equal_mae": math.nan,
            "oos_r2_vs_expanding_mean": math.nan,
            "oos_r2_vs_zero": math.nan,
            "rank_ic": math.nan,
            "full_vs_surface_mae_edge": math.nan,
        }
    actual = frame["actual"].to_numpy(dtype=float)
    full = frame["full_prediction"].to_numpy(dtype=float)
    full_mae = _date_equal_error(frame, "full_prediction")
    surface_mae = _date_equal_error(frame, "surface_only_prediction")
    full_mse = _date_equal_error(frame, "full_prediction", power=2)
    mean_mse = _date_equal_error(frame, "expanding_mean_prediction", power=2)
    zero_mse = _date_equal_error(frame, "zero_prediction", power=2)
    return {
        "observations": int(len(frame)),
        "signal_dates": int(frame["signal_date"].nunique()),
        "date_equal_mae": full_mae,
        "surface_date_equal_mae": surface_mae,
        "mean_date_equal_mae": _date_equal_error(frame, "expanding_mean_prediction"),
        "zero_date_equal_mae": _date_equal_error(frame, "zero_prediction"),
        "oos_r2_vs_expanding_mean": (
            float(1.0 - full_mse / mean_mse) if mean_mse > 0 else math.nan
        ),
        "oos_r2_vs_zero": (
            float(1.0 - full_mse / zero_mse) if zero_mse > 0 else math.nan
        ),
        "rank_ic": _safe_rank_ic(actual, full),
        "full_vs_surface_mae_edge": float(surface_mae - full_mae),
    }


def _daily_surface_edge(frame: pd.DataFrame) -> pd.Series:
    work = frame.assign(
        _edge=(frame["actual"] - frame["surface_only_prediction"]).abs()
        - (frame["actual"] - frame["full_prediction"]).abs()
    )
    return work.groupby("signal_date", sort=True)["_edge"].mean()


def _moving_block_ci(
    values: pd.Series,
    *,
    block_days: int,
    replicates: int,
    seed: int,
) -> tuple[float, float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(clean) < 2:
        return math.nan, math.nan, math.nan
    if int(replicates) < 1 or int(block_days) < 1:
        raise ValueError("bootstrap_replicates and bootstrap_block_days must be positive")
    width = max(1, min(int(block_days), max(len(clean) // 2, 1)))
    rng = np.random.default_rng(seed)
    draws = np.empty(int(replicates), dtype=float)
    for index in range(int(replicates)):
        sampled: list[float] = []
        while len(sampled) < len(clean):
            start = int(rng.integers(0, len(clean)))
            sampled.extend(clean[(start + np.arange(width)) % len(clean)].tolist())
        draws[index] = float(np.mean(sampled[: len(clean)]))
    return (
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        float((np.count_nonzero(draws <= 0.0) + 1) / (len(draws) + 1)),
    )


def _permutation_p_value(
    frame: pd.DataFrame,
    *,
    permutations: int,
    block_days: int,
    seed: int,
) -> tuple[float, int, float]:
    """Synchronized date-block null for Full squared-error edge versus prior mean."""

    if int(permutations) < 1 or int(block_days) < 1:
        raise ValueError("null_permutations and null_block_days must be positive")
    ordered = frame.sort_values(
        ["signal_date", "asset", "tenor_dte"], kind="stable"
    ).reset_index(drop=True)
    if ordered["signal_date"].nunique() < 4:
        return math.nan, 0, math.nan
    actual = ordered["actual"].to_numpy(dtype=float)
    full = ordered["full_prediction"].to_numpy(dtype=float)
    prior_mean = ordered["expanding_mean_prediction"].to_numpy(dtype=float)
    target_dates = ordered["signal_date"].reset_index(drop=True)

    def date_equal_edge(candidate_actual: np.ndarray) -> float:
        row_edge = np.square(candidate_actual - prior_mean) - np.square(
            candidate_actual - full
        )
        return float(
            pd.DataFrame({"signal_date": target_dates, "edge": row_edge})
            .groupby("signal_date", sort=True)["edge"]
            .mean()
            .mean()
        )

    observed = date_equal_edge(actual)
    metadata = ordered[["signal_date", "asset", "tenor_dte"]].rename(
        columns={"signal_date": "analysis_date"}
    )
    permuter = SynchronizedBlockPermuter.from_metadata(metadata, int(block_days))
    rng = np.random.default_rng(seed)
    exceed = 0
    fallback_total = 0
    for _ in range(int(permutations)):
        positions, fallbacks = permuter.draw_with_diagnostics(rng)
        statistic = date_equal_edge(actual[positions])
        exceed += statistic >= observed
        fallback_total += int(fallbacks)
    return (
        float((exceed + 1) / (int(permutations) + 1)),
        len(permuter.date_blocks),
        float(fallback_total / int(permutations)),
    )


def _fixed_holdout_audit(
    frame: pd.DataFrame,
    boundary: pd.Timestamp,
) -> dict[str, bool]:
    """Verify that holdout rows came from one fit using only pre-boundary labels."""

    audit_columns = {
        "fold",
        "period",
        "is_final_holdout",
        "train_signal_end",
        "max_train_exit_date",
        "test_start",
        "test_end",
    }
    if not audit_columns.issubset(frame.columns):
        return {
            "fixed_holdout_provenance_available": False,
            "development_purge_pass": False,
            "holdout_fixed_training_pass": False,
        }
    work = frame.copy()
    for column in (
        "train_signal_end",
        "max_train_exit_date",
        "test_start",
        "test_end",
    ):
        work[column] = pd.to_datetime(work[column], errors="coerce").dt.normalize()
    if work[
        ["train_signal_end", "max_train_exit_date", "test_start", "test_end"]
    ].isna().any().any():
        return {
            "fixed_holdout_provenance_available": True,
            "development_purge_pass": False,
            "holdout_fixed_training_pass": False,
        }
    expected_holdout = work["signal_date"].ge(boundary)
    reported_holdout = work["is_final_holdout"].eq(True)  # noqa: E712
    development = work[~expected_holdout]
    holdout = work[expected_holdout]
    development_purge = bool(
        not development.empty
        and development["max_train_exit_date"].lt(development["test_start"]).all()
        and development["period"].eq("development").all()
        and ~reported_holdout.loc[development.index].any()
    )
    holdout_fixed = bool(
        not holdout.empty
        and reported_holdout.loc[holdout.index].all()
        and holdout["period"].eq("final_holdout").all()
        and holdout["fold"].nunique(dropna=False) == 1
        and holdout["train_signal_end"].nunique(dropna=False) == 1
        and holdout["max_train_exit_date"].nunique(dropna=False) == 1
        and holdout["test_start"].nunique(dropna=False) == 1
        and holdout["test_end"].nunique(dropna=False) == 1
        and holdout["train_signal_end"].max() < boundary
        and holdout["max_train_exit_date"].max() < holdout["signal_date"].min()
        and holdout["test_start"].iloc[0] == holdout["signal_date"].min()
        and holdout["test_end"].iloc[0] == holdout["signal_date"].max()
        and reported_holdout.equals(expected_holdout)
    )
    return {
        "fixed_holdout_provenance_available": True,
        "development_purge_pass": development_purge,
        "holdout_fixed_training_pass": holdout_fixed,
    }


def validate_trade_idea_models(
    predictions: pd.DataFrame,
    *,
    settings: dict[str, Any],
    seed: int = 42,
) -> pd.DataFrame:
    """Summarize Development/holdout evidence and apply preconfigured gates."""

    required = {
        "trade_family",
        "horizon_sessions",
        "signal_date",
        "actual_gross_repricing_per_gross_vega",
        "full_prediction",
        "surface_only_prediction",
        "expanding_mean_prediction",
        "zero_prediction",
        "asset",
        "tenor_dte",
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"trade-idea predictions are missing columns: {missing}")
    if predictions.empty:
        raise ValueError("trade-idea predictions are empty")
    for setting_name, default in (
        ("bootstrap_block_days", 10),
        ("bootstrap_replicates", 1_000),
        ("null_block_days", 10),
        ("null_permutations", 499),
    ):
        if int(settings.get(setting_name, default)) < 1:
            raise ValueError(f"{setting_name} must be positive")
    work = predictions.copy()
    work["signal_date"] = pd.to_datetime(
        work["signal_date"], errors="coerce"
    ).dt.normalize()
    if work["signal_date"].isna().any():
        raise ValueError("trade-idea predictions contain invalid signal_date values")
    work = work.rename(
        columns={"actual_gross_repricing_per_gross_vega": "actual"}
    )
    numeric_columns = [
        "actual",
        "full_prediction",
        "surface_only_prediction",
        "expanding_mean_prediction",
        "zero_prediction",
    ]
    for column in numeric_columns:
        work[column] = pd.to_numeric(work[column], errors="coerce")
        if not np.isfinite(work[column].to_numpy(dtype=float)).all():
            raise ValueError(f"trade-idea predictions contain non-finite {column}")
    if not np.allclose(work["zero_prediction"], 0.0, rtol=0.0, atol=1e-12):
        raise ValueError("zero_prediction must be the zero-repricing baseline")
    identity = [
        "trade_family",
        "horizon_sessions",
        "signal_date",
        "asset",
        "tenor_dte",
    ]
    if work.duplicated(identity).any():
        raise ValueError("trade-idea predictions contain duplicate specification rows")
    if "final_holdout_start" not in settings:
        raise ValueError("settings is missing final_holdout_start")
    try:
        boundary = pd.Timestamp(settings["final_holdout_start"]).normalize()
    except (TypeError, ValueError) as exc:
        raise ValueError("final_holdout_start is invalid") from exc
    if pd.isna(boundary):
        raise ValueError("final_holdout_start is invalid")
    records: list[dict[str, Any]] = []
    for (family, horizon), sample in work.groupby(
        ["trade_family", "horizon_sessions"], sort=True
    ):
        development = sample[sample["signal_date"].lt(boundary)]
        holdout = sample[sample["signal_date"].ge(boundary)]
        dev = _point_metrics(development)
        fixed = _point_metrics(holdout)
        chronology = _fixed_holdout_audit(sample, boundary)
        ci_low, ci_high, edge_p = _moving_block_ci(
            _daily_surface_edge(development),
            block_days=int(settings.get("bootstrap_block_days", 10)),
            replicates=int(settings.get("bootstrap_replicates", 1_000)),
            seed=_stable_seed(seed, family, horizon, "surface_edge"),
        )
        null_p, effective_blocks, mean_fallbacks = _permutation_p_value(
            development,
            permutations=int(settings.get("null_permutations", 499)),
            block_days=int(settings.get("null_block_days", 10)),
            seed=_stable_seed(seed, family, horizon, "null"),
        )
        records.append(
            {
                "trade_family": family,
                "horizon_sessions": int(horizon),
                **{f"development_{key}": value for key, value in dev.items()},
                **{f"holdout_{key}": value for key, value in fixed.items()},
                "development_full_vs_surface_edge_ci_low": ci_low,
                "development_full_vs_surface_edge_ci_high": ci_high,
                "development_full_vs_surface_edge_p_value": edge_p,
                "development_block_null_p_value": null_p,
                "development_block_null_effective_blocks": effective_blocks,
                "development_block_null_mean_source_fallbacks": mean_fallbacks,
                **chronology,
            }
        )
    result = pd.DataFrame(records)
    result["development_block_null_q_value"] = benjamini_hochberg(
        result["development_block_null_p_value"]
    )
    bootstrap_days = int(settings.get("bootstrap_block_days", 10))
    null_days = int(settings.get("null_block_days", 10))
    development_min_dates = int(
        settings.get("development_min_signal_dates", max(20, 2 * bootstrap_days, 2 * null_days))
    )
    holdout_min_dates = int(
        settings.get("holdout_min_signal_dates", max(10, bootstrap_days))
    )
    if development_min_dates < 1 or holdout_min_dates < 1:
        raise ValueError("minimum evidence signal-date counts must be positive")
    result["development_sample_gate"] = result["development_signal_dates"].ge(
        development_min_dates
    )
    result["holdout_sample_gate"] = result["holdout_signal_dates"].ge(
        holdout_min_dates
    )
    result["development_predictive_gate"] = (
        result["development_sample_gate"]
        & result["development_purge_pass"]
        & result["development_oos_r2_vs_zero"].gt(
            float(settings.get("development_min_oos_r2_vs_zero", 0.0))
        )
        & result["development_oos_r2_vs_expanding_mean"].gt(
            float(settings.get("development_min_oos_r2_vs_historical_mean", 0.0))
        )
        & result["development_rank_ic"].abs().gt(
            float(settings.get("development_min_abs_rank_ic", 0.05))
        )
        & result["development_block_null_q_value"].le(
            float(settings.get("fdr_q", 0.10))
        )
    )
    result["holdout_confirmation_gate"] = (
        result["holdout_sample_gate"]
        & result["holdout_fixed_training_pass"]
        & result["holdout_oos_r2_vs_zero"].gt(
            float(settings.get("holdout_min_oos_r2_vs_zero", 0.0))
        )
        & result["holdout_oos_r2_vs_expanding_mean"].gt(
            float(settings.get("holdout_min_oos_r2_vs_historical_mean", 0.0))
        )
        & result["holdout_rank_ic"].gt(
            float(settings.get("holdout_min_rank_ic", 0.03))
        )
    )
    development_incremental = result["development_full_vs_surface_mae_edge"].gt(0.0)
    if bool(settings.get("require_full_vs_surface_development_ci", True)):
        development_incremental &= result[
            "development_full_vs_surface_edge_ci_low"
        ].gt(0.0)
    holdout_incremental = pd.Series(True, index=result.index, dtype=bool)
    if bool(settings.get("require_full_vs_surface_holdout_positive", True)):
        holdout_incremental &= result["holdout_full_vs_surface_mae_edge"].gt(0.0)
    result["non_surface_incremental_gate"] = (
        result["development_sample_gate"]
        & result["holdout_sample_gate"]
        & development_incremental
        & holdout_incremental
    )
    result["model_evidence_gate"] = (
        result["development_predictive_gate"]
        & result["holdout_confirmation_gate"]
        & result["non_surface_incremental_gate"]
    )
    return result.sort_values(
        ["trade_family", "horizon_sessions"], kind="stable"
    ).reset_index(drop=True)
