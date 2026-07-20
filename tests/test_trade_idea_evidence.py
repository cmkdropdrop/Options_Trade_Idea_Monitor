from __future__ import annotations

import numpy as np
import pandas as pd

from energy_rv.trade_idea_evidence import validate_trade_idea_models


def _predictions() -> pd.DataFrame:
    rng = np.random.default_rng(13)
    rows = []
    dates = pd.bdate_range("2025-01-02", periods=150)
    for index, date in enumerate(dates):
        for asset, tenor in (("LO", 30), ("ON", 60)):
            actual = np.sin(index / 8.0) + (0.2 if asset == "ON" else -0.2)
            rows.append(
                {
                    "trade_family": "atm_straddle",
                    "horizon_sessions": 3,
                    "signal_date": date,
                    "asset": asset,
                    "tenor_dte": tenor,
                    "actual_gross_repricing_per_gross_vega": actual,
                    "full_prediction": actual + rng.normal(scale=0.03),
                    "surface_only_prediction": actual + rng.normal(scale=0.30),
                    "expanding_mean_prediction": 0.0,
                    "zero_prediction": 0.0,
                }
            )
    return pd.DataFrame(rows)


def _with_fixed_holdout_provenance(
    predictions: pd.DataFrame, boundary: str | pd.Timestamp
) -> pd.DataFrame:
    work = predictions.copy()
    boundary = pd.Timestamp(boundary)
    signal_date = pd.to_datetime(work["signal_date"])
    holdout = signal_date.ge(boundary)
    first_holdout = signal_date[holdout].min()
    last_holdout = signal_date[holdout].max()
    work["period"] = np.where(holdout, "final_holdout", "development")
    work["is_final_holdout"] = holdout
    work["fold"] = np.where(
        holdout,
        "final_holdout",
        "wf_" + signal_date.dt.strftime("%Y%m%d"),
    )
    work["train_signal_end"] = signal_date - pd.offsets.BDay(5)
    work["max_train_exit_date"] = signal_date - pd.offsets.BDay(1)
    work["test_start"] = signal_date
    work["test_end"] = signal_date
    work.loc[holdout, "train_signal_end"] = first_holdout - pd.offsets.BDay(8)
    work.loc[holdout, "max_train_exit_date"] = first_holdout - pd.offsets.BDay(1)
    work.loc[holdout, "test_start"] = first_holdout
    work.loc[holdout, "test_end"] = last_holdout
    return work


def test_validation_separates_development_holdout_and_surface_uplift() -> None:
    boundary = "2025-06-01"
    result = validate_trade_idea_models(
        _with_fixed_holdout_provenance(_predictions(), boundary),
        settings={
            "final_holdout_start": boundary,
            "bootstrap_block_days": 5,
            "bootstrap_replicates": 100,
            "null_block_days": 5,
            "null_permutations": 99,
            "development_min_oos_r2_vs_zero": 0.0,
            "development_min_oos_r2_vs_historical_mean": 0.0,
            "development_min_abs_rank_ic": 0.05,
            "holdout_min_oos_r2_vs_zero": 0.0,
            "holdout_min_oos_r2_vs_historical_mean": 0.0,
            "holdout_min_rank_ic": 0.03,
            "fdr_q": 0.10,
        },
    )

    row = result.iloc[0]
    assert row["development_observations"] > 0
    assert row["holdout_observations"] > 0
    assert row["development_oos_r2_vs_zero"] > 0.9
    assert row["holdout_oos_r2_vs_zero"] > 0.9
    assert row["development_full_vs_surface_mae_edge"] > 0
    assert row["development_full_vs_surface_edge_ci_low"] > 0
    assert row["holdout_full_vs_surface_mae_edge"] > 0
    assert bool(row["development_purge_pass"])
    assert bool(row["holdout_fixed_training_pass"])
    assert bool(row["non_surface_incremental_gate"])
    assert bool(row["model_evidence_gate"])


def test_validation_rejects_incomplete_prediction_schema() -> None:
    try:
        validate_trade_idea_models(
            _predictions().drop(columns="surface_only_prediction"),
            settings={"final_holdout_start": "2025-06-01"},
        )
    except ValueError as exc:
        assert "surface_only_prediction" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("incomplete prediction schema was accepted")


def test_date_equal_r2_and_synchronized_null_support_an_incomplete_panel() -> None:
    boundary = "2025-06-01"
    predictions = _with_fixed_holdout_provenance(_predictions(), boundary)
    development_dates = pd.to_datetime(predictions["signal_date"]).lt(boundary)
    first_development_date = predictions.loc[development_dates, "signal_date"].iloc[0]
    predictions = predictions[
        ~(
            predictions["signal_date"].eq(first_development_date)
            & predictions["asset"].eq("ON")
        )
    ].copy()
    result = validate_trade_idea_models(
        predictions,
        settings={
            "final_holdout_start": boundary,
            "bootstrap_block_days": 5,
            "bootstrap_replicates": 50,
            "null_block_days": 5,
            "null_permutations": 49,
        },
    )
    development = predictions[pd.to_datetime(predictions["signal_date"]).lt(boundary)].copy()
    daily_full_mse = (
        np.square(
            development["actual_gross_repricing_per_gross_vega"]
            - development["full_prediction"]
        )
        .groupby(development["signal_date"])
        .mean()
        .mean()
    )
    daily_zero_mse = (
        np.square(development["actual_gross_repricing_per_gross_vega"])
        .groupby(development["signal_date"])
        .mean()
        .mean()
    )
    row = result.iloc[0]

    assert np.isclose(row["development_oos_r2_vs_zero"], 1.0 - daily_full_mse / daily_zero_mse)
    assert np.isfinite(row["development_block_null_p_value"])
    assert row["development_block_null_effective_blocks"] >= 2
    assert row["development_block_null_mean_source_fallbacks"] > 0


def test_fixed_holdout_gate_rejects_rolling_retraining_inside_holdout() -> None:
    boundary = "2025-06-01"
    predictions = _with_fixed_holdout_provenance(_predictions(), boundary)
    holdout = pd.to_datetime(predictions["signal_date"]).ge(boundary)
    predictions.loc[holdout, "fold"] = (
        "rolling_" + pd.to_datetime(predictions.loc[holdout, "signal_date"]).dt.strftime("%Y%m%d")
    )
    predictions.loc[holdout, "train_signal_end"] = (
        pd.to_datetime(predictions.loc[holdout, "signal_date"]) - pd.offsets.BDay(5)
    )
    predictions.loc[holdout, "max_train_exit_date"] = (
        pd.to_datetime(predictions.loc[holdout, "signal_date"]) - pd.offsets.BDay(1)
    )
    result = validate_trade_idea_models(
        predictions,
        settings={
            "final_holdout_start": boundary,
            "bootstrap_block_days": 5,
            "bootstrap_replicates": 50,
            "null_block_days": 5,
            "null_permutations": 49,
        },
    )

    row = result.iloc[0]
    assert not bool(row["holdout_fixed_training_pass"])
    assert not bool(row["holdout_confirmation_gate"])
    assert not bool(row["model_evidence_gate"])


def test_incremental_gate_honours_optional_holdout_uplift_setting() -> None:
    boundary = "2025-06-01"
    predictions = _with_fixed_holdout_provenance(_predictions(), boundary)
    holdout = pd.to_datetime(predictions["signal_date"]).ge(boundary)
    predictions.loc[holdout, "surface_only_prediction"] = predictions.loc[
        holdout, "actual_gross_repricing_per_gross_vega"
    ]
    common = {
        "final_holdout_start": boundary,
        "bootstrap_block_days": 5,
        "bootstrap_replicates": 50,
        "null_block_days": 5,
        "null_permutations": 49,
    }
    required = validate_trade_idea_models(
        predictions,
        settings={**common, "require_full_vs_surface_holdout_positive": True},
    )
    diagnostic_only = validate_trade_idea_models(
        predictions,
        settings={**common, "require_full_vs_surface_holdout_positive": False},
    )

    assert not bool(required.iloc[0]["non_surface_incremental_gate"])
    assert bool(diagnostic_only.iloc[0]["non_surface_incremental_gate"])


def test_zero_baseline_must_really_be_zero() -> None:
    predictions = _predictions()
    predictions.loc[predictions.index[0], "zero_prediction"] = 1.0

    with np.testing.assert_raises_regex(ValueError, "zero_prediction"):
        validate_trade_idea_models(
            predictions,
            settings={"final_holdout_start": "2025-06-01"},
        )
