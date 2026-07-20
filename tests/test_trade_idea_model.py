from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from energy_rv.trade_idea_evidence import validate_trade_idea_models
from energy_rv.trade_idea_model import (
    TradeIdeaModelSettings,
    fit_trade_idea_models,
)


def _model_inputs() -> tuple[pd.DataFrame, pd.DataFrame, TradeIdeaModelSettings]:
    calendar = list(pd.bdate_range("2024-01-02", periods=72))
    label_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    for index, signal_date in enumerate(calendar[:-5]):
        surface_level = float(np.sin(index / 5.0))
        inventory_signal = float(((index % 7) - 3) / 3.0)
        gross = 0.10 * surface_level + 2.0 * inventory_signal
        cost = 50.0 if index == 24 else 0.20 + 0.001 * index
        label_rows.append(
            {
                "label_id": f"risk_reversal_25d_LO_30D_3D_{signal_date.date()}",
                "trade_family": "risk_reversal_25d",
                "horizon_sessions": 3,
                "signal_date": signal_date,
                "entry_date": calendar[index + 1],
                "exit_date": calendar[index + 4],
                "asset": "LO",
                "tenor_dte": 30,
                "executable": True,
                "gross_repricing_per_gross_vega": gross,
                "cost_per_gross_vega": cost,
                "long_net_pnl_per_gross_vega": gross - cost,
                "short_net_pnl_per_gross_vega": -gross - cost,
            }
        )
        feature_rows.append(
            {
                "analysis_date": signal_date,
                "asset": "LO",
                "tenor_dte": 30,
                "surface_level": surface_level,
                "inventory_signal": inventory_signal,
            }
        )
    settings = TradeIdeaModelSettings(
        min_train_dates=20,
        min_train_rows=20,
        test_dates=5,
        embargo_dates=1,
        ridge_alphas=(0.0, 0.1, 1.0),
        inner_validation_fraction=0.20,
        inner_min_validation_dates=3,
        inner_min_train_dates=8,
        conservative_cost_quantile=0.90,
        min_cost_group_rows=5,
    )
    return pd.DataFrame(label_rows), pd.DataFrame(feature_rows), settings


def _fit(
    labels: pd.DataFrame, features: pd.DataFrame, settings: TradeIdeaModelSettings
):
    return fit_trade_idea_models(
        labels,
        features,
        surface_features=("surface_level",),
        full_features=("surface_level", "inventory_signal"),
        settings=settings,
    )


def test_oos_folds_are_purged_and_full_model_beats_surface_only() -> None:
    labels, features, settings = _model_inputs()
    result = _fit(labels, features, settings)

    assert not result.predictions.empty
    assert result.folds["purge_pass"].all()
    assert (
        pd.to_datetime(result.folds["max_train_exit_date"])
        < pd.to_datetime(result.folds["test_start"])
    ).all()
    assert {
        "full_ridge",
        "surface_only_ridge",
        "expanding_mean",
        "zero",
    } == set(result.metrics["model"])
    metrics = result.metrics.set_index("model")
    assert metrics.loc["full_ridge", "mae"] < metrics.loc["surface_only_ridge", "mae"]
    np.testing.assert_allclose(
        result.predictions["full_residual"],
        result.predictions["actual_gross_repricing_per_gross_vega"]
        - result.predictions["full_prediction"],
    )


def test_oos_cost_and_trade_side_use_training_information_only() -> None:
    labels, features, settings = _model_inputs()
    result = _fit(labels, features, settings)
    first_fold = result.folds.iloc[0]
    test_start = pd.Timestamp(first_fold["test_start"])
    train = labels[
        pd.to_datetime(labels["signal_date"]).le(pd.Timestamp(first_fold["train_signal_end"]))
        & pd.to_datetime(labels["exit_date"]).lt(test_start)
    ]
    expected_cost = float(train["cost_per_gross_vega"].quantile(0.90))
    predictions = result.predictions[result.predictions["fold"].eq(0)]

    np.testing.assert_allclose(
        predictions["conservative_cost_per_gross_vega"], expected_cost
    )
    assert predictions["actual_cost_per_gross_vega"].max() == 50.0
    assert predictions["conservative_cost_per_gross_vega"].max() < 1.0
    np.testing.assert_allclose(
        predictions["full_long_net_prediction"],
        predictions["full_prediction"]
        - predictions["conservative_cost_per_gross_vega"],
    )
    np.testing.assert_allclose(
        predictions["full_short_net_prediction"],
        -predictions["full_prediction"]
        - predictions["conservative_cost_per_gross_vega"],
    )
    expected_realised = np.where(
        predictions["preferred_side"].eq("LONG"),
        predictions["actual_long_net_pnl_per_gross_vega"],
        predictions["actual_short_net_pnl_per_gross_vega"],
    )
    np.testing.assert_allclose(
        predictions["selected_realized_net_pnl_per_gross_vega"], expected_realised
    )


def test_final_models_expose_fitted_preprocessor_costs_and_additive_values() -> None:
    labels, features, settings = _model_inputs()
    result = _fit(labels, features, settings)
    fitted = result.get_model("risk_reversal_25d", 3, "full")
    candidate = features.tail(2).rename(columns={"analysis_date": "signal_date"})

    prediction = fitted.predict(candidate)
    contributions, base, reconstructed = fitted.additive_contributions(candidate)
    adjusted = fitted.cost_adjusted_predictions(candidate)

    assert fitted.preprocessor.features == ("surface_level", "inventory_signal")
    assert fitted.max_training_exit_date == pd.Timestamp(labels["exit_date"].max())
    assert list(contributions.columns) == ["surface_level", "inventory_signal"]
    np.testing.assert_allclose(reconstructed, prediction)
    np.testing.assert_allclose(base + contributions.sum(axis=1), prediction)
    np.testing.assert_allclose(
        adjusted["selected_net_prediction"],
        np.abs(adjusted["gross_prediction"])
        - adjusted["conservative_cost_per_gross_vega"],
    )
    assert ("risk_reversal_25d", 3, "surface_only_ridge") in result.final_models


def test_later_features_cannot_change_an_earlier_oos_fold() -> None:
    labels, features, settings = _model_inputs()
    original = _fit(labels, features, settings)
    first_test_end = pd.Timestamp(original.folds.iloc[0]["test_end"])
    changed_features = features.copy()
    later = pd.to_datetime(changed_features["analysis_date"]).gt(first_test_end)
    changed_features.loc[later, "inventory_signal"] = 1_000_000.0
    changed = _fit(labels, changed_features, settings)

    original_first = original.predictions[original.predictions["fold"].eq(0)]
    changed_first = changed.predictions[changed.predictions["fold"].eq(0)]
    np.testing.assert_allclose(
        original_first["full_prediction"], changed_first["full_prediction"], rtol=0.0, atol=0.0
    )


def test_fixed_holdout_is_scored_once_from_pre_boundary_training_only() -> None:
    labels, features, settings = _model_inputs()
    boundary = pd.Timestamp(labels.loc[50, "signal_date"])
    result = _fit(labels, features, replace(settings, final_holdout_start=boundary))
    predictions = result.predictions
    development = predictions[predictions["signal_date"].lt(boundary)]
    holdout = predictions[predictions["signal_date"].ge(boundary)]

    assert not development.empty
    assert not holdout.empty
    assert development["period"].eq("development").all()
    assert ~development["is_final_holdout"].any()
    assert holdout["period"].eq("final_holdout").all()
    assert holdout["is_final_holdout"].all()
    assert holdout["fold"].nunique() == 1
    assert holdout["train_signal_end"].nunique() == 1
    assert holdout["max_train_exit_date"].nunique() == 1
    assert pd.Timestamp(holdout["train_signal_end"].iloc[0]) < boundary
    assert pd.Timestamp(holdout["max_train_exit_date"].iloc[0]) < boundary
    evidence = validate_trade_idea_models(
        predictions,
        settings={
            "final_holdout_start": boundary,
            "bootstrap_block_days": 3,
            "bootstrap_replicates": 20,
            "null_block_days": 3,
            "null_permutations": 19,
            "development_min_signal_dates": 5,
            "holdout_min_signal_dates": 5,
        },
    )
    assert bool(evidence.iloc[0]["development_purge_pass"])
    assert bool(evidence.iloc[0]["holdout_fixed_training_pass"])


def test_outcome_columns_are_rejected_as_features() -> None:
    labels, features, settings = _model_inputs()
    features["cost_per_gross_vega"] = 0.0

    with pytest.raises(ValueError, match="cannot be features"):
        fit_trade_idea_models(
            labels,
            features,
            surface_features=("surface_level",),
            full_features=("surface_level", "cost_per_gross_vega"),
            settings=settings,
        )
