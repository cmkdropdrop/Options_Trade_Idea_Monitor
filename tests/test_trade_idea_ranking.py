from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_rv.trade_idea_model import (
    TradeIdeaModelSettings,
    fit_trade_idea_models,
    prepare_trade_idea_frame,
)
from energy_rv.trade_idea_ranking import (
    assign_horizon_ranks,
    feature_importance_score,
    harmonic_opportunity_score,
    lofo_weighted_feature_score,
    model_independent_risk_reward_score,
    run_trade_idea_lofo,
)


def test_local_feature_score_is_bounded_scale_invariant_and_excludes_controls() -> None:
    effects = pd.Series({"surface": 2.0, "context": -0.5, "tenor_30": -100.0})
    stability = pd.Series({"surface": 1.0, "context": 0.5, "tenor_30": 1.0})
    groups = {
        "surface": "surface",
        "context": "non_surface",
        "tenor_30": "structural_control",
    }

    score = feature_importance_score(effects, stability, groups)
    scaled = feature_importance_score(17.0 * effects, stability, groups)

    assert 0.0 <= score["score"] <= 100.0
    assert score["score"] == pytest.approx(scaled["score"])
    assert score["features_scored"] == 2
    assert score["supporting_importance_share"] == pytest.approx(0.8)
    assert score["context_importance_share"] == pytest.approx(0.2)


def _risk_labels() -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=50)
    long = np.asarray([2.0] * 30 + [-1.0] * 20, dtype=float)
    return pd.DataFrame(
        {
            "trade_family": "atm_straddle",
            "asset": "LO",
            "tenor_dte": 30,
            "horizon_sessions": 3,
            "exit_date": dates,
            "executable": True,
            "chronology_pass": True,
            "measured_delta_hedged_long_net_pnl_per_gross_vega": long,
            "measured_delta_hedged_short_net_pnl_per_gross_vega": -long - 0.5,
            # Poison columns document that the model-independent function does
            # not consume model forecasts or feature values.
            "full_prediction": 1_000_000.0,
            "feature": "must_not_be_used",
        }
    )


def test_risk_reward_uses_fixed_side_completed_markouts_and_no_model_inputs() -> None:
    labels = _risk_labels()
    future = labels.tail(1).copy()
    future["exit_date"] = pd.Timestamp("2027-01-01")
    future["measured_delta_hedged_long_net_pnl_per_gross_vega"] = 1_000_000.0
    labels = pd.concat([labels, future], ignore_index=True)

    long = model_independent_risk_reward_score(
        labels,
        family="atm_straddle",
        asset="LO",
        tenor_dte=30,
        horizon_sessions=3,
        side="LONG",
        as_of="2026-01-01",
        bootstrap_replicates=99,
        bootstrap_block_observations=5,
        seed=7,
    )
    short = model_independent_risk_reward_score(
        labels,
        family="atm_straddle",
        asset="LO",
        tenor_dte=30,
        horizon_sessions=3,
        side="SHORT",
        as_of="2026-01-01",
        bootstrap_replicates=99,
        bootstrap_block_observations=5,
        seed=7,
    )

    assert long["observations"] == 50
    assert long["model_or_feature_inputs_used"] is False
    assert long["side_fixed_before_outcome_analysis"] is True
    assert long["reward_component"] == pytest.approx(1.2)
    assert long["risk_component"] == pytest.approx(0.4)
    assert long["point_score"] == pytest.approx(75.0)
    assert long["score"] == pytest.approx(long["score_interval_low"])
    assert 0.0 <= long["score"] <= long["score_interval_high"] <= 100.0
    assert short["point_score"] < long["point_score"]


def test_risk_reward_includes_an_exit_on_as_of_but_excludes_later_outcomes() -> None:
    labels = _risk_labels().iloc[:3].copy()
    labels["exit_date"] = pd.to_datetime(
        ["2025-12-31", "2026-01-01", "2026-01-02"]
    )
    labels["measured_delta_hedged_long_net_pnl_per_gross_vega"] = [2.0, -1.0, 1e6]

    result = model_independent_risk_reward_score(
        labels,
        family="atm_straddle",
        asset="LO",
        tenor_dte=30,
        horizon_sessions=3,
        side="LONG",
        as_of="2026-01-01",
        minimum_observations=1,
        bootstrap_replicates=19,
        bootstrap_block_observations=1,
        seed=7,
    )

    assert result["observations"] == 2
    assert result["point_score"] == pytest.approx(100.0 * 1.0 / 1.5)


def test_harmonic_score_and_ranks_penalize_a_weak_component_deterministically() -> None:
    assert harmonic_opportunity_score(80.0, 20.0) == pytest.approx(32.0)
    assert harmonic_opportunity_score(80.0, 0.0) == 0.0
    candidates = [
        {
            "candidate_id": "B",
            "horizon_sessions": 3,
            "ranking": {
                "overall_score": 40.0,
                "feature_importance_score": 50.0,
                "risk_reward_score": 33.333333,
            },
        },
        {
            "candidate_id": "A",
            "horizon_sessions": 3,
            "ranking": {
                "overall_score": 40.0,
                "feature_importance_score": 50.0,
                "risk_reward_score": 33.333333,
            },
        },
    ]
    assign_horizon_ranks(candidates)
    ranks = {row["candidate_id"]: row["ranking"]["rank"] for row in candidates}
    assert ranks == {"A": 1, "B": 2}
    assert {row["ranking"]["universe_size"] for row in candidates} == {2}


def _lofo_inputs():
    calendar = list(pd.bdate_range("2024-01-02", periods=90))
    labels = []
    features = []
    for index, signal_date in enumerate(calendar[:-5]):
        surface = float(np.sin(index / 5.0))
        context = float(((index % 9) - 4) / 4.0)
        gross = 0.05 * surface + 2.0 * context
        labels.append(
            {
                "label_id": f"rr_{index}",
                "trade_family": "risk_reversal_25d",
                "horizon_sessions": 3,
                "signal_date": signal_date,
                "entry_date": calendar[index + 1],
                "exit_date": calendar[index + 4],
                "asset": "LO",
                "tenor_dte": 30,
                "executable": True,
                "gross_repricing_per_gross_vega": gross,
                "cost_per_gross_vega": 0.1,
                "long_net_pnl_per_gross_vega": gross - 0.1,
                "short_net_pnl_per_gross_vega": -gross - 0.1,
            }
        )
        features.append(
            {
                "analysis_date": signal_date,
                "asset": "LO",
                "tenor_dte": 30,
                "surface": surface,
                "context": context,
            }
        )
    settings = TradeIdeaModelSettings(
        min_train_dates=25,
        min_train_rows=25,
        test_dates=8,
        embargo_dates=1,
        ridge_alphas=(0.1,),
        inner_validation_fraction=0.15,
        inner_min_validation_dates=3,
        inner_min_train_dates=10,
        final_holdout_start=calendar[68],
    )
    return pd.DataFrame(labels), pd.DataFrame(features), settings


def test_trade_specific_lofo_weights_current_exact_contributions() -> None:
    labels, features, settings = _lofo_inputs()
    result = fit_trade_idea_models(
        labels,
        features,
        surface_features=("surface",),
        full_features=("surface", "context"),
        settings=settings,
    )
    frame = prepare_trade_idea_frame(
        labels,
        features,
        surface_features=("surface",),
        full_features=("surface", "context"),
    )
    raw, summary = run_trade_idea_lofo(
        {"risk_reversal_25d": frame},
        result,
        {"risk_reversal_25d": ("surface", "context")},
        {"surface": "surface", "context": "non_surface"},
        settings=settings,
        bootstrap_block_days=3,
        bootstrap_replicates=49,
        fdr_q=0.20,
        seed=11,
    )

    development = summary[summary["period"].eq("development")].set_index("feature")
    assert development.loc["context", "date_equal_delta_mae"] > development.loc[
        "surface", "date_equal_delta_mae"
    ]
    current = features.tail(1)
    fitted = result.get_model("risk_reversal_25d", 3, "full")
    contribution, _, prediction = fitted.additive_contributions(current)
    direction = 1.0 if prediction[0] >= 0.0 else -1.0
    score = lofo_weighted_feature_score(
        contribution.iloc[0] * direction,
        raw,
        summary,
        {"surface": "surface", "context": "non_surface"},
    )
    assert score["status"] == "EVALUATED"
    assert score["weights"]["context"] > score["weights"]["surface"]
    assert 0.0 <= score["score"] <= 100.0
    assert score["features_scored"] == 2
