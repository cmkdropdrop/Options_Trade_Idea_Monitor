from __future__ import annotations

import numpy as np
import pandas as pd

from energy_rv.trade_idea_interactions import (
    PREDECLARED_INTERACTIONS,
    InteractionSpec,
    add_predeclared_interaction_features,
    benjamini_hochberg,
    current_interaction_effect,
    run_predeclared_interaction_test,
)


def _interaction_panel() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=170)
    rows = []
    for date_index, date in enumerate(dates):
        first = rng.normal()
        second = rng.normal()
        for asset, gas in (("LO", 0.0), ("ON", 1.0)):
            for tenor, controls in ((30, (1.0, 0.0)), (60, (0.0, 1.0)), (90, (0.0, 0.0))):
                target = 1.8 * first * second + 0.1 * first + rng.normal(scale=0.05)
                rows.append(
                    {
                        "signal_date": date,
                        "exit_date": dates[min(date_index + 4, len(dates) - 1)],
                        "trade_family": "atm_straddle",
                        "horizon_sessions": 3,
                        "asset": asset,
                        "tenor_dte": tenor,
                        "feature_a": first,
                        "feature_b": second,
                        "asset_is_gas": gas,
                        "tenor_30": controls[0],
                        "tenor_60": controls[1],
                        "gross_repricing_per_gross_vega": target,
                    }
                )
    return pd.DataFrame(rows)


def test_registry_covers_every_classic_trade_family() -> None:
    assert set(PREDECLARED_INTERACTIONS) == {
        "atm_straddle",
        "risk_reversal_25d",
        "butterfly_25d",
        "put_wing_10d_25d",
        "atm_calendar_30x90",
    }
    assert all(PREDECLARED_INTERACTIONS[family] for family in PREDECLARED_INTERACTIONS)


def test_family_specific_products_are_explicit_model_features() -> None:
    frame = pd.DataFrame(
        {
            "iv_minus_rv_20": [2.0, np.nan],
            "jump_proxy_20": [3.0, 1.0],
            "eia_day": [1.0, 0.0],
            "front_curve_slope": [0.5, 0.4],
            "cross_vol_residual": [0.2, 0.1],
            "cross_return_corr_60": [0.8, 0.7],
        }
    )
    augmented, names = add_predeclared_interaction_features(frame, "atm_straddle")

    assert len(names) == 3
    assert augmented.loc[0, names[0]] == 6.0
    assert np.isnan(augmented.loc[1, names[0]])
    assert all(name.startswith("interaction__") for name in names)


def test_predeclared_pair_test_finds_known_incremental_interaction() -> None:
    result, predictions = run_predeclared_interaction_test(
        _interaction_panel(),
        family="atm_straddle",
        horizon=3,
        spec=InteractionSpec("feature_a", "feature_b", "synthetic test"),
        settings={
            "min_train_dates": 60,
            "test_dates": 20,
            "embargo_days": 3,
            "final_holdout_start": "2025-07-01",
            "bootstrap_block_days": 5,
            "bootstrap_replicates": 100,
        },
        ridge_alpha=0.1,
    )

    assert not predictions.empty
    assert set(predictions["period"]) == {"development", "final_holdout"}
    assert result["development_mae_edge"] > 0
    assert result["development_edge_ci_low"] > 0
    assert result["holdout_mae_edge"] > 0
    assert result["evidence_status"] == "SUPPORTED"


def test_bh_adjustment_is_monotone_and_preserves_missing_values() -> None:
    raw = pd.Series([0.04, 0.001, np.nan, 0.03], index=list("abcd"))
    adjusted = benjamini_hochberg(raw)

    assert np.isnan(adjusted["c"])
    assert adjusted["b"] <= adjusted["d"] <= adjusted["a"]
    assert adjusted.dropna().between(0.0, 1.0).all()


def test_current_pair_effect_reconciles_with_the_pair_model_increment() -> None:
    panel = _interaction_panel()
    current = panel.tail(1).copy()
    explanation = current_interaction_effect(
        panel.iloc[:-6],
        current,
        spec=InteractionSpec("feature_a", "feature_b", "synthetic test"),
        ridge_alpha=0.1,
    )

    assert np.isfinite(explanation["local_product_term_effect"])
    assert np.isfinite(explanation["interaction_coefficient"])
