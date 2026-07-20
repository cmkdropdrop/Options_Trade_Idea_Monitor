import pandas as pd

from energy_rv.presentation import (
    benchmark_label,
    format_market_value,
    rank_current_decisions,
    sequential_evidence_funnel,
    target_playbook,
)


def test_evidence_funnel_applies_gates_sequentially() -> None:
    metrics = pd.DataFrame(
        {
            "development_gate": [True, True, False, False],
            "holdout_confirmed": [True, False, True, False],
            "incremental_edge_confirmed": [True, True, True, False],
            "cluster_robust": [True, True, True, True],
            "decision_model_eligible": [True, False, False, False],
        }
    )

    funnel = sequential_evidence_funnel(metrics)

    assert funnel["specifications"].tolist() == [4, 2, 1, 1, 1, 1]


def test_decision_ranking_prefers_provisional_driver_evidence() -> None:
    forecasts = pd.DataFrame(
        {
            "forecast_id": ["model_only", "driver_backed"],
            "decision_model_eligible": [True, True],
            "live_driver_eligible": [False, True],
            "current_trigger": [True, True],
            "confidence_score": [0.9, 0.2],
        }
    )

    ranked = rank_current_decisions(forecasts)

    assert ranked.iloc[0]["forecast_id"] == "driver_backed"


def test_share_values_are_presented_in_trader_units() -> None:
    assert format_market_value(0.038233, "share") == "3.82%"
    assert format_market_value(0.011412, "share", change=True) == "+1.14 pp"


def test_tail_playbook_does_not_claim_an_executable_structure() -> None:
    playbook = target_playbook("deep_tail_80_share_repricing")

    assert "mean-reverting" in playbook.market_read
    assert "not momentum" in playbook.market_read
    assert "decompose" in playbook.expression_to_investigate
    assert "listed strikes" in playbook.expression_to_investigate


def test_natural_benchmark_has_plain_english_label() -> None:
    assert benchmark_label("pit_asset_tenor_level_mean") == (
        "expanding prior mean for this market and tenor"
    )
