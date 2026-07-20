import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import energy_rv.trades as trades_module
from energy_rv.config import MonitorConfig, Paths, load_config
from energy_rv.trades import (
    CandidateFeasibilityAuditEngine,
    TradeCardEngine,
    _assessment_status,
    _json_dump,
    _quote_snapshot,
    _research_hypothesis,
    _risk_not_evaluated,
    choose_benchmark,
    select_structure,
    settlement_signal_available_at,
)

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_feasibility_audit_has_no_entry_exit_performance_path() -> None:
    assert not hasattr(CandidateFeasibilityAuditEngine, "_exit_for_event")
    assert not hasattr(CandidateFeasibilityAuditEngine, "_exit_pnl")
    assert not hasattr(CandidateFeasibilityAuditEngine, "_futures_hedge_pnl")


def test_candidate_assessment_is_not_an_order_or_strategy_backtest() -> None:
    assert _assessment_status([]) == "REVIEW_CANDIDATE"
    assert _assessment_status(["quote too wide"]) == "NO_TRADE"

    hypothesis = _research_hypothesis("LO_downside_skew_60", -2.4)
    assert "Investigate" in hypothesis
    assert "only if" in hypothesis
    assert "long-feature" in hypothesis


def test_blocked_card_risk_is_not_reported_as_zero() -> None:
    risk = _risk_not_evaluated("timing gate failed")

    assert risk["evaluation_status"] == "NOT_EVALUATED"
    assert risk["net_greeks"] == "NOT_EVALUATED"
    assert risk["costs"] == "NOT_EVALUATED"
    assert risk["scenario_value_changes"] == "NOT_EVALUATED"


def test_trade_payloads_are_strict_json(tmp_path) -> None:
    path = tmp_path / "strict.json"
    _json_dump({"ratio": np.nan, "score": np.float64(1.5)}, path)

    raw = path.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert json.loads(raw) == {"ratio": None, "score": 1.5}


def test_quote_snapshot_is_strictly_post_signal_and_inside_window() -> None:
    timestamps = pd.to_datetime(
        [
            "2026-07-15T18:19:00Z",
            "2026-07-15T18:20:00Z",
            "2026-07-15T18:25:00Z",
            "2026-07-15T18:31:00Z",
        ]
    )
    quotes = pd.DataFrame(
        {
            "symbol": ["LOU6 C8000"] * 4,
            "bid_px_00": [1.0, 1.1, 1.2, 1.3],
            "ask_px_00": [1.2, 1.3, 1.4, 1.5],
            "bid_sz_00": [10.0] * 4,
            "ask_sz_00": [10.0] * 4,
        },
        index=timestamps,
    )
    quotes.index.name = "snapshot_time"

    selected = _quote_snapshot(
        quotes,
        pd.Timestamp("2026-07-15T18:30:00Z"),
        pd.Timestamp("2026-07-15T18:20:00Z"),
    )

    assert selected["snapshot_time"].tolist() == [pd.Timestamp("2026-07-15T18:25:00Z")]
    assert selected.iloc[0]["bid_px_00"] == 1.2


def test_quote_snapshot_rejects_signal_at_window_end() -> None:
    quotes = pd.DataFrame(
        {
            "symbol": ["LOU6 C8000"],
            "bid_px_00": [1.0],
            "ask_px_00": [1.2],
            "bid_sz_00": [10.0],
            "ask_sz_00": [10.0],
        },
        index=pd.to_datetime(["2026-07-15T18:30:00Z"]),
    )
    quotes.index.name = "snapshot_time"

    assert _quote_snapshot(
        quotes,
        pd.Timestamp("2026-07-15T18:30:00Z"),
        pd.Timestamp("2026-07-15T18:30:00Z"),
    ).empty


def test_benchmark_uses_only_history_up_to_as_of() -> None:
    dates = pd.date_range("2024-01-03", periods=60, freq="W-WED")
    base = np.linspace(0.2, 0.5, len(dates)) + 0.01 * np.sin(np.arange(len(dates)))
    frame = pd.DataFrame(
        {
            "analysis_date": dates,
            "LO_atm_iv_30": base,
            "ON_atm_iv_30": 2.0 * base,
            "LO_atm_iv_60": -base,
        }
    )
    as_of = dates[45]
    first = choose_benchmark("LO_atm_iv_30", frame, as_of, 36)
    frame.loc[46:, "ON_atm_iv_30"] = np.random.default_rng(1).normal(size=len(frame) - 46)
    second = choose_benchmark("LO_atm_iv_30", frame, as_of, 36)
    assert first == second


def test_missing_bbo_cannot_download_when_requests_are_disabled(tmp_path, monkeypatch) -> None:
    default = load_config()
    raw = deepcopy(default.raw)
    raw["data"]["allow_databento_requests"] = False
    config = MonitorConfig(raw=raw, paths=Paths.from_root(tmp_path))
    monkeypatch.setenv("DATABENTO_API_KEY", "must-not-be-used")

    with pytest.raises(RuntimeError, match="refusing to download"):
        TradeCardEngine(config)._download_bbo("2026-07-15", ["LOQ6 C7000"])


def test_settlement_signal_availability_uses_actual_receive_time(tmp_path) -> None:
    default = load_config()
    config = MonitorConfig(raw=deepcopy(default.raw), paths=Paths.from_root(tmp_path))
    for kind, received in (
        ("options", "2026-07-15T23:08:00Z"),
        ("underlyings", "2026-07-15T22:45:00Z"),
    ):
        path = tmp_path / "data" / "raw" / "statistics" / kind / "2026-07-15.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "stat_type": [3],
                "ts_ref": [pd.Timestamp("2026-07-15", tz="UTC")],
                "ts_recv": [pd.Timestamp(received)],
            }
        ).to_parquet(path, index=False)

    assert settlement_signal_available_at(config, "2026-07-15") == pd.Timestamp(
        "2026-07-15T23:08:00Z"
    )


def test_downside_skew_structure_matches_put25_minus_atm_definition() -> None:
    expiration = pd.Timestamp("2026-09-01", tz="UTC")
    common = {
        "asset": "LO",
        "expiration": expiration,
        "activation": pd.Timestamp("2025-01-01", tz="UTC"),
        "snapshot_date": pd.Timestamp("2026-07-01"),
        "dte": 45.0,
        "futures_price": 100.0,
        "time_years": 45 / 365,
        "rate": 0.04,
        "implied_vol": 0.30,
        "settlement": 5.0,
        "underlying": "CLU6",
        "unit_of_measure_qty": 1_000.0,
        "currency": "USD",
        "cfi": "OCAFPS",
        "min_price_increment": 0.01,
        "min_price_increment_amount": 0.1,
    }
    chain = pd.DataFrame(
        [
            {
                **common,
                "instrument_id": 1,
                "raw_symbol": "LOU6 P9000",
                "instrument_class": "P",
                "cfi": "OPAFPS",
                "strike_price": 90.0,
                "venue_delta": -0.25,
            },
            {
                **common,
                "instrument_id": 2,
                "raw_symbol": "LOU6 P10000",
                "instrument_class": "P",
                "cfi": "OPAFPS",
                "strike_price": 100.0,
                "venue_delta": -0.50,
            },
            {
                **common,
                "instrument_id": 3,
                "raw_symbol": "LOU6 C10000",
                "instrument_class": "C",
                "strike_price": 100.0,
                "venue_delta": 0.50,
            },
            {
                **common,
                "instrument_id": 4,
                "raw_symbol": "LOU6 C11000",
                "instrument_class": "C",
                "strike_price": 110.0,
                "venue_delta": 0.25,
            },
        ]
    )

    legs = select_structure(chain, "LO_downside_skew_30")
    coefficients = {leg["raw_symbol"]: leg["unit_coefficient"] for leg in legs}

    assert coefficients == {
        "LOU6 P9000": 2,
        "LOU6 C10000": -1,
        "LOU6 P10000": -1,
    }

    fly_legs = select_structure(chain, "LO_butterfly_30")
    fly_coefficients = {
        leg["raw_symbol"]: (
            leg["unit_coefficient"], leg["feature_definition_coefficient"]
        )
        for leg in fly_legs
    }
    assert fly_coefficients == {
        "LOU6 P9000": (1, 0.5),
        "LOU6 C11000": (1, 0.5),
        "LOU6 P10000": (-1, -0.5),
        "LOU6 C10000": (-1, -0.5),
    }
    assert all(leg["listed_package_feature_units"] == 2.0 for leg in fly_legs)


def test_deep_tail_share_maps_numerator_body_and_bounded_risk_cap() -> None:
    expiration = pd.Timestamp("2026-10-15", tz="UTC")
    common = {
        "asset": "LO",
        "expiration": expiration,
        "activation": pd.Timestamp("2025-01-01", tz="UTC"),
        "snapshot_date": pd.Timestamp("2026-07-01"),
        "dte": 90.0,
        "futures_price": 100.0,
        "time_years": 90 / 365,
        "rate": 0.04,
        "implied_vol": 0.30,
        "settlement": 2.0,
        "underlying": "CLV6",
        "unit_of_measure_qty": 1_000.0,
        "currency": "USD",
        "min_price_increment": 0.01,
        "min_price_increment_amount": 10.0,
    }
    chain = pd.DataFrame(
        [
            {
                **common,
                "instrument_id": 1,
                "raw_symbol": "LOV6 P8000",
                "instrument_class": "P",
                "strike_price": 80.0,
                "cfi": "OPAFPS",
            },
            {
                **common,
                "instrument_id": 2,
                "raw_symbol": "LOV6 P10000",
                "instrument_class": "P",
                "strike_price": 100.0,
                "cfi": "OPAFPS",
            },
            {
                **common,
                "instrument_id": 3,
                "raw_symbol": "LOV6 C10000",
                "instrument_class": "C",
                "strike_price": 100.0,
                "cfi": "OCAFPS",
            },
            {
                **common,
                "instrument_id": 4,
                "raw_symbol": "LOV6 C12500",
                "instrument_class": "C",
                "strike_price": 125.0,
                "cfi": "OCAFPS",
            },
        ]
    )

    legs = select_structure(chain, "LO_deep_tail_80_share_repricing_90")
    coefficients = {leg["raw_symbol"]: leg["unit_coefficient"] for leg in legs}
    components = {leg["raw_symbol"]: leg["structure_component"] for leg in legs}

    assert coefficients == {
        "LOV6 P8000": 2,
        "LOV6 P10000": -1,
        "LOV6 C10000": -1,
        "LOV6 C12500": 1,
    }
    assert components["LOV6 P8000"] == "tail_numerator_proxy"
    assert components["LOV6 P10000"] == "total_strip_body_proxy"
    assert components["LOV6 C12500"] == "upside_risk_cap"
    assert all(
        leg["replication_status"] == "BOUNDED_LISTED_PROXY_NOT_EXACT_STRIP_REPLICATION"
        for leg in legs
    )


def test_illustrative_limits_can_reach_review_without_becoming_desk_authority(tmp_path) -> None:
    default = load_config()
    config = MonitorConfig(raw=deepcopy(default.raw), paths=Paths.from_root(tmp_path))
    engine = TradeCardEngine(config)
    risk = {
        "costs": {"estimated_total_cost_usd": 100.0},
        "futures_hedges": [{"underlying": "CLV6", "residual_delta_contracts": 0.1}],
        "net_greeks_by_asset": {
            "LO": {"vega": 100.0, "theta": 10.0, "vanna": 2.0, "volga": 1.0}
        },
        "normalized_risk_by_asset": {"LO": {"gamma_1pct_futures_contracts": 1.0}},
        "static_expiry_payoff": [{"static_max_loss_usd": 1_000.0}],
    }
    scenarios = [
        {
            "candidate_value_change_usd_after_quote_touch": -100.0,
            "candidate_value_change_usd_after_estimated_costs": -200.0,
        }
    ]

    limits = engine._evaluate_candidate_limits(risk, scenarios)

    assert limits["all_pass"] is True
    assert limits["desk_approved"] is False
    assert limits["authority"] == "WORK_SAMPLE_ONLY_NOT_DESK_APPROVED"

    risk["relative_fly_cost_breakeven"] = {
        "approximate_breakeven_relative_fly_vol_points": 1.5
    }
    cost_recovery = engine._evaluate_relative_fly_cost_recovery(
        risk,
        [
            {
                "scenario": "fly_rv_thesis_relative_2vol_min_norm",
                "candidate_value_change_usd_after_estimated_costs": 50.0,
            }
        ],
    )
    assert cost_recovery["status"] == "PASS"


def test_persisted_worked_case_is_chronology_safe_and_not_outcome_selected() -> None:
    payload = json.loads(
        (ROOT / "outputs" / "historical_worked_case.json").read_text(encoding="utf-8")
    )

    assert payload["assessment_status"] == "REVIEW_CANDIDATE"
    assert payload["first_failed_gate"] == "NONE"
    assert payload["selection"]["uses_future_return_markout_or_realized_performance"] is False
    assert payload["distribution_scope"] == (
        "DERIVED_AGGREGATES_WITHOUT_ROW_LEVEL_MARKET_DATA"
    )
    assert payload["data_boundary"]["row_level_market_data_included"] is False
    assert pd.Timestamp(payload["chronology"]["signal_date"]) < pd.Timestamp(
        payload["chronology"]["quote_review_date"]
    )
    assert payload["chronology"]["chronology_check"] == "PASS_IN_LOCAL_LICENSED_AUDIT"
    assert payload["structure"]["strike_selection_information_set"] == "SIGNAL_DATE_ONLY"
    scenario_names = {
        row["scenario"] for row in payload["risk"]["scenario_value_changes"]
    }
    assert {
        "fly_rv_thesis_relative_1vol_min_norm",
        "fly_rv_thesis_relative_2vol_min_norm",
        "fly_rv_adverse_relative_1vol_min_norm",
    } <= scenario_names
    listed_legs = payload["structure"]["listed_legs"]
    assert payload["structure"]["listed_package_normal_butterfly_feature_units"] == 2.0
    assert all(
        leg["unit_coefficient"]
        == pytest.approx(2.0 * leg["feature_definition_coefficient"])
        for leg in listed_legs
    )
    shape_rows = [
        row
        for row in payload["risk"]["scenario_value_changes"]
        if row.get("scenario_family") == "RELATIVE_BUTTERFLY_SHAPE"
    ]
    for row in shape_rows:
        residual_move = row["relative_fly_move_vol_points"]
        beta = row["target_on_benchmark_beta"]
        assert row["target_fly_move_vol_points"] == pytest.approx(
            residual_move / (1.0 + beta**2), abs=1e-6
        )
        assert row["benchmark_fly_move_vol_points"] == pytest.approx(
            -beta * residual_move / (1.0 + beta**2), abs=1e-6
        )
        shifts = {shift["leg_id"]: shift for shift in row["generic_leg_iv_shifts"]}
        for role, move_field in (
            ("target", "target_fly_move_vol_points"),
            ("benchmark", "benchmark_fly_move_vol_points"),
        ):
            role_legs = [leg for leg in listed_legs if leg["role"] == role]
            reconstructed_decimal = sum(
                leg["feature_definition_coefficient"]
                * shifts[leg["leg_id"]]["implied_vol_shift_decimal"]
                for leg in role_legs
            )
            assert reconstructed_decimal == pytest.approx(
                row[move_field] / 100.0, abs=1e-8
            )
            weight_norm_squared = sum(
                leg["feature_definition_coefficient"] ** 2 for leg in role_legs
            )
            for leg in role_legs:
                expected_minimum_norm_shift = (
                    row[move_field]
                    / 100.0
                    * leg["feature_definition_coefficient"]
                    / weight_norm_squared
                )
                assert shifts[leg["leg_id"]][
                    "implied_vol_shift_decimal"
                ] == pytest.approx(expected_minimum_norm_shift, abs=1e-8)
        reconstructed_residual = row["target_fly_move_vol_points"] - (
            row["target_on_benchmark_beta"]
            * row["benchmark_fly_move_vol_points"]
        )
        assert reconstructed_residual == pytest.approx(
            row["relative_fly_move_vol_points"], abs=1e-6
        )
        assert row["reconstructed_relative_fly_move_vol_points"] == pytest.approx(
            row["relative_fly_move_vol_points"]
        )
    assert payload["risk"]["relative_fly_cost_breakeven"][
        "approximate_breakeven_relative_fly_vol_points"
    ] > 0
    assert next(
        gate
        for gate in payload["gate_assessment"]
        if gate["gate"] == "illustrative_static_payoff_cap"
    )["status"] == "PASS"
    assert next(
        gate
        for gate in payload["gate_assessment"]
        if gate["gate"] == "illustrative_thesis_cost_recovery"
    )["status"] == "PASS"
    assert payload["risk"]["limits"]["expected_risk_reward"]["status"] == "NOT_EVALUATED"
    assert "expected-move distribution" in payload["next_action"]


def test_current_ml_cards_fail_at_coverage_before_freshness_and_execution() -> None:
    cards = json.loads((ROOT / "outputs" / "trade_cards.json").read_text(encoding="utf-8"))

    for card in cards:
        gates = {row["gate"]: row["status"] for row in card["gate_assessment"]}
        assert card["first_failed_gate"] == "measurement_coverage_sensitivity"
        assert gates["measurement_coverage_sensitivity"] == "FAIL"
        assert gates["forecast_freshness"] == "NOT_EVALUATED"
        assert gates["listed_contract_mapping"] == "NOT_EVALUATED"


def _synthetic_audit_config(tmp_path, *, max_cost: float | None) -> MonitorConfig:
    raw = deepcopy(load_config().raw)
    raw["candidate_assessment"]["candidate_risk_limits"] = {
        "max_bid_ask_width_ticks": 20.0,
        "per_contract_fee_usd": 1.0,
        "max_abs_residual_delta_contracts": 0.5,
        "max_abs_net_greeks_by_asset": {
            "LO": {name: 100.0 for name in ("gamma", "vega", "theta", "vanna", "volga")}
        },
        "max_scenario_loss_usd": 100.0,
    }
    if max_cost is not None:
        raw["candidate_assessment"]["candidate_risk_limits"]["max_total_cost_usd"] = max_cost
    return MonitorConfig(raw=raw, paths=Paths.from_root(tmp_path))


def _write_synthetic_audit_inputs(config: MonitorConfig) -> None:
    processed = config.paths.processed
    processed.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "event_id": "LO_atm_iv_30-001",
                "event_date": pd.Timestamp("2026-01-08"),
                "feature": "LO_atm_iv_30",
                "asset": "LO",
                "metric": "atm_iv",
                "tenor_dte": 30,
                "event_score": 2.5,
                "diagnostic_direction": -1,
                "event_value": 0.30,
                "quality_score": 1.0,
            }
        ]
    ).to_parquet(processed / "feature_events.parquet", index=False)
    pd.DataFrame(
        {"analysis_date": [pd.Timestamp("2026-01-08")], "LO_atm_iv_30": [0.30]}
    ).to_parquet(processed / "feature_matrix.parquet", index=False)
    pd.DataFrame({"analysis_date": pd.Series(dtype="datetime64[ns]")}).to_parquet(
        processed / "option_chain.parquet", index=False
    )
    pd.DataFrame(
        {
            "event_date": pd.Series(dtype="datetime64[ns]"),
            "future_observation_date": pd.Series(dtype="datetime64[ns]"),
            "feature": pd.Series(dtype=str),
            "horizon_observations": pd.Series(dtype=int),
            "markout_vol_points": pd.Series(dtype=float),
        }
    ).to_parquet(processed / "markouts.parquet", index=False)


def _patch_synthetic_audit(monkeypatch, scenario_value: float) -> None:
    leg = {"raw_symbol": "LOF6 C7000", "underlying": "CLF6", "asset": "LO"}
    monkeypatch.setattr(
        trades_module,
        "settlement_signal_available_at",
        lambda *_args: pd.Timestamp("2026-01-08T18:00:00Z"),
    )
    monkeypatch.setattr(
        trades_module,
        "choose_benchmark",
        lambda *_args: ("ON_atm_iv_30", 1.0, 0.8),
    )
    monkeypatch.setattr(trades_module, "select_structure", lambda *_args: [leg.copy()])
    monkeypatch.setattr(trades_module, "_contract_gate_reasons", lambda *_args: [])
    monkeypatch.setattr(
        CandidateFeasibilityAuditEngine,
        "_size_structures",
        lambda *_args: [leg.copy()],
    )
    monkeypatch.setattr(
        CandidateFeasibilityAuditEngine,
        "_download_bbo",
        lambda *_args: pd.DataFrame(),
    )
    monkeypatch.setattr(
        CandidateFeasibilityAuditEngine,
        "_attach_quotes_and_risk",
        lambda _self, legs, *_args: (
            [
                {
                    **value,
                    "quote_touch_price": 2.0,
                    "quote_snapshot_time": pd.Timestamp("2026-01-08T18:20:00Z"),
                }
                for value in legs
            ],
            [],
        ),
    )
    monkeypatch.setattr(
        CandidateFeasibilityAuditEngine,
        "_aggregate_risk",
        lambda *_args: {
            "evaluation_status": "PASS",
            "reason": "synthetic complete quote package",
            "costs": {"estimated_total_cost_usd": 5.0},
            "net_greeks": {
                name: 0.0 for name in ("delta", "gamma", "vega", "theta", "vanna", "volga")
            },
            "net_greeks_by_asset": {
                "LO": {name: 0.0 for name in ("delta", "gamma", "vega", "theta", "vanna", "volga")}
            },
            "futures_hedges": [{"asset": "LO", "residual_delta_contracts": 0.0}],
        },
    )
    monkeypatch.setattr(
        CandidateFeasibilityAuditEngine,
        "_scenarios",
        lambda *_args: [
            {
                "scenario": "synthetic",
                "candidate_value_change_usd_after_quote_touch": scenario_value,
            }
        ],
    )


@pytest.mark.parametrize(
    ("scenario_value", "expected_status", "expected_scenario_gate"),
    [(-99.0, "REVIEW_CANDIDATE", "PASS"), (-101.0, "NO_TRADE", "FAIL")],
)
def test_scenario_limit_is_a_hard_candidate_gate(
    tmp_path,
    monkeypatch,
    scenario_value: float,
    expected_status: str,
    expected_scenario_gate: str,
) -> None:
    config = _synthetic_audit_config(tmp_path, max_cost=10.0)
    _write_synthetic_audit_inputs(config)
    _patch_synthetic_audit(monkeypatch, scenario_value)

    CandidateFeasibilityAuditEngine(config).run(max_events=1)
    row = pd.read_parquet(config.paths.processed / "candidate_feasibility_audit.parquet").iloc[0]

    assert row["assessment_status"] == expected_status
    assert row["scenario_gate"] == expected_scenario_gate
    assert row["risk_evaluation"] == expected_scenario_gate


def test_missing_cost_authority_stops_greeks_and_scenarios(tmp_path, monkeypatch) -> None:
    config = _synthetic_audit_config(tmp_path, max_cost=None)
    _write_synthetic_audit_inputs(config)
    _patch_synthetic_audit(monkeypatch, -1.0)

    CandidateFeasibilityAuditEngine(config).run(max_events=1)
    row = pd.read_parquet(config.paths.processed / "candidate_feasibility_audit.parquet").iloc[0]

    assert row["assessment_status"] == "NO_TRADE"
    assert row["first_failed_gate"] == "fees_and_cost_limit"
    assert row["cost_gate"] == "FAIL"
    assert row["greek_gate"] == "NOT_EVALUATED"
    assert row["scenario_gate"] == "NOT_EVALUATED"
    assert row["risk_evaluation"] == "FAIL"
