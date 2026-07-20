from copy import deepcopy

import numpy as np
import pandas as pd

from energy_rv.config import load_config
from energy_rv.signals import (
    RollingFactorModel,
    build_feature_events,
    build_markouts,
    summarize_markouts,
)


def _features() -> pd.DataFrame:
    generator = np.random.default_rng(7)
    dates = pd.date_range("2020-01-01", periods=90, freq="W-WED")
    common = generator.normal(0, 0.01, len(dates)).cumsum()
    return pd.DataFrame(
        {
            "analysis_date": dates,
            "LO_atm_iv_30": 0.35 + common + generator.normal(0, 0.004, len(dates)),
            "ON_atm_iv_30": 0.55 + 1.4 * common + generator.normal(0, 0.006, len(dates)),
            "LO_downside_skew_30": 0.04 + generator.normal(0, 0.004, len(dates)),
            "ON_downside_skew_30": 0.08 + generator.normal(0, 0.006, len(dates)),
            "LO_quality_30": 0.9,
            "ON_quality_30": 0.9,
        }
    )


def test_future_observation_cannot_change_past_score() -> None:
    config = load_config()
    config.raw["signals"]["min_training_observations"] = 24
    config.raw["signals"]["training_observations"] = 36
    original = _features()
    changed = deepcopy(original)
    changed.loc[changed.index[-1], "LO_atm_iv_30"] += 5.0
    first = RollingFactorModel(config).fit_predict(original)
    second = RollingFactorModel(config).fit_predict(changed)
    cutoff = original.iloc[-2]["analysis_date"]
    first_past = first[first["analysis_date"].le(cutoff)].reset_index(drop=True)
    second_past = second[second["analysis_date"].le(cutoff)].reset_index(drop=True)
    pd.testing.assert_frame_equal(first_past, second_past)


def test_anomaly_receives_large_score() -> None:
    config = load_config()
    config.raw["signals"]["min_training_observations"] = 24
    config.raw["signals"]["training_observations"] = 36
    frame = _features()
    frame.loc[frame.index[-1], "LO_downside_skew_30"] += 0.15
    signals = RollingFactorModel(config).fit_predict(frame)
    row = signals[
        (signals["analysis_date"] == frame.iloc[-1]["analysis_date"])
        & (signals["feature"] == "LO_downside_skew_30")
    ].iloc[0]
    assert abs(row["score"]) > 3.0


def test_persistent_signal_is_declustered() -> None:
    dates = pd.date_range("2025-01-01", periods=8, freq="W-WED")
    signals = pd.DataFrame(
        {
            "analysis_date": dates,
            "feature": "LO_atm_iv_60",
            "asset": "LO",
            "metric": "atm_iv",
            "tenor_dte": 60,
            "score": [3.0, 2.8, 2.4, 0.2, 3.1, 2.7, 0.1, 0.0],
            "observed": np.linspace(0.4, 0.3, len(dates)),
            "quality_score": 0.9,
        }
    )
    events = build_feature_events(
        signals,
        [1, 2, 4],
        event_threshold_z=2.0,
        reset_threshold_z=0.5,
    )
    markouts = build_markouts(signals, events, [1, 2, 4])

    assert events["event_date"].tolist() == [dates[0], dates[4]]
    assert markouts[["event_id", "event_date"]].drop_duplicates()["event_date"].tolist() == [
        dates[0],
        dates[4],
    ]


def test_feature_event_selection_does_not_require_a_future_observation() -> None:
    dates = pd.date_range("2025-01-01", periods=5, freq="W-WED")
    signals = pd.DataFrame(
        {
            "analysis_date": dates,
            "feature": "LO_atm_iv_60",
            "asset": "LO",
            "metric": "atm_iv",
            "tenor_dte": 60,
            "score": [0.0, 2.5, 0.1, 0.0, -2.7],
            "observed": [0.30, 0.35, 0.32, 0.31, 0.25],
            "quality_score": 0.9,
        }
    )

    events = build_feature_events(signals, [1, 2], 2.0, 0.5)
    markouts = build_markouts(signals, events, [1, 2])

    assert events["event_date"].tolist() == [dates[1], dates[4]]
    assert events.iloc[-1]["event_id"] not in set(markouts["event_id"])
    assert markouts["event_date"].nunique() == 1


def test_past_feature_events_are_invariant_to_later_signal_values() -> None:
    dates = pd.date_range("2025-01-01", periods=8, freq="W-WED")
    signals = pd.DataFrame(
        {
            "analysis_date": dates,
            "feature": "ON_butterfly_30",
            "asset": "ON",
            "metric": "butterfly",
            "tenor_dte": 30,
            "score": [2.3, 1.8, 0.2, 0.0, 2.4, 1.2, 0.1, 0.0],
            "observed": np.linspace(0.02, 0.01, len(dates)),
            "quality_score": 0.8,
        }
    )
    changed = signals.copy()
    changed.loc[changed["analysis_date"].gt(dates[4]), ["score", "observed"]] = [9.0, 1.0]

    original_events = build_feature_events(signals, [1, 2, 4], 2.0, 0.5)
    changed_events = build_feature_events(changed, [1, 2, 4], 2.0, 0.5)
    cutoff = dates[4]

    pd.testing.assert_frame_equal(
        original_events[original_events["event_date"].le(cutoff)].reset_index(drop=True),
        changed_events[changed_events["event_date"].le(cutoff)].reset_index(drop=True),
    )


def test_markout_schema_uses_diagnostic_not_trade_semantics() -> None:
    dates = pd.date_range("2025-01-01", periods=3, freq="W-WED")
    signals = pd.DataFrame(
        {
            "analysis_date": dates,
            "feature": "LO_downside_skew_30",
            "asset": "LO",
            "metric": "downside_skew",
            "tenor_dte": 30,
            "score": [2.2, 0.4, 0.1],
            "observed": [0.08, 0.07, 0.06],
            "quality_score": 0.9,
        }
    )
    events = build_feature_events(signals, [1, 2], 2.0, 0.5)
    markouts = build_markouts(signals, events, [1, 2])
    summary = summarize_markouts(markouts)

    assert {
        "event_date",
        "future_observation_date",
        "event_value",
        "future_observation_value",
        "future_observation_score",
        "direction_consistent",
    }.issubset(markouts.columns)
    assert {
        "entry_value",
        "exit_value",
        "exit_date",
        "score_at_exit",
        "favorable",
    }.isdisjoint(markouts.columns)
    assert "direction_response_rate" in summary
    assert "hit_rate" not in summary
    assert "linearized_move_per_1000_vega" not in summary
