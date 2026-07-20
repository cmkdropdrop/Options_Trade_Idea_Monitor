from __future__ import annotations

import codecs
import copy
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from energy_rv.trade_idea_report import (
    TRADE_IDEA_CSV_COLUMNS,
    build_classic_trade_ideas_csv_rows,
    write_classic_trade_ideas_csv,
)
from scripts.package_work_sample import INCLUDE_FILES

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_JSON = ROOT / "outputs" / "classic_trade_ideas.json"
PUBLIC_CSV = ROOT / "outputs" / "classic_trade_ideas.csv"

CORE_COLUMNS = (
    "rank",
    "universe_size",
    "candidate_id",
    "as_of",
    "asset",
    "tenor_bucket",
    "horizon_sessions",
    "trade_family",
    "trade_name",
    "side",
    "decision_status",
    "first_failed_gate",
    "evidence_status",
    "freshness_status",
    "surface_metric",
    "surface_observed_value",
    "surface_unit",
    "surface_state",
    "surface_quality_status",
    "feature_importance_score",
    "risk_reward_score",
    "overall_score",
    "feature_evidence_badge",
    "feature_activation_percentile",
    "feature_agreement",
    "supporting_importance_share",
    "opposing_importance_share",
    "surface_importance_share",
    "context_importance_share",
    "risk_reward_point_score",
    "risk_reward_interval_low",
    "risk_reward_interval_high",
    "risk_reward_observations",
    "reward_component",
    "risk_component",
    "reward_to_risk_ratio",
    "positive_outcome_rate",
    "average_gain_when_positive",
    "average_loss_when_negative",
    "mean_net_markout",
    "p10_net_markout",
    "median_net_markout",
    "p90_net_markout",
    "risk_reward_unit",
    "gross_forecast",
    "estimated_cost",
    "net_edge",
    "net_interval_low",
    "net_interval_high",
    "directional_probability",
    "surface_only_forecast",
    "model_uplift",
    "forecast_unit",
    "development_status",
    "development_uplift",
    "holdout_status",
    "holdout_uplift",
    "trader_question",
    "next_action",
    "classic_legs_json",
    "feature_effects_json",
    "gates_json",
)

NUMERIC_COLUMNS = (
    "rank",
    "universe_size",
    "horizon_sessions",
    "surface_observed_value",
    "feature_importance_score",
    "risk_reward_score",
    "overall_score",
    "feature_activation_percentile",
    "feature_agreement",
    "supporting_importance_share",
    "opposing_importance_share",
    "surface_importance_share",
    "context_importance_share",
    "risk_reward_point_score",
    "risk_reward_interval_low",
    "risk_reward_interval_high",
    "risk_reward_observations",
    "reward_component",
    "risk_component",
    "reward_to_risk_ratio",
    "positive_outcome_rate",
    "average_gain_when_positive",
    "average_loss_when_negative",
    "mean_net_markout",
    "p10_net_markout",
    "median_net_markout",
    "p90_net_markout",
    "gross_forecast",
    "estimated_cost",
    "net_edge",
    "net_interval_low",
    "net_interval_high",
    "directional_probability",
    "surface_only_forecast",
    "model_uplift",
    "development_full_model_edge",
    "development_surface_only_edge",
    "development_uplift",
    "holdout_full_model_edge",
    "holdout_surface_only_edge",
    "holdout_uplift",
    "freshness_business_day_lag",
)

DIRECT_TEXT_COLUMNS = tuple(
    column
    for column in TRADE_IDEA_CSV_COLUMNS
    if column not in NUMERIC_COLUMNS
    and column
    not in {
        "classic_legs_json",
        "feature_effects_json",
        "interaction_json",
        "gates_json",
    }
)

ABSOLUTE_LOCAL_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|/(?:Users|home|var|tmp)/)")
LISTED_CONTRACT_ROW = re.compile(r"\b(?:LO|ON)[FGHJKMNQUVXZ]\d\s+[CP]\d+\b")
PROHIBITED_COLUMNS = {
    "instrument_id",
    "raw_symbol",
    "symbol",
    "contract_id",
    "strike",
    "strike_price",
    "bid",
    "ask",
    "mid",
    "quote_touch_price",
    "displayed_touch_size",
    "quote_snapshot_time",
    "underlying_bid",
    "underlying_ask",
    "underlying_mid",
    "underlying_quote_snapshot_time",
    "signal_available_at",
    "quote_window_start",
    "quote_window_end",
}


def _payload() -> dict[str, Any]:
    return json.loads(PUBLIC_JSON.read_text(encoding="utf-8"))


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _keys(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or ()), rows


def test_csv_projection_is_one_public_row_per_candidate_in_deterministic_rank_order() -> None:
    payload = _payload()
    shuffled = copy.deepcopy(payload)
    shuffled["candidates"] = list(reversed(shuffled["candidates"]))

    rows = build_classic_trade_ideas_csv_rows(shuffled)
    expected = sorted(
        payload["candidates"],
        key=lambda candidate: (
            candidate["market"]["horizon_sessions"],
            candidate["ranking"]["rank"],
            candidate["candidate_id"],
        ),
    )

    assert len(rows) == len(expected) == 26
    assert [tuple(row) for row in rows] == [TRADE_IDEA_CSV_COLUMNS] * len(rows)
    core_positions = [TRADE_IDEA_CSV_COLUMNS.index(column) for column in CORE_COLUMNS]
    assert core_positions == sorted(core_positions)
    assert [row["candidate_id"] for row in rows] == [
        candidate["candidate_id"] for candidate in expected
    ]
    assert [int(row["rank"]) for row in rows] == list(range(1, len(rows) + 1))

    for row, candidate in zip(rows, expected, strict=True):
        ranking = candidate["ranking"]
        feature = ranking["feature_importance"]
        risk_reward = ranking["risk_reward"]
        forecast = candidate["forecast_after_cost"]
        validation = candidate["model_validation"]

        assert row["asset"] == candidate["market"]["asset"]
        assert row["trade_family"] == candidate["trade"]["family"]
        assert row["trade_name"] == candidate["trade"]["display_name"]
        assert row["side"] == candidate["trade"]["side"]
        assert row["decision_status"] == candidate["decision_status"]
        assert row["surface_observed_value"] == pytest.approx(
            candidate["current_surface"]["observed_value"]
        )
        assert row["feature_importance_score"] == pytest.approx(
            ranking["feature_importance_score"]
        )
        assert row["risk_reward_score"] == pytest.approx(ranking["risk_reward_score"])
        assert row["overall_score"] == pytest.approx(ranking["overall_score"])
        assert row["feature_evidence_badge"] == feature["evidence_badge"]
        assert row["risk_reward_observations"] == risk_reward["observations"]
        assert row["net_edge"] == pytest.approx(forecast["net_edge"])
        assert row["development_uplift"] == pytest.approx(
            validation["development"]["uplift"]
        )
        assert row["holdout_uplift"] == pytest.approx(validation["holdout"]["uplift"])


def test_nested_candidate_details_are_compact_canonical_json_and_round_trip() -> None:
    payload = _payload()
    candidates = {
        candidate["candidate_id"]: candidate for candidate in payload["candidates"]
    }

    for row in build_classic_trade_ideas_csv_rows(payload):
        candidate = candidates[row["candidate_id"]]
        details = {
            "classic_legs_json": candidate["trade"]["classic_legs"],
            "feature_effects_json": candidate["why_model_thinks"]["local_effects"],
            "interaction_json": candidate["why_model_thinks"]["predeclared_interaction"],
            "gates_json": candidate["gates"],
        }
        for column, expected in details.items():
            value = row[column]
            assert value == _canonical_json(expected)
            assert json.loads(value) == expected
            assert "\n" not in value


def test_writer_emits_excel_compatible_bom_crlf_and_current_public_artifact(
    tmp_path: Path,
) -> None:
    payload = _payload()
    target = tmp_path / "classic_trade_ideas.csv"

    written = write_classic_trade_ideas_csv(payload, target)

    assert written == target
    raw = target.read_bytes()
    assert raw.startswith(codecs.BOM_UTF8)
    body = raw[len(codecs.BOM_UTF8) :]
    assert b"\r\n" in body
    assert b"\n" not in body.replace(b"\r\n", b"")
    assert b"\r" not in body.replace(b"\r\n", b"")

    header, rows = _read_csv(target)
    assert header == list(TRADE_IDEA_CSV_COLUMNS)
    assert len(rows) == len(payload["candidates"])
    assert [row["candidate_id"] for row in rows] == [
        candidate["candidate_id"] for candidate in payload["candidates"]
    ]

    public_header, public_rows = _read_csv(PUBLIC_CSV)
    assert public_header == list(TRADE_IDEA_CSV_COLUMNS)
    assert len(public_rows) == len(payload["candidates"])
    assert [row["candidate_id"] for row in public_rows] == [
        candidate["candidate_id"] for candidate in payload["candidates"]
    ]


def test_reviewer_csv_is_explicitly_allowlisted_for_the_public_package() -> None:
    assert "outputs/classic_trade_ideas.csv" in INCLUDE_FILES


def test_csv_is_finite_license_safe_and_contains_no_spreadsheet_formulas() -> None:
    header, rows = _read_csv(PUBLIC_CSV)

    assert PROHIBITED_COLUMNS.isdisjoint(header)
    assert rows
    for row in rows:
        assert all(value != "" for value in row.values())
        for column in NUMERIC_COLUMNS:
            assert math.isfinite(float(row[column])), (row["candidate_id"], column)
        for column in DIRECT_TEXT_COLUMNS:
            value = row[column]
            assert not value.startswith(("=", "+", "-", "@")), (
                row["candidate_id"],
                column,
            )
        for value in row.values():
            assert not ABSOLUTE_LOCAL_PATH.search(value)
            assert not LISTED_CONTRACT_ROW.search(value)

        for column in (
            "classic_legs_json",
            "feature_effects_json",
            "interaction_json",
            "gates_json",
        ):
            detail = json.loads(
                row[column],
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
            )
            assert PROHIBITED_COLUMNS.isdisjoint(_keys(detail))

        assert 0.0 <= float(row["feature_importance_score"]) <= 100.0
        assert 0.0 <= float(row["risk_reward_score"]) <= 100.0
        assert 0.0 <= float(row["overall_score"]) <= 100.0
        assert 0.0 <= float(row["feature_activation_percentile"]) <= 1.0
        assert 0.0 <= float(row["feature_agreement"]) <= 1.0
        assert 0.0 <= float(row["positive_outcome_rate"]) <= 1.0
        assert 0.0 <= float(row["directional_probability"]) <= 1.0


def test_text_cells_are_escaped_against_spreadsheet_formula_injection(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["candidates"] = [copy.deepcopy(payload["candidates"][0])]
    candidate = payload["candidates"][0]
    candidate["ranking"]["rank"] = 1
    candidate["ranking"]["universe_size"] = 1
    candidate["candidate_id"] = "=2+5"
    candidate["market"]["asset"] = "+cmd|' /C calc'!A0"
    candidate["trade"]["display_name"] = "-danger"
    candidate["trade"]["trader_question"] = "@SUM(1,1)"
    candidate["next_action"] = '=HYPERLINK("https://example.invalid")'

    row = build_classic_trade_ideas_csv_rows(payload)[0]

    assert row["candidate_id"] == "'=2+5"
    assert row["asset"] == "'+cmd|' /C calc'!A0"
    assert row["trade_name"] == "'-danger"
    assert row["trader_question"] == "'@SUM(1,1)"
    assert row["next_action"] == "'=HYPERLINK(\"https://example.invalid\")"

    target = write_classic_trade_ideas_csv(payload, tmp_path / "safe.csv")
    _, written_rows = _read_csv(target)
    for column in (
        "candidate_id",
        "asset",
        "trade_name",
        "trader_question",
        "next_action",
    ):
        assert written_rows[0][column] == row[column]
