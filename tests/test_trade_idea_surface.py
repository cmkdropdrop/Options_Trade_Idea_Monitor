from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_rv.trade_idea_surface import (
    build_current_surface_monitor,
    candidate_surface_state,
)


def _panel() -> pd.DataFrame:
    rows = []
    for day, date in enumerate(pd.bdate_range("2026-01-02", periods=20)):
        for asset in ("LO", "ON"):
            for tenor in (30, 60, 90):
                level = 0.30 + 0.001 * day + (0.05 if asset == "ON" else 0.0)
                rows.append(
                    {
                        "analysis_date": date,
                        "asset": asset,
                        "tenor_dte": tenor,
                        "atm_iv": level,
                        "downside_skew": 0.03 + 0.0002 * day,
                        "bf25": 0.01 + 0.0001 * day,
                        "put_wing": 0.02 + 0.0001 * day,
                        "atm_iv_30": level - 0.01,
                        "atm_iv_90": level + 0.01,
                        "quality_score": 0.95,
                    }
                )
    return pd.DataFrame(rows)


def test_surface_monitor_has_six_nodes_and_marks_zscores_as_context_only() -> None:
    monitor = build_current_surface_monitor(_panel())

    assert len(monitor["nodes"]) == 6
    assert monitor["as_of"] == "2026-01-29"
    assert all(
        measure["used_as_trade_selector"] is False
        for node in monitor["nodes"]
        for measure in node["measures"]
    )
    assert all(
        np.isfinite(measure["historical_percentile"])
        for node in monitor["nodes"]
        for measure in node["measures"]
    )


def test_calendar_state_uses_one_60d_display_node_and_90_minus_30_formula() -> None:
    monitor = build_current_surface_monitor(_panel())
    state = candidate_surface_state(
        monitor, asset="ON", tenor_dte=30, family="atm_calendar_30x90"
    )

    assert state["tenor_dte"] == 60
    assert state["value"] == pytest.approx(0.02)
    assert "90D ATM IV" in state["formula"]


def test_missing_surface_columns_fail_clearly() -> None:
    panel = _panel().drop(columns="put_wing")
    try:
        build_current_surface_monitor(panel)
    except ValueError as exc:
        assert "put_wing" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("missing surface column was accepted")
