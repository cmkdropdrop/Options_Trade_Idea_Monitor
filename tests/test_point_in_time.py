import pandas as pd

from energy_rv.data import active_definitions


def test_later_activated_strike_is_not_visible() -> None:
    definitions = pd.DataFrame(
        {
            "raw_symbol": ["LOZ6 C7000", "LOZ6 C7100"],
            "activation": pd.to_datetime(["2025-01-01T00:00Z", "2025-02-10T12:00Z"]),
            "expiration": pd.to_datetime(["2025-04-01T18:30Z", "2025-04-01T18:30Z"]),
        }
    )
    visible = active_definitions(definitions, pd.Timestamp("2025-02-05"), min_dte=1, max_dte=120)
    assert visible["raw_symbol"].tolist() == ["LOZ6 C7000"]


def test_expired_contract_is_not_visible() -> None:
    definitions = pd.DataFrame(
        {
            "raw_symbol": ["ONF5 P3000"],
            "activation": pd.to_datetime(["2024-01-01T00:00Z"]),
            "expiration": pd.to_datetime(["2025-01-20T18:30Z"]),
        }
    )
    visible = active_definitions(definitions, pd.Timestamp("2025-01-21"), min_dte=0, max_dte=120)
    assert visible.empty


def test_definition_first_seen_in_later_snapshot_is_not_backfilled() -> None:
    definitions = pd.DataFrame(
        {
            "raw_symbol": ["ONK5 C5800"],
            "snapshot_date": ["2025-03-03"],
            "ts_recv": pd.to_datetime(["2025-03-03T00:00Z"]),
            "activation": pd.to_datetime(["2024-12-01T00:00Z"]),
            "expiration": pd.to_datetime(["2025-04-25T18:30Z"]),
        }
    )

    visible = active_definitions(definitions, pd.Timestamp("2025-02-26"), min_dte=1, max_dte=120)

    assert visible.empty


def test_latest_definition_version_available_at_cutoff_is_used() -> None:
    definitions = pd.DataFrame(
        {
            "raw_symbol": ["LOJ5 P6000", "LOJ5 P6000"],
            "snapshot_date": ["2025-01-01", "2025-03-01"],
            "ts_recv": pd.to_datetime(["2025-01-01T00:00Z", "2025-03-01T00:00Z"]),
            "activation": pd.to_datetime(["2024-10-01T00:00Z", "2024-10-01T00:00Z"]),
            "expiration": pd.to_datetime(["2025-04-01T18:30Z", "2025-04-01T18:30Z"]),
            "version": ["January", "March"],
        }
    )

    visible = active_definitions(definitions, pd.Timestamp("2025-02-05"), min_dte=1, max_dte=120)

    assert visible["version"].tolist() == ["January"]
