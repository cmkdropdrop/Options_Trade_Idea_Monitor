from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from energy_rv import cli
from energy_rv.config import load_config


@dataclass
class _LocalResult:
    summary: dict[str, Any]


def test_trade_ideas_command_is_explicitly_local_only(monkeypatch) -> None:
    calls: list[object] = []

    class LocalPipeline:
        def __init__(self, config) -> None:
            calls.append(config)

        def run(self) -> _LocalResult:
            calls.append("run")
            return _LocalResult(
                {
                    "product_role": "SURFACE_MONITOR_AND_CLASSIC_TRADE_IDEA_GENERATOR",
                    "published_candidates": 10,
                    "databento_requests": 0,
                }
            )

    class ForbiddenDatabentoBuilder:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("trade-ideas must not construct a Databento data builder")

    monkeypatch.setattr(cli, "ClassicTradeIdeaPipeline", LocalPipeline)
    monkeypatch.setattr(cli, "DatabentoDataBuilder", ForbiddenDatabentoBuilder)
    args = cli._parser().parse_args(["trade-ideas"])

    result = cli._run(args, load_config())

    assert args.command == "trade-ideas"
    assert calls[-1] == "run"
    assert result["published_candidates"] == 10
    assert result["databento_requests"] == 0
    assert result["execution_mode"] == "LOCAL_ONLY_NO_DATABENTO_REQUEST_PATH"


def test_trade_ideas_command_rejects_a_nonzero_or_missing_request_proof(monkeypatch) -> None:
    class InvalidPipeline:
        def __init__(self, config) -> None:
            self.config = config

        def run(self) -> _LocalResult:
            return _LocalResult({"databento_requests": 1})

    monkeypatch.setattr(cli, "ClassicTradeIdeaPipeline", InvalidPipeline)
    args = cli._parser().parse_args(["trade-ideas"])

    with pytest.raises(RuntimeError, match="did not prove zero Databento requests"):
        cli._run(args, load_config())


def test_trade_ideas_help_states_the_network_boundary() -> None:
    help_text = cli._parser().format_help()

    assert "trade-ideas" in help_text
    assert "never calls Databento" in help_text
