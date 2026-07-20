from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_trade_idea_ranking_figure.py"
PUBLIC_INPUT = ROOT / "outputs" / "classic_trade_ideas.json"
SPEC = importlib.util.spec_from_file_location("build_trade_idea_ranking_figure", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_public_ranking_summary_is_family_level_and_candidate_anonymous() -> None:
    frame, family, evidence = MODULE.load_ranking_summary(PUBLIC_INPUT)

    assert list(frame.columns) == [
        "rank",
        "family",
        "family_label",
        "feature",
        "risk_reward",
        "overall",
        "feature_badge",
        "status",
    ]
    assert {
        "candidate_id",
        "asset",
        "tenor",
        "side",
    }.isdisjoint(frame.columns)
    assert len(frame) == evidence["candidate_count"] == 26
    assert len(family) == 5
    assert evidence["review_count"] == 0
    assert evidence["no_trade_count"] == 26
    assert evidence["attribution_only_count"] == 26


def test_anonymous_ranking_figure_builds_from_public_payload(tmp_path: Path) -> None:
    output = MODULE.build_figure(PUBLIC_INPUT, tmp_path / "ranking.png")

    assert output.is_file()
    assert output.stat().st_size > 10_000
