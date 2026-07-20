from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_feature_importance_figure.py"
SPEC = importlib.util.spec_from_file_location("build_feature_importance_figure", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _candidate(
    *,
    family: str,
    score: float,
    agreement: float,
    support: float,
    surface: float,
    evidence_badge: str = "ATTRIBUTION_ONLY",
    effect_status: str = "ATTRIBUTION_ONLY",
) -> dict[str, object]:
    return {
        "trade": {"family": family},
        "ranking": {
            "feature_importance": {
                "score": score,
                "feature_agreement": agreement,
                "supporting_importance_share": support,
                "surface_importance_share": surface,
                "context_importance_share": 1.0 - surface,
                "evidence_badge": evidence_badge,
            }
        },
        "why_model_thinks": {
            "local_effects": [
                {
                    "market_input": "example feature",
                    "evidence_status": effect_status,
                }
            ]
        },
    }


def test_summary_aggregates_families_and_keeps_evidence_separate(tmp_path: Path) -> None:
    payload = {
        "as_of": "2026-07-14",
        "candidates": [
            _candidate(
                family="atm_straddle",
                score=20.0,
                agreement=0.40,
                support=0.60,
                surface=0.70,
            ),
            _candidate(
                family="atm_straddle",
                score=40.0,
                agreement=0.80,
                support=0.90,
                surface=0.50,
            ),
            _candidate(
                family="butterfly_25d",
                score=75.0,
                agreement=1.00,
                support=1.00,
                surface=1.00,
                evidence_badge="REPLICATED",
                effect_status="PROVISIONAL",
            ),
        ],
    }
    path = tmp_path / "ideas.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    frame, evidence = MODULE.load_feature_summary(path)

    straddle = frame.set_index("family").loc["atm_straddle"]
    assert straddle["candidates"] == 2
    assert straddle["feature_score"] == pytest.approx(30.0)
    assert straddle["agreement"] == pytest.approx(60.0)
    assert straddle["support"] == pytest.approx(75.0)
    assert straddle["surface"] == pytest.approx(60.0)
    assert straddle["context"] == pytest.approx(40.0)
    assert evidence == {
        "as_of": "2026-07-14",
        "candidate_count": 3,
        "attribution_only_count": 2,
        "promoted_lofo_feature_count": 1,
    }


def test_summary_rejects_inconsistent_surface_context_shares(tmp_path: Path) -> None:
    candidate = _candidate(
        family="atm_straddle",
        score=20.0,
        agreement=0.40,
        support=0.60,
        surface=0.70,
    )
    candidate["ranking"]["feature_importance"]["context_importance_share"] = 0.50
    path = tmp_path / "ideas.json"
    path.write_text(json.dumps({"candidates": [candidate]}), encoding="utf-8")

    with pytest.raises(ValueError, match="must sum to one"):
        MODULE.load_feature_summary(path)
