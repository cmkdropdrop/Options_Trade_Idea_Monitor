import pytest

from energy_rv.config import load_config
from energy_rv.data import DatabentoDataBuilder


def test_yaml_preserves_on_product_code_as_string() -> None:
    config = load_config()
    assert set(config.products) == {"LO", "ON"}
    assert config.data["definition_frequency"] == "BMS"
    assert config.data["allow_databento_requests"] is False


def test_candidate_limits_are_explicitly_illustrative_not_risk_authority() -> None:
    assessment = load_config().candidate_assessment
    limits = assessment["candidate_risk_limits"]

    assert limits["profile_name"] == "ILLUSTRATIVE_WORK_SAMPLE_LIMITS_V1"
    assert limits["authority"] == "WORK_SAMPLE_ONLY_NOT_DESK_APPROVED"
    assert limits["desk_approved"] is False
    assert "minimum_reversion_to_cost" not in assessment
    assert "max_residual_delta_contracts" not in assessment


def test_data_builder_fails_closed_when_requests_are_disabled(monkeypatch) -> None:
    monkeypatch.setenv("DATABENTO_API_KEY", "must-not-be-used")

    with pytest.raises(RuntimeError, match="requests are disabled"):
        DatabentoDataBuilder(load_config())
