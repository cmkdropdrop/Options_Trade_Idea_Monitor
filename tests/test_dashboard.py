import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PUBLIC_SNAPSHOT_UNAVAILABLE = "NOT_AVAILABLE_IN_PUBLIC_SNAPSHOT"


@pytest.fixture(scope="module")
def dashboard_result() -> AppTest:
    app = ROOT / "dashboard" / "app.py"
    return AppTest.from_file(str(app)).run(timeout=45)


@pytest.fixture(scope="module")
def public_dashboard_result(tmp_path_factory: pytest.TempPathFactory) -> AppTest:
    public_root = tmp_path_factory.mktemp("public_dashboard")
    (public_root / "dashboard").mkdir()
    (public_root / "outputs").mkdir()
    shutil.copy2(ROOT / "dashboard" / "app.py", public_root / "dashboard" / "app.py")
    for filename in (
        "summary.json",
        "ml_decision_summary.json",
        "economic_benchmark_audit.json",
        "coverage_sensitivity_audit.json",
        "candidate_feasibility_summary.json",
        "forecast_validation.json",
        "validation.json",
        "trade_cards.json",
        "historical_worked_case.json",
        "classic_trade_ideas.json",
        "current_surface_monitor.json",
    ):
        shutil.copy2(ROOT / "outputs" / filename, public_root / "outputs" / filename)
    return AppTest.from_file(str(public_root / "dashboard" / "app.py")).run(timeout=45)


def _metrics(result: AppTest) -> dict[str, list[str]]:
    values: dict[str, list[str]] = {}
    for metric in result.metric:
        values.setdefault(metric.label, []).append(metric.value)
    return values


def test_dashboard_snapshot_starts_without_runtime_errors(
    dashboard_result: AppTest,
) -> None:
    assert not dashboard_result.exception
    assert dashboard_result.title[0].value == (
        "Energy Options Surface Monitor + Classic Trade Idea Generator"
    )
    assert [tab.label for tab in dashboard_result.tabs] == [
        "Surface Monitor",
        "Classic Trade Ideas",
        "Appendix · Legacy ML Decision",
        "Appendix · Legacy Feature Evidence",
        "Appendix · Execution Drill",
        "Appendix · RV Z-Score Context",
        "Appendix · Feasibility Audit",
        "Appendix · Research Controls",
    ]


def test_dashboard_leads_with_surface_monitor_and_classic_trade_ideas(
    dashboard_result: AppTest,
) -> None:
    assert [tab.label for tab in dashboard_result.tabs[:2]] == [
        "Surface Monitor",
        "Classic Trade Ideas",
    ]
    subheaders = [element.value for element in dashboard_result.subheader]
    assert "Current Surface Monitor" in subheaders
    assert "Classic Trade Idea Generator" in subheaders

    metrics = _metrics(dashboard_result)
    assert metrics["Surface as of"] == ["2026-07-14"]
    assert metrics["Surface nodes"] == ["6"]
    assert metrics["Surface measures"] == ["26"]
    assert metrics["Unusual states"] == ["6"]
    assert metrics["Candidate-linked measures"] == ["26"]
    assert metrics["Classic candidate cards"] == ["26"]
    assert metrics["Classic review candidates"] == ["0"]
    assert metrics["Classic NO_TRADE"] == ["26"]
    assert metrics["Current rank"] == ["#1 / 26"]
    assert metrics["Overall ranking score"][0].endswith(" / 100")
    assert metrics["Feature-importance score"][0].endswith(" / 100")
    assert metrics["Risk / reward score"][0].endswith(" / 100")

    info = [element.value for element in dashboard_result.info]
    assert any("Historical z-scores and percentiles are context only" in value for value in info)
    assert any(
        "cost-adjusted feature-model forecasts" in value
        and "z-scores remain descriptive context only" in value
        for value in info
    )

    selectors = [
        selector
        for selector in dashboard_result.selectbox
        if selector.label == "Classic trade candidate"
    ]
    assert selectors
    assert selectors[0].value.startswith("#1 · ")
    assert "NO_TRADE" in selectors[0].value

    frames = [element.value for element in dashboard_result.dataframe]
    surface = next(
        frame
        for frame in frames
        if isinstance(frame, pd.DataFrame)
        and {
            "market",
            "tenor",
            "surface measure",
            "robust z (context only)",
            "used as selector",
            "candidate card",
        }.issubset(frame.columns)
    )
    assert set(surface["used as selector"]) == {"No"}
    assert int(surface["candidate card"].eq("Yes").sum()) == 26

    ranking = next(
        frame
        for frame in frames
        if isinstance(frame, pd.DataFrame)
        and {
            "rank",
            "candidate",
            "trade",
            "overall score",
            "feature score",
            "risk / reward score",
            "decision",
            "first failed gate",
        }.issubset(frame.columns)
    )
    assert len(ranking) == 26
    assert ranking["rank"].tolist() == list(range(1, 27))
    assert ranking["candidate"].nunique() == 26
    assert ranking["overall score"].between(0.0, 100.0).all()
    assert ranking["feature score"].between(0.0, 100.0).all()
    assert ranking["risk / reward score"].between(0.0, 100.0).all()
    assert set(ranking["decision"]) == {"NO_TRADE"}
    assert set(ranking["first failed gate"]) == {"model_validation"}

    feature_breakdown = next(
        frame
        for frame in frames
        if isinstance(frame, pd.DataFrame)
        and {
            "activation percentile",
            "feature agreement (%)",
            "supporting share (%)",
            "opposing share (%)",
            "surface share (%)",
            "context share (%)",
            "evidence badge",
        }.issubset(frame.columns)
    )
    assert len(feature_breakdown) == 1
    for column in (
        "activation percentile",
        "feature agreement (%)",
        "supporting share (%)",
        "opposing share (%)",
        "surface share (%)",
        "context share (%)",
    ):
        assert feature_breakdown[column].between(0.0, 100.0).all()

    effects = next(
        frame
        for frame in frames
        if isinstance(frame, pd.DataFrame)
        and {
            "market input",
            "observed state",
            "effect on forecast",
            "role",
            "evidence",
        }.issubset(frame.columns)
    )
    assert set(effects["role"]) <= {"SUPPORTS", "OPPOSES", "CONTEXT_ONLY"}

    legs = next(
        frame
        for frame in frames
        if isinstance(frame, pd.DataFrame)
        and set(frame.columns) == {"action", "expiry role", "tenor", "option role"}
    )
    assert len(legs) >= 2
    assert set(legs["action"]) <= {"BUY", "SELL"}

    markdown = [element.value for element in dashboard_result.markdown]
    assert "#### Ranked classic-trade universe" in markdown
    assert "#### Feature versus risk/reward map" in markdown
    assert "#### Ranked subscore comparison" in markdown
    assert "#### Rank and two-score decomposition" in markdown
    assert "#### Why the model leans this way" in markdown
    assert "#### Classical legs — role-only investigation map" in markdown
    assert any(value.startswith("**Separate interaction diagnostic:**") for value in markdown)
    chart_count = len(dashboard_result.get("plotly_chart"))
    local_research_rows_available = any(
        (ROOT / "data" / "processed").glob("*.parquet")
    )
    assert chart_count >= (7 if local_research_rows_available else 4)
    warnings = [element.value for element in dashboard_result.warning]
    assert any(
        "First failed gate: `model_validation`" in value and "Practical next action:" in value
        for value in warnings
    )


def _assert_public_surface_fit_diagnostics(result: AppTest) -> None:
    selectors = [
        selector
        for selector in result.selectbox
        if selector.label == "Listed smile fit diagnostic"
    ]
    assert len(selectors) == 1
    assert "D · " in selectors[0].value

    metrics = _metrics(result)
    assert len(metrics["Fit observations / strikes"]) == 1
    assert " / " in metrics["Fit observations / strikes"][0]
    assert metrics["Weighted fit RMSE"][0].endswith(" vol pts")
    assert metrics["Approx. LOO RMSE"][0].endswith(" vol pts")
    assert metrics["Fit inside IV band"][0].endswith("%")
    assert metrics["Composite data quality"][0].endswith(" / 1")
    assert " mono / " in metrics["Listed-shape violations"][0]
    assert metrics["Listed-shape violations"][0].endswith(" convex")

    frames = [element.value for element in result.dataframe]
    smile_table = next(
        frame
        for frame in frames
        if isinstance(frame, pd.DataFrame)
        and {
            "smile id",
            "market",
            "DTE",
            "observations",
            "strikes",
            "weighted RMSE (vol pts)",
            "approx. LOO RMSE (vol pts)",
            "inside IV band (%)",
            "composite quality",
            "shape violations",
        }.issubset(frame.columns)
    )
    assert len(smile_table) == 7
    assert smile_table["smile id"].nunique() == 7
    assert smile_table["weighted RMSE (vol pts)"].ge(0.0).all()
    assert smile_table["approx. LOO RMSE (vol pts)"].ge(0.0).all()
    assert smile_table["inside IV band (%)"].between(0.0, 100.0).all()
    assert smile_table["composite quality"].between(0.0, 1.0).all()

    info = [element.value for element in result.info]
    boundary = next(value for value in info if "binned aggregates" in value)
    assert "in-sample calibration" in boundary
    assert "Approximate LOO RMSE" in boundary
    assert "local stability diagnostic" in boundary
    assert "not pure fit quality" in boundary
    assert "not an arbitrage-free SVI/SABR calibration" in boundary
    assert "not forecast validation" in boundary

    captions = [element.value for element in result.caption]
    assert any("cannot silently cherry-pick the best fit" in value for value in captions)
    assert any(
        "Observed PUT/CALL markers are binned IV aggregates" in value
        and "observed minus fitted IV" in value
        and "not forecast validation" in value
        for value in captions
    )

    specs = [json.loads(element.proto.spec) for element in result.get("plotly_chart")]
    fit = next(
        spec
        for spec in specs
        if spec.get("layout", {}).get("title", {}).get("text", "").startswith(
            "Listed-smile calibration and residual diagnostic"
        )
    )
    traces = {trace["name"]: trace for trace in fit["data"]}
    assert {
        "Observed puts",
        "Observed calls",
        "Stored fitted curve",
        "Put residuals",
        "Call residuals",
    }.issubset(traces)
    assert traces["Observed puts"]["mode"] == "markers"
    assert traces["Observed calls"]["mode"] == "markers"
    assert traces["Stored fitted curve"]["mode"] == "lines"
    assert traces["Put residuals"]["type"] == "bar"
    assert traces["Call residuals"]["type"] == "bar"
    assert fit["layout"]["yaxis"]["title"]["text"] == "IV (vol points)"
    assert fit["layout"]["yaxis2"]["title"]["text"] == "Residual (vol points)"
    assert fit["layout"]["xaxis2"]["title"]["text"] == "Log-moneyness log(K/F)"
    assert fit["layout"]["xaxis"]["matches"] == "x2"
    assert fit["layout"]["yaxis"]["domain"] != fit["layout"]["yaxis2"]["domain"]
    assert any(
        shape.get("y0") == shape.get("y1") == 0.0 and shape.get("yref") == "y2"
        for shape in fit["layout"]["shapes"]
    )


def test_local_dashboard_renders_public_surface_fit_diagnostics(
    dashboard_result: AppTest,
) -> None:
    _assert_public_surface_fit_diagnostics(dashboard_result)


def test_receiver_dashboard_renders_fit_diagnostics_without_local_parquets(
    public_dashboard_result: AppTest,
) -> None:
    _assert_public_surface_fit_diagnostics(public_dashboard_result)


def test_missing_public_fit_diagnostics_fails_closed(tmp_path: Path) -> None:
    public_root = tmp_path / "missing_fit_dashboard"
    (public_root / "dashboard").mkdir(parents=True)
    (public_root / "outputs").mkdir()
    shutil.copy2(ROOT / "dashboard" / "app.py", public_root / "dashboard" / "app.py")
    monitor = json.loads((ROOT / "outputs" / "current_surface_monitor.json").read_text())
    monitor.pop("fit_diagnostics", None)
    (public_root / "outputs" / "current_surface_monitor.json").write_text(
        json.dumps(monitor), encoding="utf-8"
    )

    result = AppTest.from_file(str(public_root / "dashboard" / "app.py")).run(timeout=45)

    assert not result.exception
    errors = [element.value for element in result.error]
    assert any(
        "listed-smile fit diagnostics are unavailable" in value
        and "NOT_EVALUATED" in value
        for value in errors
    )


def test_classic_trade_ranking_charts_encode_two_scores_and_local_contributions(
    dashboard_result: AppTest,
) -> None:
    specs = [json.loads(element.proto.spec) for element in dashboard_result.get("plotly_chart")]
    by_title = {
        spec.get("layout", {}).get("title", {}).get("text"): spec
        for spec in specs
    }

    scatter = by_title[
        "Current trade map — model-independent economics versus feature activation"
    ]
    assert scatter["layout"]["xaxis"]["title"]["text"] == (
        "Model-independent risk / reward score"
    )
    assert scatter["layout"]["yaxis"]["title"]["text"] == (
        "Feature-importance activation score"
    )
    assert scatter["layout"]["xaxis"]["range"] == [0.0, 100.0]
    assert scatter["layout"]["yaxis"]["range"] == [0.0, 100.0]
    shapes = scatter["layout"]["shapes"]
    assert any(shape.get("x0") == shape.get("x1") == 50.0 for shape in shapes)
    assert any(shape.get("y0") == shape.get("y1") == 50.0 for shape in shapes)
    assert sum(len(trace.get("hovertext", [])) for trace in scatter["data"]) == 26

    bars = by_title["Two-score comparison for the complete current universe"]
    assert bars["layout"]["barmode"] == "group"
    assert {trace["name"] for trace in bars["data"]} == {
        "Feature importance",
        "Model-independent risk / reward",
    }
    assert all(trace["orientation"] == "h" for trace in bars["data"])
    assert all(trace["customdata"]["shape"] == "26, 2" for trace in bars["data"])

    contributions = by_title[
        "Local feature contributions — support versus opposition"
    ]
    assert all(trace["orientation"] == "h" for trace in contributions["data"])
    assert {trace["name"] for trace in contributions["data"]} <= {
        "SUPPORTS",
        "OPPOSES",
        "CONTEXT_ONLY",
    }
    assert any(
        shape.get("x0") == shape.get("x1") == 0.0
        for shape in contributions["layout"]["shapes"]
    )


def test_dashboard_leads_with_persisted_ml_cards_and_separate_lenses(
    dashboard_result: AppTest,
) -> None:
    errors = [element.value for element in dashboard_result.error]
    assert any(value.startswith("NO_TRADE") for value in errors)

    info = [element.value for element in dashboard_result.info]
    assert any(
        "persisted DAILY_ML_FORECAST cards were the former primary" in value
        for value in info
    )
    assert any("independent appendix" in value for value in info)
    assert any("archive audit" in value.lower() for value in info)

    dataframes = [element.value for element in dashboard_result.dataframe]
    lens_tables = [
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame) and {"lens", "as_of", "status", "role"}.issubset(frame)
    ]
    assert lens_tables
    lens_table = lens_tables[0]
    assert set(lens_table["lens"]) == {
        "Feature-led daily ML cards",
        "Z-score execution mechanics drill",
        "Weekly RV z-score context",
        "Archived candidate feasibility",
    }
    assert (
        lens_table.loc[lens_table["lens"].eq("Feature-led daily ML cards"), "status"].item()
        == "NO_TRADE"
    )
    worked_row = lens_table.loc[lens_table["lens"].eq("Z-score execution mechanics drill")].iloc[0]
    assert worked_row["as_of"] == "2026-01-21"
    assert worked_row["status"] == "REVIEW_CANDIDATE"
    assert "not ML-selected" in worked_row["role"]


def test_dashboard_exposes_feature_lineage_before_the_independent_execution_drill(
    dashboard_result: AppTest,
) -> None:
    info = [element.value for element in dashboard_result.info]
    assert any("weekly RV z-score" in value and "were not used" in value for value in info)

    frames = [element.value for element in dashboard_result.dataframe]
    lineage = next(
        frame
        for frame in frames
        if isinstance(frame, pd.DataFrame)
        and set(frame.columns) == {"field", "stored value"}
        and "Forecast ID" in set(frame["field"])
    )
    stored = lineage.set_index("field")["stored value"]
    assert stored["Weekly RV z-score used"] in {False, "False"}
    assert stored["Natural benchmark pass"] in {True, "True"}

    markdown = [element.value for element in dashboard_result.markdown]
    assert "#### Why this forecast: feature attribution and incremental evidence" in markdown
    assert any(value.startswith("**Forecast reconciliation:**") for value in markdown)
    subheaders = [element.value for element in dashboard_result.subheader]
    assert any(
        "Execution mechanics drill" in value and "not ML-selected" in value for value in subheaders
    )


def test_worked_case_is_a_complete_human_review_candidate(
    dashboard_result: AppTest,
) -> None:
    metrics = _metrics(dashboard_result)
    assert metrics["Signal z-score"] == ["-8.79"]
    assert metrics["Surface quality"] == ["0.67"]
    assert metrics["Historical hedge beta"] == ["0.564"]
    assert metrics["Historical correlation"] == ["0.946"]
    assert metrics["Estimated quote crossing"] == ["$420.00"]
    assert metrics["Estimated fees"] == ["$36.00"]
    assert metrics["Estimated total cost"] == ["$456.00"]
    assert metrics["Cost breakeven"] == ["0.86 vol pts"]
    assert metrics["Historical regression beta"] == ["0.564"]
    assert metrics["Executed shape beta"] == ["0.672"]
    assert metrics["Integer-sizing beta gap"] == ["+0.108"]

    markdown = [element.value for element in dashboard_result.markdown]
    expected_sections = {
        "### 1. Chronology and information boundary",
        "### 2. Signal and expression to investigate",
        "#### Hypothetical listed legs",
        "### 3. Execution economics",
        "### 4. Greeks, hedges and static risk",
        "#### Relative-fly hedge diagnostics",
        "#### Futures hedge review",
        "#### Static expiry-component payoff",
        "#### Static scenario repricing",
        "### 5. Sequential gates and final decision",
    }
    assert expected_sections.issubset(markdown)

    dataframes = [element.value for element in dashboard_result.dataframe]
    chronology = next(
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame) and set(frame.columns) == {"step", "date / detail"}
    )
    assert chronology["step"].tolist() == [
        "Signal inputs available",
        "Signal-date chain/reference date",
        "Later quote-review date",
        "Signal age at quote review",
    ]

    legs = next(
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame)
        and {"tenor", "option role", "side", "contracts", "quote audit"}.issubset(frame)
    )
    assert len(legs) == 8
    assert set(legs["role"]) == {"Target", "Benchmark"}
    assert set(legs["side"]) == {"Buy", "Sell"}
    assert int(legs["contracts"].sum()) == 24

    greek_table = next(
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame)
        and {"Greek", "net package exposure", "gross absolute exposure"}.issubset(frame)
    )
    assert greek_table["Greek"].tolist() == [
        "Delta",
        "Gamma",
        "Vega",
        "Theta",
        "Vanna",
        "Volga",
    ]

    hedges = next(
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame)
        and {"theoretical contracts", "integer hedge", "residual delta (contracts)"}.issubset(frame)
    )
    assert len(hedges) == 2
    assert set(hedges["integer hedge"]) == {0}

    payoff = next(
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame)
        and {"component", "static max loss", "static max gain"}.issubset(frame)
    )
    assert len(payoff) == 2
    assert set(payoff["component"]) == {"Target", "Benchmark"}

    scenarios = next(
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame)
        and {"scenario", "model change from mid", "after estimated costs"}.issubset(frame)
    )
    assert len(scenarios) == 12
    two_vol = scenarios.loc[
        scenarios["scenario"].eq("Relative fly: +2 residual points (minimum norm)")
    ].iloc[0]
    assert float(two_vol["residual fly move (vol pts)"]) == 2.0
    assert two_vol["after estimated costs"] == "$610.14"

    worked_gates = next(
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame)
        and {"sequence", "gate", "status", "evidence", "decision effect"}.issubset(frame)
    )
    assert worked_gates["sequence"].tolist() == list(range(1, 8))
    assert set(worked_gates["status"]) == {"PASS"}
    assert worked_gates.iloc[-1]["gate"] == "Illustrative thesis cost recovery"
    assert worked_gates.iloc[-1]["status"] == "PASS"
    assert worked_gates.iloc[-1]["decision effect"] == "Eligible for human review"

    successes = [element.value for element in dashboard_result.success]
    assert any(
        value.startswith("Final decision: REVIEW_CANDIDATE") and "First failed gate: None" in value
        for value in successes
    )
    info = [element.value for element in dashboard_result.info]
    assert any(value.startswith("Next action: Human trader revalidates") for value in info)
    captions = [element.value for element in dashboard_result.caption]
    assert any(
        "No fill, exit, realized return, backtest, expected return, or order" in value
        for value in captions
    )


def test_dashboard_surfaces_ml_and_rv_facts(
    dashboard_result: AppTest,
) -> None:
    metrics = _metrics(dashboard_result)
    assert metrics["Configured model evidence"] == ["9 / 105"]
    assert metrics["Post-hoc benchmark passes"] == ["5 / 9"]
    assert metrics["Provisional driver pairs"] == ["6"]
    assert metrics["Strong holdout intervals"] == ["0 / 6"]
    assert metrics["Current ML watches"] == ["0"]
    assert metrics["Stable-coverage positive edge"] == ["4 / 5"]
    assert metrics["Stable-coverage 95% CI > 0"] == ["1 / 5"]
    assert metrics["Edge sign reversals"] == ["1"]
    warnings = [element.value for element in dashboard_result.warning]
    assert any("PROVISIONAL_COVERAGE_SENSITIVE" in value for value in warnings)
    assert any(
        "4/5" in value and "1/5" in value and "reverses edge sign" in value for value in warnings
    )
    assert metrics["Point-in-time feature events"] == ["116"]
    assert metrics["Event dates"] == ["44"]
    assert metrics["Completed 1W diagnostics"] == ["114"]
    assert metrics["Completed diagnostic dates"] == ["43"]
    assert metrics["Direction response"] == ["56.1%"]
    assert metrics["Mean direction-adjusted response"] == ["-0.25 vol pts"]
    expected_anomalies = (
        "3" if (PROCESSED / "signals.parquet").is_file() else PUBLIC_SNAPSHOT_UNAVAILABLE
    )
    assert metrics["Current RV anomalies"] == [expected_anomalies]

    captions = [element.value for element in dashboard_result.caption]
    assert any(
        "116/44 point-in-time count" in value and "114/43 completed count" in value
        for value in captions
    )


def test_dashboard_exposes_persisted_current_card_contract(
    dashboard_result: AppTest,
) -> None:
    selectors = [
        selector
        for selector in dashboard_result.selectbox
        if selector.label == "Current candidate idea"
    ]
    assert selectors
    assert "WTI 90D" in selectors[0].value
    assert "1/3/5-session view" in selectors[0].value
    horizon_selectors = [
        selector for selector in dashboard_result.selectbox if selector.label == "Detail horizon"
    ]
    assert horizon_selectors
    assert set(horizon_selectors[0].options) == {"1 sessions", "3 sessions", "5 sessions"}

    metrics = _metrics(dashboard_result)
    assert metrics["Current level"] == ["3.82%"]
    assert metrics["Expected change"] == ["+1.14 pp"]
    assert metrics["Directional probability"] == ["82%"]

    markdown = [element.value for element in dashboard_result.markdown]
    expected_sections = {
        "#### Forecast evidence",
        "#### Economic question and hypothesis",
        "#### Listed expression to investigate",
        "#### Why this forecast: feature attribution and incremental evidence",
        "#### Causality assessment",
        "#### Independent RV context",
        "#### Sequential candidate gates",
        "#### Downstream evaluations",
        "#### Rejected alternatives",
    }
    assert expected_sections.issubset(markdown)
    assert any("Empirical 80% forecast interval" in value and "pp" in value for value in markdown)

    dataframes = [element.value for element in dashboard_result.dataframe]
    gate_tables = [
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame)
        and {"gate", "status", "evidence"}.issubset(frame.columns)
    ]
    assert gate_tables
    gates = gate_tables[0]
    assert set(gates["status"]) <= {"PASS", "FAIL", "NOT_EVALUATED"}
    failure_index = gates.index[gates["status"].eq("FAIL")][0]
    assert set(gates.loc[failure_index + 1 :, "status"]) == {"NOT_EVALUATED"}

    downstream_tables = [
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame) and {"field", "status", "detail"}.issubset(frame.columns)
    ]
    assert downstream_tables
    assert set(downstream_tables[0]["status"]) == {"NOT_EVALUATED"}

    alternative_tables = [
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame)
        and {"alternative", "assessment_status", "first_failed_gate", "reason"}.issubset(
            frame.columns
        )
    ]
    assert alternative_tables
    assert set(alternative_tables[0]["assessment_status"]) == {"NO_TRADE"}


def test_dashboard_keeps_archive_audit_separate_and_fail_closed(
    dashboard_result: AppTest,
) -> None:
    metrics = _metrics(dashboard_result)
    assert metrics["Current cards"] == ["3"]
    assert metrics["Current review cards"] == ["0"]
    assert metrics["Current assessment"] == ["NO_TRADE"]
    assert metrics["Archived candidates"] == ["24"]
    assert metrics["Chronology FAIL"] == ["24"]
    assert metrics["Archived review candidates"] == ["0"]
    assert metrics["Archive assessment"] == ["NO_TRADE"]

    dataframes = [element.value for element in dashboard_result.dataframe]
    archive_tables = [
        frame
        for frame in dataframes
        if isinstance(frame, pd.DataFrame)
        and {
            "event_id",
            "candidate_date",
            "quote_window_end",
            "assessment_status",
            "first_failed_gate",
            "chronology_gate",
            "contract_gate",
            "quote_gate",
            "cost_gate",
            "greek_gate",
            "scenario_gate",
        }.issubset(frame.columns)
    ]
    if (PROCESSED / "candidate_feasibility_audit.parquet").is_file():
        assert archive_tables
        archive = archive_tables[0]
        assert set(archive["assessment_status"]) == {"NO_TRADE"}
        assert set(archive["chronology_gate"]) == {"FAIL"}
        assert set(archive["contract_gate"]) == {"NOT_EVALUATED"}
        assert set(archive["quote_gate"]) == {"NOT_EVALUATED"}
        assert set(archive["cost_gate"]) == {"NOT_EVALUATED"}
        assert set(archive["greek_gate"]) == {"NOT_EVALUATED"}
        assert set(archive["scenario_gate"]) == {"NOT_EVALUATED"}
    else:
        assert not archive_tables
        info = [element.value for element in dashboard_result.info]
        assert any(
            "Archived row-level candidate details are " + PUBLIC_SNAPSHOT_UNAVAILABLE in value
            for value in info
        )


def test_public_dashboard_never_turns_missing_rows_into_real_zero(
    public_dashboard_result: AppTest,
) -> None:
    assert not public_dashboard_result.exception
    metrics = _metrics(public_dashboard_result)
    assert metrics["Current RV anomalies"] == [PUBLIC_SNAPSHOT_UNAVAILABLE]
    assert metrics["Archived candidates"] == ["24"]
    assert metrics["Chronology FAIL"] == ["24"]

    info = [element.value for element in public_dashboard_result.info]
    assert any(
        "Current row-level RV anomalies are " + PUBLIC_SNAPSHOT_UNAVAILABLE in value
        for value in info
    )
    assert any(
        "Archived row-level candidate details are " + PUBLIC_SNAPSHOT_UNAVAILABLE in value
        for value in info
    )


def test_dashboard_uses_new_artifact_and_status_vocabulary() -> None:
    app = ROOT / "dashboard" / "app.py"
    source = app.read_text(encoding="utf-8")
    assert 'read_parquet("candidate_feasibility_audit.parquet")' in source
    assert 'read_json("candidate_feasibility_summary.json")' in source
    assert "execution_replay" not in source
    assert "PASSED" not in source
    assert "FAILED" not in source
    assert "NO TRADE" not in source
    assert "REVIEW CANDIDATE" not in source
    assert "hit rate" not in source.lower()
    assert "No fill, exit, realized return, backtest, expected return, or order" in source
    assert "st.json(" not in source
    assert "staleness_business_days_at_assessment" in source
    assert 'latest["staleness_business_days"]' not in source
    assert 'summary.get("ml_staleness_business_days")' not in source
    assert "(card.get('forecast_evidence') or {}).get" not in source
    assert "def card_target_label" in source
