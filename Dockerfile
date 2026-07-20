FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md requirements-lock.txt ./
COPY src ./src
COPY config ./config
COPY dashboard ./dashboard
COPY docs/figures ./docs/figures
COPY outputs/summary.json outputs/candidate_feasibility_summary.json outputs/validation.json outputs/forecast_validation.json ./outputs/
COPY outputs/ml_decision_summary.json outputs/ml_forecast_summary.json outputs/economic_benchmark_audit.json outputs/coverage_sensitivity_audit.json ./outputs/
COPY outputs/trade_cards.json outputs/surface_build_manifest.json outputs/signal_build_manifest.json ./outputs/
COPY outputs/classic_trade_ideas.csv outputs/classic_trade_ideas.json outputs/current_surface_monitor.json outputs/trade_idea_validation.json ./outputs/
COPY outputs/historical_worked_case.json ./outputs/
RUN pip install --no-cache-dir -r requirements-lock.txt \
    && pip install --no-cache-dir --no-deps .
EXPOSE 8501
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0"]
