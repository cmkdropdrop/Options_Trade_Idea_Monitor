param(
    [string]$Config = "config/default.yaml",
    [switch]$LaunchDashboard
)

$ErrorActionPreference = "Stop"

python -m pip install -e ".[dev]"
python -m pytest -q
python -m energy_rv --config $Config snapshot

if ($LaunchDashboard) {
    python -m streamlit run dashboard/app.py
}

Write-Host "Reviewer demo passed. The snapshot and tests require no API key or licensed raw data."
