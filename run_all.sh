#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv sync --frozen --python 3.14
py=".venv/bin/python"
"$py" scripts/check_inputs.py
"$py" scripts/run_final_analysis.py --keep-output
"$py" scripts/run_oasis2_replication.py --download
"$py" scripts/run_kitchen_sink_baseline.py
"$py" scripts/run_ptau217.py
"$py" scripts/run_domain_checks.py
"$py" scripts/summarize_orders.py
"$py" scripts/run_split_checks.py
"$py" scripts/run_coverage_checks.py
"$py" scripts/refit.py
"$py" scripts/audit.py
"$py" scripts/elastic_orders.py
"$py" scripts/timing.py
"$py" scripts/panel_intervals.py
