#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
sudo -v
sudo mn -c || true
python3 experiments/run_benchmark.py
