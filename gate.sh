#!/usr/bin/env bash
# The checks every change passes, here and on GitHub: lint, then the notebook's maths (seconds, CPU, no data).
# PYTHON picks the interpreter that has torch, transformers 4.57.6 and peft 0.18.1 (default: python3).
set -euo pipefail
cd "$(dirname "$0")"
ruff check --select F,E9 --line-length 200 smallrl/chexreport_v2.ipynb scripts/
HF_HUB_OFFLINE=1 "${PYTHON:-python3}" -m pytest -q scripts/
