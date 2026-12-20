#!/usr/bin/env bash
set -euo pipefail
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${HARBOR_VERIFIER_LOG_DIR:-/logs/verifier}"
SOL_PATH="${EAB_SOLUTION_PATH:-/app/solution.py}"
PY_BIN="${PYTHON_BIN:-python3}"
"$PY_BIN" "$TESTS_DIR/evaluate.py" --task-id "near-coincident-sinkhorn-divergence-v2" --tests-dir "$TESTS_DIR" --solution "$SOL_PATH" --out-dir "$OUT_DIR"
