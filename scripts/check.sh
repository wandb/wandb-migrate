#!/usr/bin/env bash
# The one quality gate. The pre-commit hook and CI both run exactly this, so
# "passes locally" means "passes in CI".
#
#   scripts/check.sh            full gate (lock, lint, tests + coverage gate)
#   BASE=origin/foo scripts/check.sh   compare changed lines against another base
#   SKIP_DIFF=1 scripts/check.sh       skip the changed-lines rule (no base fetched)
set -euo pipefail
cd "$(dirname "$0")/.."

BASE="${BASE:-origin/main}"
REPORT_DIR=".coverage-reports"
mkdir -p "$REPORT_DIR"

step() { printf '\n==> %s\n' "$*"; }

step "uv.lock matches pyproject.toml"
uv lock --check

step "lint (ruff)"
uv run ruff check

step "tests + coverage (includes CLI/docs drift checks)"
WANDB_MIGRATE_OPTION_REPORT="$REPORT_DIR/cli_options.json" \
uv run pytest -q -p no:warnings \
  --cov=wandb_migrate --cov-branch \
  --cov-report=json:"$REPORT_DIR/coverage.json" --cov-report=term:skip-covered

step "coverage gate (module floors, every command and option tested, changed lines covered)"
gate_args=("$REPORT_DIR/coverage.json" --base "$BASE" --options-json "$REPORT_DIR/cli_options.json")
[[ -n "${SKIP_DIFF:-}" ]] && gate_args+=(--skip-diff)
uv run python scripts/coverage_gate.py "${gate_args[@]}"

printf '\nall checks passed\n'
