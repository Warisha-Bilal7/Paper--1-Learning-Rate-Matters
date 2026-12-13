#!/usr/bin/env bash
# Single entry point. Needs: `pip install -r requirements-local.txt` and `modal setup` done once.
# usage: bash run.sh [prepare|pilot|grid|seeds|seeds-all|collect|all]
set -euo pipefail
STAGE="${1:-all}"
VOL=lr-matters-repro
mkdir -p logs

stage() { echo ">>> stage: $1"; modal run modal_app.py --stage "$1" ${2:+--seed-mode "$2"} 2>&1 | tee -a "logs/modal_$1.log"; }

collect() {
  rm -rf results_raw && mkdir -p results_raw
  modal volume get "$VOL" results results_raw --force
  modal volume get "$VOL" logs results_raw/prepare_logs --force || true
  python aggregate.py results_raw .
}

case "$STAGE" in
  prepare)   stage prepare ;;
  pilot)     stage pilot ;;
  grid)      stage grid ;;
  seeds)     stage seeds best ;;
  seeds-all) stage seeds all ;;
  collect)   collect ;;
  all)       stage prepare; stage pilot; stage grid; stage seeds best; collect ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
