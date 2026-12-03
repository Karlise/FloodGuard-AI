#!/usr/bin/env bash
# Short commands for the flood prediction project. Usage: bash run.sh <command>
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
PY="$PROJECT_DIR/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "Create .venv and install requirements first (see README.md)." >&2; exit 1
fi
ACTION="${1:-help}"; [[ $# -gt 0 ]] && shift
case "$ACTION" in
  pipeline) exec "$PY" -m flood_prediction.pipeline "$@" ;;                       # all steps, raw data -> model
  notebook) exec "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
              --ExecutePreprocessor.timeout=900 notebooks/flood_prediction.ipynb ;;  # re-run the notebook
  app)      exec "$PY" -m uvicorn api.app:app --host 127.0.0.1 --port 8001 --reload "$@" ;;
  test)     exec "$PY" -m pytest "$@" ;;
  *) echo "Usage: bash run.sh {pipeline|notebook|app|test}" >&2; exit 2 ;;
esac
