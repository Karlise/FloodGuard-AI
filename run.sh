#!/usr/bin/env bash
# FloodGuard-AI: short commands. Usage: bash run.sh <command>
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
  pipeline) exec "$PY" -m flood_prediction.pipeline "$@" ;;                       # all 6 steps, raw data -> final 3-day model
  notebook) exec "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
              --ExecutePreprocessor.timeout=900 notebooks/flood_prediction.ipynb ;;  # re-run the notebook
  app)      exec "$PY" -m uvicorn api.app:app --host 127.0.0.1 --port 8001 --reload "$@" ;;
  test)     exec "$PY" -m pytest "$@" ;;
  slides)   exec "$PY" slides/build_slides.py ;;                                   # rebuild the presentation
  *) echo "Usage: bash run.sh {pipeline|notebook|app|test|slides}" >&2; exit 2 ;;
esac
