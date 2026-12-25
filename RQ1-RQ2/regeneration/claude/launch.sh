#!/bin/sh
# Linux and macOS.  ./launch.sh           does the next possible steps
#                   ./launch.sh COMMAND   runs one command of src.runner, for example: ./launch.sh status
#                   ./launch.sh test      runs the offline tests
set -eu
cd "$(dirname "$0")"
export PYTHONUTF8=1 RUNNER_COMMAND="./launch.sh"
PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  for c in python3.13 python3.12 python3 python; do
    if "$c" -c 'import sys; sys.exit(sys.version_info < (3, 12))' >/dev/null 2>&1; then
      "$c" -m venv .venv
      break
    fi
  done
  [ -x "$PY" ] || { echo "Python 3.12 or newer with the venv module is needed (Ubuntu: sudo apt install python3-venv)." >&2; exit 1; }
fi
if ! cmp -s requirements.txt .venv/installed.txt; then
  "$PY" -m pip install --quiet --disable-pip-version-check --require-hashes --only-binary :all: -r requirements.txt
  cp requirements.txt .venv/installed.txt
fi
case "${1:-}" in
  "") exec "$PY" -m src.runner next ;;
  test) shift; exec "$PY" -m pytest -q "$@" ;;
  *) exec "$PY" -m src.runner "$@" ;;
esac
