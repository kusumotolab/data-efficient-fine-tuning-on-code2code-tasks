# Sourced by the driver scripts in scripts/. Defines `use_python [group ...]`, which sets the
# array PY to the Python interpreter of the uv project environment:
#
#   PY=(uv run --locked [--group G ...] python)
#
# `uv run --locked` checks that uv.lock matches pyproject.toml and installs any missing
# package of the requested dependency groups (it never removes packages).
# Set PYTHON=/path/to/python to use another interpreter instead (e.g. a pip/venv installation
# from requirements.txt); the groups are then ignored.

use_python() {
    if [[ -n "${PYTHON:-}" ]]; then
        PY=("$PYTHON")
        return
    fi
    if ! command -v uv >/dev/null 2>&1; then
        echo "error: uv not found. Install it (https://docs.astral.sh/uv/) and run scripts/setup.sh," >&2
        echo "       or set PYTHON to an interpreter that has the dependencies." >&2
        exit 1
    fi
    PY=(uv run --locked)
    local g
    for g in "$@"; do PY+=(--group "$g"); done
    PY+=(python)
}
