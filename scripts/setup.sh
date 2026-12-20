#!/usr/bin/env bash
# Installs the simulator environment into .venv (Linux, Python 3.12).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3.12}
"$PYTHON" -m venv .venv
# egl_probe, which LIBERO needs, builds from source and only with CMake 3
.venv/bin/pip install -q "cmake<4" wheel "setuptools<81"
PATH="$PWD/.venv/bin:$PATH" CMAKE_POLICY_VERSION_MINIMUM=3.5 .venv/bin/pip install -q -r requirements.txt
# LIBERO asks on first import whether to use a custom dataset folder; N keeps its defaults
echo N | .venv/bin/python -c "import libero.libero" >/dev/null
echo "Done. Next: source .venv/bin/activate"
