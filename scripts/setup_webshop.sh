#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
exec "${PYTHON_BIN}" -m cord.setup_webshop "$@"
