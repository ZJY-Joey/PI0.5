#!/usr/bin/env bash
set -euo pipefail

CAPTURE_DIR="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON_BIN:-python}" "$CAPTURE_DIR/ur_capture/initialize_only.py" "$@"
