#!/bin/sh
set -eu
[ "$(uname -s)" = Darwin ] || { echo "Use the launcher for this OS." >&2; exit 1; }
exec python3 -B "$(dirname "$0")/probe.py" "$@"
