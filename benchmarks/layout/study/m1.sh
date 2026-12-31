#!/bin/sh
# Use an optional project-local tool cache on this Mac, or the user's PATH.
set -eu
cd "$(dirname "$0")/../../.."
tools="$PWD/target/manuscript-tools"
if [ -x "$tools/rust/bin/rustc" ]; then
    export PATH="$tools/rust/bin:$PATH"
    export CARGO_HOME="$tools/cargo"
    export DYLD_FALLBACK_LIBRARY_PATH="$tools/rust/lib"
fi
if [ -x "$tools/venv/bin/python3" ]; then
    export PATH="$tools/venv/bin:$PATH"
fi
exec caffeinate -i python3 -B benchmarks/layout/study/run.py "$@"
