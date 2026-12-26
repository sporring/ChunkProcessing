#!/bin/bash
# Optional control using the binaries still present at the recorded paths.
set -euo pipefail
cd "$(dirname "$0")/../.."
work="$PWD/target/stack-regressions"
for v in dec22 dec26; do
    if [[ $v == dec22 ]]; then sourceDir=fft; rev=v0.1.0; else sourceDir=lmip-20aa80f/host; rev=HEAD; fi
    from="../stackProcessing/tmp/$sourceDir/bin/StackProcessing.Benchmarks/release"
    dest="$work/$v/bin/probe"
    mkdir -p "$dest"
    cp "$work/$rev/bin/probe"/Probe.{dll,deps.json,runtimeconfig.json} "$dest"
    cp "$from"/{ChunkProcessing.dll,libchunkprocessing_ffi.dylib} "$dest"
done
