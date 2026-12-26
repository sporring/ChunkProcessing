#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=target/stack-regressions
cargo build --release --locked -p chunkprocessing-ffi
dotnet build benchmarks/stack-regressions/Binding.fsproj -c Release --artifacts-path "$work/managed" -p:NuGetAudit=false -p:UseSharedCompilation=false
host="$work/managed/bin/Binding/release"
cp target/release/libchunkprocessing_ffi.dylib "$host/"
shasum -a 256 "$host"/{Binding.dll,ChunkProcessing.dll,libchunkprocessing_ffi.dylib}
