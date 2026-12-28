#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
set -euo pipefail
cd "$(dirname "$0")/../.."
d="$PWD/target/fields"
out=${1:-"$d/results"}
base=9f1ff53a0c30f80c38b2929b1a54f7c03002729c
lib=libchunkprocessing_ffi.dylib
export DOTNET_TieredCompilation=0 DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 CARGO_PROFILE_RELEASE_STRIP=none
unset CHUNKPROCESSING_LIB
mkdir -p "$d"
mkdir "$out"
if [[ ${2:-} != --built ]]; then
    mkdir -p "$d/base"
    git archive "$base" crates Cargo.toml Cargo.lock | tar xf - -C "$d/base"
    cargo build --locked --release --manifest-path "$d/base/Cargo.toml" -p chunkprocessing-ffi
    cargo build --locked --release -p chunkprocessing-ffi
    dotnet build benchmarks/fields/Fields.fsproj -c Release --artifacts-path "$d/artifacts" -o "$d/bench" -p:NuGetAudit=false -p:UseSharedCompilation=false --disable-build-servers
    cp "target/release/$lib" "$d/bench/"
    mkdir -p "$d/old"
    cp "$d/bench/"*.{dll,json} "$d/old/"
    cp "$d/base/target/release/$lib" "$d/old/"
fi
{
    date -u
    git rev-parse HEAD
    git diff --shortstat
    echo "Same-type baseline $base"
    uname -smr
    sw_vers
    rustc -V
    dotnet --version
    dotnet --list-runtimes | cut -d' ' -f1-2
    pmset -g batt | head -1
    pmset -g custom | grep lowpowermode
    (cd "$d" && shasum -a 256 "bench/$lib" "old/$lib" bench/{Fields,ChunkProcessing}.dll)
} > "$out/host.txt"
for i in 0 1 2; do
    dotnet "$d/bench/Fields.dll" "$i" > "$out/run-$i.csv"
    order="old bench"
    if [[ $i == 1 ]]; then order="bench old"; fi
    for build in $order; do
        dotnet "$d/$build/Fields.dll" "$i" --same > "$out/$build-$i.csv"
    done
done
pmset -g batt | head -1 >> "$out/host.txt"
date -u >> "$out/host.txt"
python3 benchmarks/fields/summarize.py "$out"
