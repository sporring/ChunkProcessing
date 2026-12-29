#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work="$PWD/target/stack-regressions"
for rev in v0.1.0 HEAD; do
    dest="$work/$rev"
    if [[ -d "$dest" ]]; then
        echo "Use a fresh target/stack-regressions directory to avoid mixing revisions." >&2
        exit 1
    fi
    mkdir -p "$dest"
    ref="$rev"
    if [[ $rev == HEAD ]]; then ref="${CANDIDATE:-HEAD}"; fi
    git rev-parse "$ref" > "$dest/revision"
    git archive "$ref" Cargo.toml Cargo.lock crates bindings/dotnet | tar xf - -C "$dest"
    (
        cd "$dest"
        cargo build --locked --release -p chunkprocessing-ffi
        dotnet build bindings/dotnet/ChunkProcessing.csproj -c Release -o host -p:NuGetAudit=false
        cp target/release/libchunkprocessing_ffi.dylib host/
    )
done
for rev in v0.1.0 HEAD; do
    dest="$work/$rev"
    cp benchmarks/stack-regressions/Probe.cs* "$dest/"
    (cd "$dest" && dotnet build Probe.csproj -c Release -o bin/probe -p:NuGetAudit=false)
    cp "$dest/host/libchunkprocessing_ffi.dylib" "$dest/bin/probe/"
done
python3 -B benchmarks/rustc_deps.py "$work/deps.args"
rustc "@$work/deps.args" --edition 2021 -O --crate-type rlib --crate-name chunkprocessing "$work/HEAD/crates/chunkprocessing/src/lib.rs" -o "$work/libchunkprocessing.rlib"
rustc "@$work/deps.args" --edition 2021 -O benchmarks/stack-regressions/slabs.rs --extern chunkprocessing="$work/libchunkprocessing.rlib" -o "$work/slabs"
"$work/slabs" oracle
python3 benchmarks/stack-regressions/reference.py
dotnet build "$work/fsharp/Local.fsproj" -c Release -p:NuGetAudit=false -p:UseSharedCompilation=false
