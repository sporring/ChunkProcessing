#!/bin/sh
set -eu
dir=benchmarks/layout/release
out=benchmarks/layout/build/release
lib=$(find "$out/rust/release" -name 'libchunkprocessing-*.rlib')
test -f "$lib"
rustc "@$out/deps.args" --edition=2021 -C opt-level=3 --extern "chunkprocessing=$lib" "$dir/extra.rs" -o "$out/extra"
cmake -S "$dir" -B "$out/extra-itk" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$out/extra-itk" --target extra-itk
