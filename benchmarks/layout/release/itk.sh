#!/bin/sh
set -eu
# From repository root. Only change ITK concurrency and report the setting.
out=benchmarks/layout/build/release
mkdir -p "$out/source"
cp benchmarks/CMakeLists.txt "$out/source/"
sed '/filter->SetInput(/a\
    filter->SetNumberOfWorkUnits(1);\
    std::cerr << "work_units " << filter->GetNumberOfWorkUnits() << std::endl;
' benchmarks/itk.cxx > "$out/source/itk.cxx"
cmake -S "$out/source" -B "$out/single" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$out/single" --target cp-itk
mkdir -p "$out/itk"
cp "$out/single/cp-itk" "$out/itk/cp-itk"
