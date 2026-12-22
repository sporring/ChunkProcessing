#include <itkBinaryThresholdImageFilter.h>
#include <itkConnectedComponentImageFilter.h>
#include <itkMultiThreaderBase.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Image = itk::Image<float, 3>;
using Mask = itk::Image<uint8_t, 3>;
using Labels = itk::Image<int32_t, 3>;
constexpr size_t n = 32 * 128 * 128;

template<class T>
void load(const std::string &filename, T *out) {
    if (!std::ifstream(filename, std::ios::binary).read(reinterpret_cast<char *>(out), sizeof(T) * n))
        throw std::runtime_error(filename);
}

template<class Filter, class Pixel>
void measure(const std::string &op, const std::string &name, Filter &filter,
             const Pixel *ref, bool defaults = false) {
    using Clock = std::chrono::steady_clock;
    if (!defaults) filter.SetNumberOfWorkUnits(1);
    if (op == "threshold_threads")
        std::cerr << name << " configured threads "
                  << filter.GetMultiThreader()->GetMaximumNumberOfThreads()
                  << " work units " << filter.GetNumberOfWorkUnits() << std::endl;
    for (int rep = 0; rep <= 6; ++rep) {
        filter.Modified();
        auto start = Clock::now();
        filter.Update();
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        if (!std::equal(ref, ref+n, filter.GetOutput()->GetBufferPointer()))
            throw std::runtime_error("Incorrect "+op+" output");
        std::cout << op << "," << name << ",ITK," << rep << "," << ns << std::endl;
    }
}

int main(int argc, char **argv) {
    const std::string mode = argc == 2 ? argv[1] : "";
    const bool defaults = mode == "--default-threads";
    const bool threadTest = defaults || mode == "--one-thread";
    if (argc > 2 || (argc == 2 && !threadTest && mode != "--original-first"
                    && mode != "--permuted-first"))
        throw std::invalid_argument("Unknown ITK control mode");
    if (!defaults) {
        itk::MultiThreaderBase::SetGlobalMaximumNumberOfThreads(1);
        itk::MultiThreaderBase::SetGlobalDefaultNumberOfThreads(1);
    }
    for (std::string name: {"ramp", "uniform"}) {
        auto src = Image::New();
        auto mask = Mask::New();
        src->SetRegions(Image::SizeType{{128,128,32}});
        mask->SetRegions(src->GetLargestPossibleRegion());
        src->Allocate();
        mask->Allocate();
        std::vector<int32_t> expected(n);
        load(name+".raw",src->GetBufferPointer());
        load(name+".mask",mask->GetBufferPointer());
        load(name+".labels",expected.data());
        auto threshold = itk::BinaryThresholdImageFilter<Image, Mask>::New();
        threshold->SetInput(src);
        threshold->SetLowerThreshold(std::nextafter(name=="ramp" ? 127.f : 0.125f, std::numeric_limits<float>::infinity()));
        threshold->SetInsideValue(1);
        threshold->SetOutsideValue(0);
        if (threadTest) {
            measure("threshold_threads", name, *threshold, mask->GetBufferPointer(), defaults);
            continue;
        }
        if (!mode.empty()) {
            // Only reorder the fixtures. Both measurements use the same ITK filter.
            auto *pixels = src->GetBufferPointer();
            auto *ref = mask->GetBufferPointer();
            const std::vector<float> raw(pixels, pixels + n);
            const std::vector<uint8_t> original(ref, ref + n);
            std::vector<size_t> order(n);
            std::iota(order.begin(), order.end(), 0);
            if (name == "ramp")
                std::shuffle(order.begin(), order.end(), std::mt19937(42));
            else
                std::sort(order.begin(), order.end(),
                          [&](size_t a, size_t b) { return raw[a] < raw[b]; });
            for (bool permuted : {mode == "--permuted-first", mode != "--permuted-first"}) {
                for (size_t j = 0; j < n; ++j) {
                    size_t i = permuted ? order[j] : j;
                    pixels[j] = raw[i];
                    ref[j] = original[i];
                }
                src->Modified();
                measure("threshold_order", name + (permuted ? "_reordered" : ""), *threshold, ref);
            }
            continue;
        }
        measure("threshold",name,*threshold,mask->GetBufferPointer());
        auto labels = itk::ConnectedComponentImageFilter<Mask,Labels>::New();
        labels->SetInput(mask);
        labels->SetFullyConnected(false);
        measure("labels",name,*labels,expected.data());
    }
}
