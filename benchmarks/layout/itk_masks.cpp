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
#include <stdexcept>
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
void measure(const std::string &op, const std::string &name, Filter &filter, const Pixel *ref) {
    using Clock = std::chrono::steady_clock;
    filter.SetNumberOfWorkUnits(1);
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

int main() {
    itk::MultiThreaderBase::SetGlobalMaximumNumberOfThreads(1);
    itk::MultiThreaderBase::SetGlobalDefaultNumberOfThreads(1);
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
        measure("threshold",name,*threshold,mask->GetBufferPointer());
        auto labels = itk::ConnectedComponentImageFilter<Mask,Labels>::New();
        labels->SetInput(mask);
        labels->SetFullyConnected(false);
        measure("labels",name,*labels,expected.data());
    }
}
