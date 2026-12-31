// One ITK child per side and launch, using ITK's packed, preserving FFT filters.
#include <itkConfigure.h>
#ifndef ITK_USE_FFTWF
#error The manuscript FFT control requires ITK built with single-precision FFTW.
#endif
#include <itkFFTWRealToHalfHermitianForwardFFTImageFilter.h>
#include <itkFFTWHalfHermitianToRealInverseFFTImageFilter.h>
#include <itkMultiThreaderBase.h>
#include <itkVersion.h>
#include <chrono>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using Image = itk::Image<float, 3>;
using Spectrum = itk::Image<std::complex<float>, 3>;
using Forward = itk::FFTWRealToHalfHermitianForwardFFTImageFilter<Image, Spectrum>;
using Inverse = itk::FFTWHalfHermitianToRealInverseFFTImageFilter<Spectrum, Image>;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
static_assert(sizeof(Spectrum::PixelType) == 8);

int main(int argc, char **argv) try {
    if (argc != 3) throw std::runtime_error("expected side and fixture directory");
    const auto n = std::stoul(argv[1]);
    if (n != 16 && n != 256 && n != 512) throw std::runtime_error("unexpected side");
    const std::string path = std::string(argv[2]) + "/";
    itk::MultiThreaderBase::SetGlobalMaximumNumberOfThreads(1);
    itk::MultiThreaderBase::SetGlobalDefaultNumberOfThreads(1);
    itk::FFTWGlobalConfiguration::SetReadWisdomCache(false);
    itk::FFTWGlobalConfiguration::SetWriteWisdomCache(false);
    auto input = Image::New();
    const Image::SizeType size = {{n,n,n}}, packed = {{n/2+1,n,n}};
    input->SetRegions(size);
    input->Allocate();
    input->ReleaseDataFlagOff();
    std::ifstream file(path+"input", std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(input->GetBufferPointer()), n*n*n*sizeof(float))
        || file.peek() != EOF) throw std::runtime_error("invalid input");
    std::cout << std::setprecision(17) << "ITK " << itk::Version::GetITKVersion()
              << " " << fftwf_version << " FFTW_ESTIMATE work_units 1\n";
    for (int visit = 0; visit < 4; ++visit) {
        auto forward = Forward::New();
        auto inverse = Inverse::New();
        forward->SetPlanRigor(FFTW_ESTIMATE);
        inverse->SetPlanRigor(FFTW_ESTIMATE);
        forward->SetNumberOfWorkUnits(1);
        inverse->SetNumberOfWorkUnits(1);
        forward->SetInput(input);
        auto *spectrum = forward->GetOutput();
        spectrum->ReleaseDataFlagOff();
        inverse->SetInput(spectrum);
        inverse->SetActualXDimensionIsOdd(false);
        if (itk::MultiThreaderBase::GetGlobalDefaultNumberOfThreads() != 1 ||
            forward->GetNumberOfWorkUnits() != 1 || inverse->GetNumberOfWorkUnits() != 1)
            throw std::runtime_error("ITK worker count");
        const auto start = Clock::now();
        forward->Update();
        const auto mid = Clock::now();
        inverse->Update();
        const auto end = Clock::now();

        auto *output = inverse->GetOutput();
        if (spectrum->GetBufferedRegion().GetSize() != packed ||
            output->GetBufferedRegion().GetSize() != size ||
            output->GetBufferPointer() == input->GetBufferPointer())
            throw std::runtime_error("incorrect ITK output layout");
        double diff = 0, norm = 0;
        for (size_t i = 0; i < n*n*n; ++i) {
            const float ref = float((71*(i/(n*n)) + 137*(i%(n*n))) % 503) / 503.f - 0.5f;
            if (input->GetBufferPointer()[i] != ref) throw std::runtime_error("input changed");
            const double e = double(output->GetBufferPointer()[i]) - ref;
            diff += e*e;
            norm += double(ref)*ref;
        }
        std::cout << "pair " << visit << " " << Ms(mid-start).count() << " "
                  << Ms(end-mid).count() << " " << std::sqrt(diff/norm) << std::endl;
        if (visit == 3) {
            std::ofstream out(path+"output", std::ios::binary);
            out.write(reinterpret_cast<const char *>(spectrum->GetBufferPointer()),
                      spectrum->GetBufferedRegion().GetNumberOfPixels()*sizeof(Spectrum::PixelType));
            out.close();
            if (!out) throw std::runtime_error("cannot save ITK spectrum");
        }
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
