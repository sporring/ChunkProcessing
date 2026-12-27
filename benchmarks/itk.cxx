#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <itkBinaryThresholdImageFilter.h>
#include <itkConstantBoundaryCondition.h>
#include <itkConvolutionImageFilter.h>
#include <itkFlatStructuringElement.h>
#include <itkGrayscaleDilateImageFilter.h>
#include <itkGrayscaleErodeImageFilter.h>
#include <itkMultiThreaderBase.h>

using Input = itk::Image<uint16_t, 3>;
using Mask = itk::Image<uint8_t, 3>;
using Kernel = itk::FlatStructuringElement<3>;

void convolution(const std::string& op, size_t depth, const char* path, const char* output,
                 char** extra) {
    using Image = itk::Image<float, 3>;
    const size_t height = extra ? std::stoul(extra[0]) : depth;
    const size_t width = extra ? std::stoul(extra[1]) : depth;
    const size_t k = extra ? std::stoul(extra[2]) : 3;
    auto volume = Image::New();
    volume->SetRegions(Image::SizeType{{width, height, depth}});
    volume->Allocate();
    const auto bytes = volume->GetLargestPossibleRegion().GetNumberOfPixels() * sizeof(float);
    auto read = [&]() {
        std::ifstream in(path, std::ios::binary);
        in.exceptions(std::ios::badbit | std::ios::failbit);
        in.read(reinterpret_cast<char*>(volume->GetBufferPointer()), bytes);
        if (in.peek() != EOF) throw std::runtime_error("Extra input bytes");
    };
    auto write = [&](const Image* result) {
        std::ofstream out(output, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write(reinterpret_cast<const char*>(result->GetBufferPointer()), bytes);
        out.close();
    };
    auto kernel = Image::New();
    kernel->SetRegions(Image::SizeType{{k, k, k}});
    kernel->Allocate();
    if (extra) {
        std::ifstream in(extra[3], std::ios::binary);
        in.exceptions(std::ios::badbit | std::ios::failbit);
        auto* taps = kernel->GetBufferPointer();
        in.read(reinterpret_cast<char*>(taps), k*k*k*sizeof(float));
        std::reverse(taps, taps + k*k*k); // ConvolutionImageFilter reverses the kernel
    } else {
        kernel->FillBuffer(1.f / 32);
        kernel->GetBufferPointer()[13] = 6.f / 32;
    }
    itk::ConstantBoundaryCondition<Image> border;
    border.SetConstant(0.f);
    auto filter = itk::ConvolutionImageFilter<Image, Image, Image>::New();
    filter->SetInput(volume);
    filter->SetKernelImage(kernel);
    filter->SetBoundaryCondition(&border);
    filter->NormalizeOff();
    const bool io = op != "convolve";
    if (!io) read();
    for (int i = 0; i < 10; ++i) {
        const auto start = std::chrono::steady_clock::now();
        if (io) read();
        if (op == "copy") {
            write(volume);
        } else {
            volume->Modified();
            filter->Update();
            if (io) write(filter->GetOutput());
        }
        std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "ms " << elapsed.count() << '\n';
    }
    if (!io) write(filter->GetOutput());
}

template<class Filter>
void measure(Filter* filter, size_t side, const char* path, const char* output) {
    using Image = typename Filter::InputImageType;
    auto image = Image::New();
    const typename Image::SizeType size = {{side, side, side}};
    image->SetRegions(size);
    image->Allocate();
    const auto count = size[0] * size[1] * size[2];
    std::ifstream input(path, std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    input.read(reinterpret_cast<char*>(image->GetBufferPointer()), count * sizeof(typename Image::PixelType));
    filter->SetInput(image);
    for (int i = 0; i < 10; ++i) {
        image->Modified(); // Force recomputation on every Update.
        auto start = std::chrono::steady_clock::now();
        filter->Update();
        std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "ms " << elapsed.count() << '\n';
    }
    std::ofstream out(output, std::ios::binary);
    out.write(reinterpret_cast<const char*>(filter->GetOutput()->GetBufferPointer()), count);
    out.close();
    if (!out) throw std::runtime_error("Cannot write benchmark output");
}

int main(int argc, char** argv) {
    if (argc != 5 && argc != 9) return 1;
    itk::MultiThreaderBase::SetGlobalMaximumNumberOfThreads(1);
    const std::string op = argv[1];
    const auto n = std::stoul(argv[2]);
    if (op == "convolve" || op == "copy" || op == "convolve-io") {
        convolution(op, n, argv[3], argv[4], argc == 9 ? argv + 5 : nullptr);
    } else if (op == "threshold") {
        auto filter = itk::BinaryThresholdImageFilter<Input, Mask>::New();
        filter->SetLowerThreshold(128);
        filter->SetUpperThreshold(65535);
        filter->SetInsideValue(1);
        filter->SetOutsideValue(0);
        measure(filter.GetPointer(), n, argv[3], argv[4]);
    } else {
        Kernel kernel;
        kernel.SetRadius(1);
        for (size_t i = 0; i < kernel.Size(); ++i) {
            auto offset = kernel.GetOffset(i);
            kernel[i] = op == "erode"
                ? offset[0] <= 0 && offset[1] >= 0 && offset[2] <= 0
                : offset[0] >= 0 && offset[1] <= 0 && offset[2] >= 0;
        }
        auto run = [&](auto filter) {
            filter->SetKernel(kernel);
            filter->SetBoundary(0);
            measure(filter.GetPointer(), n, argv[3], argv[4]);
        };
        if (op == "dilate") run(itk::GrayscaleDilateImageFilter<Mask, Mask, Kernel>::New());
        else if (op == "erode") run(itk::GrayscaleErodeImageFilter<Mask, Mask, Kernel>::New());
        else return 1;
    }
}
