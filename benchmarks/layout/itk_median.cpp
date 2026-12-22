#include <itkMedianImageFilter.h>
#include <itkMultiThreaderBase.h>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>

int main() {
    using Image = itk::Image<float,3>;
    using Median = itk::MedianImageFilter<Image, Image>;
    using Clock = std::chrono::steady_clock;
    itk::MultiThreaderBase::SetGlobalMaximumNumberOfThreads(1);
    itk::MultiThreaderBase::SetGlobalDefaultNumberOfThreads(1);
    std::cerr << "ITK " << ITK_VERSION_STRING << std::endl;
    for (std::string name: {"ramp","uniform"}) {
        constexpr size_t n = 32*128*128;
        auto src = Image::New();
        src->SetRegions(Image::SizeType{{128,128,32}});
        src->Allocate();
        std::vector<float> expected(n);
        if (!std::ifstream(name+".raw",std::ios::binary).read(reinterpret_cast<char*>(src->GetBufferPointer()),4*n) ||
            !std::ifstream(name+".ref",std::ios::binary).read(reinterpret_cast<char*>(expected.data()),4*n)) return 1;
        auto filter = Median::New();
        filter->SetInput(src);
        filter->SetRadius(2);
        filter->SetNumberOfWorkUnits(1);
        for (int rep=0;rep<=6;++rep) {
            filter->Modified();
            auto start = Clock::now();
            filter->Update();
            auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            if (std::memcmp(expected.data(),filter->GetOutput()->GetBufferPointer(),4*n)) return 2;
            std::cout << name << ",ITK," << rep << "," << ns << std::endl;
        }
    }
}
