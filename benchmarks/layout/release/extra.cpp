#include <itkConnectedComponentImageFilter.h>
#include <itkMedianImageFilter.h>
#include <itkMultiThreaderBase.h>
#include <chrono>
#include <fstream>
#include <iostream>

template<class Filter>
void run(Filter &filter, size_t n, const char *input, const char *output, unsigned rounds) {
    using Image = typename Filter::InputImageType;
    auto image = Image::New();
    image->SetRegions(typename Image::SizeType{{n,n,n}});
    image->Allocate();
    if (!std::ifstream(input,std::ios::binary).read(reinterpret_cast<char *>(image->GetBufferPointer()),
            n*n*n*sizeof(typename Image::PixelType))) throw std::runtime_error(input);
    filter.SetInput(image);
    filter.SetNumberOfWorkUnits(1);
    std::cout << "work_units " << filter.GetNumberOfWorkUnits() << std::endl;
    for (unsigned rep=0; rep<rounds; ++rep) {
        filter.Modified();
        auto start=std::chrono::steady_clock::now();
        filter.Update();
        auto delta=std::chrono::steady_clock::now()-start;
        std::cout << "ms " << std::chrono::duration<double,std::milli>(delta).count() << std::endl;
    }
    if (!std::ofstream(output,std::ios::binary).write(
          reinterpret_cast<const char *>(filter.GetOutput()->GetBufferPointer()),4*n*n*n))
        throw std::runtime_error(output);
}

int main(int argc, char **argv) {
    if (argc!=6) return 1;
    itk::MultiThreaderBase::SetGlobalMaximumNumberOfThreads(1);
    itk::MultiThreaderBase::SetGlobalDefaultNumberOfThreads(1);
    auto n=std::stoul(argv[2]), rounds=std::stoul(argv[5]);
    if (std::string(argv[1])=="median") {
        using F = itk::Image<float,3>;
        auto filter=itk::MedianImageFilter<F,F>::New();
        filter->SetRadius(2);
        run(*filter,n,argv[3],argv[4],rounds);
    } else {
        auto filter=itk::ConnectedComponentImageFilter<itk::Image<uint8_t,3>,itk::Image<int32_t,3>>::New();
        filter->SetFullyConnected(false);
        run(*filter,n,argv[3],argv[4],rounds);
    }
}
