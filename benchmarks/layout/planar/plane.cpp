// ITK owns all output storage. Each update must really execute.
#include <itkBinaryThresholdImageFilter.h>
#include <itkConstantBoundaryCondition.h>
#include <itkConnectedComponentImageFilter.h>
#include <itkConvolutionImageFilter.h>
#include <itkFFTWRealToHalfHermitianForwardFFTImageFilter.h>
#include <itkFFTWHalfHermitianToRealInverseFFTImageFilter.h>
#include <itkFlatStructuringElement.h>
#include <itkGrayscaleDilateImageFilter.h>
#include <itkMedianImageFilter.h>
#include <itkVersion.h>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
using namespace std::chrono;
using Clock = steady_clock;
using F = itk::Image<float,2>;
using B = itk::Image<uint8_t,2>;
using U = itk::Image<uint16_t,2>;
using I = itk::Image<int32_t,2>;
using C = itk::Image<std::complex<float>,2>;

template<class Image>
auto read(size_t n) {
    auto a = Image::New();
    a->SetRegions(typename Image::SizeType{{n,n}});
    a->Allocate();
    if (!std::ifstream("input", std::ios::binary).read(
        reinterpret_cast<char*>(a->GetBufferPointer()), n*n*sizeof(typename Image::PixelType)))
        throw std::runtime_error("input");
    a->ReleaseDataFlagOff();
    return a;
}
template<class Image>
void save(Image* out, const std::string& path="output") {
    std::ofstream f(path,std::ios::binary);
    f.write(reinterpret_cast<const char*>(out->GetBufferPointer()),
            out->GetBufferedRegion().GetNumberOfPixels()*sizeof(typename Image::PixelType));
    f.close();
    if (!f) throw std::runtime_error("output");
}
template<class Filter>
void apply(Filter* op, size_t n, int visits) {
    auto a=read<typename Filter::InputImageType>(n);
    op->SetInput(a);
    op->SetNumberOfWorkUnits(1);
    std::ofstream log("times");
    for(int i=0;i<visits;++i) {
        a->Modified();
        auto t=Clock::now();
        op->Update();
        auto dt=Clock::now()-t;
        log<<duration_cast<nanoseconds>(dt).count()<<'\n';
    }
    save(op->GetOutput());
}
void fft(size_t n) {
    auto a=read<F>(n);
    itk::FFTWGlobalConfiguration::SetReadWisdomCache(false);
    itk::FFTWGlobalConfiguration::SetWriteWisdomCache(false);
    std::cout << fftwf_version << " FFTW_ESTIMATE\n";
    std::ofstream log("times");
    for(int i=1;i<=4;++i) {
        auto f=itk::FFTWRealToHalfHermitianForwardFFTImageFilter<F,C>::New();
        auto g=itk::FFTWHalfHermitianToRealInverseFFTImageFilter<C,F>::New();
        f->SetPlanRigor(FFTW_ESTIMATE);
        g->SetPlanRigor(FFTW_ESTIMATE);
        f->SetNumberOfWorkUnits(1);
        g->SetNumberOfWorkUnits(1);
        f->SetInput(a);
        f->GetOutput()->ReleaseDataFlagOff();
        g->SetInput(f->GetOutput());
        g->SetActualXDimensionIsOdd(false);
        auto t=Clock::now();
        f->Update();
        auto mid=Clock::now();
        g->Update();
        auto end=Clock::now();
        log<<duration_cast<nanoseconds>(mid-t).count()<<' '
           <<duration_cast<nanoseconds>(end-mid).count()<<'\n';
        save(g->GetOutput(),"back"+std::to_string(i));
        if(i==4) save(f->GetOutput());
    }
}
int main(int argc,char** argv) {
    if(argc!=3) return 1;
    itk::MultiThreaderBase::SetGlobalMaximumNumberOfThreads(1);
    itk::MultiThreaderBase::SetGlobalDefaultNumberOfThreads(1);
    std::cout<<"ITK "<<itk::Version::GetITKVersion()<<'\n';
    const std::string op=argv[1];
    size_t n=std::stoul(argv[2]);
    if(op=="fft") fft(n);
    else if(op=="conv") {
        auto k=F::New();
        k->SetRegions(F::SizeType{{3,3}});
        k->Allocate();
        k->FillBuffer(1.f/32);
        k->GetBufferPointer()[4]=6.f/32;
        itk::ConstantBoundaryCondition<F> border;
        border.SetConstant(0.f);
        auto f=itk::ConvolutionImageFilter<F,F,F>::New();
        f->SetKernelImage(k);
        f->NormalizeOff();
        f->SetBoundaryCondition(&border);
        apply(f.GetPointer(),n,10);
    } else if(op=="disk") {
        using K=itk::FlatStructuringElement<2>;
        auto f=itk::GrayscaleDilateImageFilter<B,B,K>::New();
        f->SetKernel(K::Cross(K::RadiusType{{1,1}}));
        f->SetBoundary(0);
        apply(f.GetPointer(),n,10);
    } else if(op.find("median")==0) {
        auto f=itk::MedianImageFilter<F,F>::New();
        f->SetRadius(2);
        apply(f.GetPointer(),n,7);
    } else if(op.find("labels")==0) {
        auto f=itk::ConnectedComponentImageFilter<B,I>::New();
        f->SetFullyConnected(false);
        apply(f.GetPointer(),n,7);
    } else if(op.find("u16")==0) {
        auto f=itk::BinaryThresholdImageFilter<U,B>::New();
        f->SetLowerThreshold(128);
        f->SetInsideValue(1);
        f->SetOutsideValue(0);
        apply(f.GetPointer(),n,10);
    } else if(op.find("threshold")==0) {
        auto f=itk::BinaryThresholdImageFilter<F,B>::New();
        f->SetLowerThreshold(std::nextafter(op=="threshold-ramp"?127.f:.125f, INFINITY));
        f->SetInsideValue(1);
        f->SetOutsideValue(0);
        apply(f.GetPointer(),n,7);
    } else return 2;
}
