// read the npy file and test 3D fourier transform

#include<cufft.h>
#include<time.h>
#include<stdio.h>

#include <cnpy.h>
#include <math.h>
#include <iostream>
#include <stdio.h>

#include<openmatlab>
#include"test_fft_LCT.cuh"

using namespace oml;

/// <summary>
/// Define a psf function for diffraction
/// </summary>
/// <param name="N">scanning point counts in X axis(or in Y axis)</param>
/// <param name="M">the number of time bins</param>
/// <param name="slope"></param>
/// <returns>[2M,2N,2N] matrix</returns>
template<typename T>
Matrix<T, 3> definePsf(int N, int M, T slope)
{
    // Define PSF
    Matrix<T, 3> psf = zeros<T>(2 * M, 2 * N, 2 * N, true);

    int dimx = 2 * N;
    int dimz = 2 * M > 1024 ? 1024 : 2 * M;
    psf_kernel << <dim3(dimx, dimx), dimz >> > (psf.get_ptr(), M, N, slope);
    CheckCudaStatus(cudaGetLastError());

    /*Matrix<double, -1> test00 =psf(ALL,0 , 1);
    test00.to("cpu");
    std::cout << test00 << std::endl;
    exit(0);*/

    Matrix<T, 3> temp = repmat(min(psf, 1), { 2 * M,1,1 });
    psf = (psf == temp); //repmat(A, m, n)
    Matrix<T, -1> tmp = psf(ALL, N, N); //explicit type conversion
    psf = psf / sum(tmp);
    // std::cout << sum(tmp)<<std::endl;//1
    // std::cout << norm(psf) << std::endl;//
    psf = psf / norm(psf);
    psf = circleshift(psf, { 0,N,N });
    return psf;
}

extern "C" void test_LCT()
{
    // 1.读取npy数据
    typedef  uint16_t data_t;
    cnpy::NpyArray arr = cnpy::npy_load("./data/data_resolution_chart_40cm.npy");//"E:/Study/GPU-programming/test_LCT/data/data_resolution_chart_40cm.npy"
    data_t* ptr = arr.data<data_t>();
    int NX = 64;
    int NY = 64;
    int NZ = 2048;
    // rect_data是64*64*2048，64*64个扫描点，时序上2048个结果

    double* data_ptr = (double*)malloc(sizeof(double) * NX * NY * NZ);
    for (int i = 0; i < NX * NY * NZ; i++) {
        data_ptr[i] = (double)ptr[i];
    }

    // 2.进行LCT预处理
    double bin_resolution = 4e-12; //Native bin resolution for SPAD is 4 ps
    double c = 3e8; //Speed of light (meters per second)

    bool isbackprop = 0;// Toggle backprojection
    bool isdiffuse = 0;// Toggle diffuse reflection
    int K = 2;// Downsample data to (4 ps) * 2^K = 16 ps for K = 2
    double snr = 0.8;//SNR value
    int z_trim = 600;// Set first 600 bins to zero,去掉直流分量
    double width = 0.2;

    int z_offset = 350;
    double range = NZ * c * bin_resolution; //Maximum range for histogram

    int M = NZ;// 时间bin的长度
    int N = NX;// X(或Y)方向采样点的数目

    M = 32;// 因为显存会超出，所以只能这样让M=64
    // 构造GPU张量，并且剔除最开始的直流信号
    // matlab存储的方式，表面上给出的形状是[64,64,2048]，不过实际上是[2048,64,64]的数组
    Matrix<double, 3> rect_data(data_ptr + N * N * z_trim, M, N, N, false, false);//in_gpu=false, need_copy=false
    rect_data.to("gpu");
    free(data_ptr);

    clock_t start, end;
    start = clock();
    // Define NLOS blur kernel 
    Matrix<double, 3> psf = definePsf(N, M, width / range);// psf是[M,N,N], width/range=0.0813802

    //// debug
    //Matrix<double, 1> psf1 = psf(1,0, ALL);
    //psf1.to("cpu");
    //for (int i = 0; i < 128; i++)
    //{
    //    std::cout << psf1[i]<< std::endl;
    //}
    //return;

    end = clock();
    std::cout << "LCT run time: " << (end - start - 0.0) / CLK_TCK << std::endl;

    start = clock();

    // Compute inverse filter of NLOS blur kernel
    Matrix<cuDoubleComplex, 3> fpsf = fft(psf);// psf是三维数组，这里沿着每个维度计算傅里叶变换
    // 使用实数到复数的傅里叶变换，和原来的结果有一些不同，但不会影响最后结果
    //// debug
    //Matrix<cuDoubleComplex, 1> psf1 = fpsf(1, 0, ALL);
    //psf1.to("cpu");
    //for (int i = 0; i < 128; i++)
    //{
    //    std::cout << psf1[i].x << "+" << psf1[i].y << "i" << std::endl;
    //}
    //return;

    wiener_kernel << <dim3(2 * N, 2 * N), 1024 >> > (fpsf.get_ptr(), M, N, snr);

    end = clock();
    std::cout << "LCT run time: " << (end - start - 0.0) / CLK_TCK << std::endl;

    psf.release();

    // Define volume representing voxel distance from wall
    start = clock();

    std::cout << "Inverting..." << std::endl;

    // Step 1: Scale radiometric component
    Matrix<double, 3> data = zeros<double>(M, N, N);
    scale_z_kernel << <dim3(N, N), M >> > (data.get_ptr(), rect_data.get_ptr(), M, N);
    rect_data.release();

    // Step 2: Resample time axis and pad result
    // time: 0s
    Matrix<double, 3> tdata = zeros<double>(M, N, N, true);

    LCT_kernel << <256, BLOCK_NUM >> > (data.get_ptr(), tdata.get_ptr(), M, N);
    data.release();

    //// Debug
    //Matrix<double, 1> tmp2 = tdata(0, ALL, 0);
    //tmp2.to("cpu");
    //for (int i = 0; i < N; i++)
    //{
    //    std::cout << tmp2[i] << std::endl; //
    //}

    // Step 3: Convolve with inverse filter and unpad result
    Matrix<double, 3> tdata2 = zeros<double>(2 * M, 2 * N, 2 * N, true);// 两倍大小，为了和invpsf大小匹配上
    tdata2(span(0, M - 1), span(0, N - 1), span(0, N - 1)) = tdata;
    tdata.release();

    Matrix<double, 3> tol = ifft_c2r(fft(tdata2) * fpsf);
    tdata2.release();

    ////Debug
    //Matrix<double, 1> tmp3 = tol(0, ALL, 0);
    //tmp3.to("cpu");
    //for (int i = 0; i < N; i++)
    //{
    //    std::cout << tmp3[i] << std::endl; //
    //}

    Matrix<double, 3> tol2 = tol(span(0, M - 1), span(0, N - 1), span(0, N - 1));
    tol.release();

    // Step 4: Resample depth axis and clamp results
    Matrix<double, 3> vol = zeros<double>(M, N, N, true);

    iLCT_kernel << <256, BLOCK_NUM >> > (tol2.get_ptr(), vol.get_ptr(), M, N);
    Matrix<double, 3> result = less_than(vol, 0.0);
    end = clock();
    std::cout << "LCT run time: " << (end - start - 0.0) / CLK_TCK << std::endl;

    //Debug
    Matrix<double, 1> tmp = result(0, ALL, 0);
    tmp.to("cpu");
    for (int i = 0; i < N; i++)
    {
        std::cout << tmp[i] << std::endl; // 1.77641e-05, 2.30505e-05, 3.34347e-06, 7.86551e-07
    }
}

extern "C" void test()
{
    // 1.读取npy数据
    typedef  float data_t;
    typedef cuComplex complex_t;

    cnpy::NpyArray arr = cnpy::npy_load("./data/signal2.npy");
    float* ptr = arr.data<float>();
    int NX = 32;
    int NY = 32;
    int NZ = 512;

    data_t* data_ptr = (data_t*)malloc(sizeof(data_t) * NX * NY * NZ);
    memcpy(data_ptr, ptr, sizeof(data_t) * NX*NY*NZ);

    // 2.进行LCT预处理
    double bin_resolution = 1e-11; //Native bin resolution for SPAD is 4 ps
    data_t c = 3e8; //Speed of light (meters per second)
    data_t snr = 0.8;//SNR value
    data_t width = 0.35;

    data_t range = NZ * c * bin_resolution; //Maximum range for histogram

    int M = NZ;// 时间bin的长度
    int N = NX;// X(或Y)方向采样点的数目

    Matrix<data_t, 3> rect_data(data_ptr, M,N,N,false, false);//in_gpu=false, need_copy=false
    rect_data.to("gpu");
    
    free(data_ptr);

    clock_t start, end;
    start = clock();
    // Define NLOS blur kernel 
    Matrix<data_t, 3> psf = definePsf(N, M, width / range);// psf是[M,N,N], width/range=0.0813802

    //// debug
    //Matrix<data_t, 1> psf1 = psf(1,0, ALL);
    //psf1.to("cpu");
    //for (int i = 0; i < N; i++)
    //{
    //    std::cout << psf1[i]<< std::endl;
    //}
    //return;

    end = clock();
    std::cout << "LCT run time: " << (end - start - 0.0) / CLK_TCK << std::endl;

    start = clock();

    // Compute inverse filter of NLOS blur kernel
    Matrix<complex_t, 3> fpsf = fft(psf);// psf是三维数组，这里沿着每个维度计算傅里叶变换
    // 使用实数到复数的傅里叶变换，和原来的结果有一些不同，但不会影响最后结果
    //// debug
    //Matrix<cuDoubleComplex, 1> psf1 = fpsf(1, 0, ALL);
    //psf1.to("cpu");
    //for (int i = 0; i < 128; i++)
    //{
    //    std::cout << psf1[i].x << "+" << psf1[i].y << "i" << std::endl;
    //}
    //return;

    wiener_kernel << <dim3(2 * N, 2 * N), 1024 >> > (fpsf.get_ptr(), M, N, snr);

    end = clock();
    std::cout << "LCT run time: " << (end - start - 0.0) / CLK_TCK << std::endl;

    psf.release();

    // Define volume representing voxel distance from wall
    start = clock();

    std::cout << "Inverting..." << std::endl;

    // Step 1: Scale radiometric component
    Matrix<data_t, 3> data = zeros<data_t>(M, N, N);
    scale_z_kernel << <dim3(N, N), M >> > (data.get_ptr(), rect_data.get_ptr(), M, N);

    // Step 2: Resample time axis and pad result
    // time: 0s
    Matrix<data_t, 3> tdata = zeros<data_t>(M, N, N, true);

    LCT_kernel << <256, BLOCK_NUM >> > (data.get_ptr(), tdata.get_ptr(), M, N);
    data.release();

    /*Matrix<data_t, -1> tmp2 = tdata(span(100,119), 14, 14);
    tmp2.to("cpu");
    std::cout << tmp2 << std::endl;
    return;*/

    // Step 3: Convolve with inverse filter and unpad result
    Matrix<data_t, 3> tdata2 = zeros<data_t>(2 * M, 2 * N, 2 * N, true);// 两倍大小，为了和invpsf大小匹配上
    tdata2(span(0, M - 1), span(0, N - 1), span(0, N - 1)) = tdata;
    tdata.release();

    Matrix<data_t, 3> tol = ifft_c2r(fft(tdata2) * fpsf);
    tdata2.release();

    ////Debug
    //Matrix<data_t, 1> tmp3 = tol(0, ALL, 0);
    //tmp3.to("cpu");
    //for (int i = 0; i < N; i++)
    //{
    //    std::cout << tmp3[i] << std::endl; //
    //}

    Matrix<data_t, 3> tol2 = tol(span(0, M - 1), span(0, N - 1), span(0, N - 1));
    tol.release();

    // Step 4: Resample depth axis and clamp results
    Matrix<data_t, 3> vol = zeros<data_t>(M, N, N, true);

    iLCT_kernel << <256, BLOCK_NUM >> > (tol2.get_ptr(), vol.get_ptr(), M, N);
    Matrix<data_t, 3> result = less_than(vol, 0.0f);
    end = clock();
    std::cout << "LCT run time: " << (end - start - 0.0) / CLK_TCK << std::endl;

    //Debug
    Matrix<data_t, 1> tmp = result(0, ALL, 0);
    tmp.to("cpu");
    for (int i = 0; i < N; i++)
    {
        std::cout << tmp[i] << std::endl; //
    }
}


extern "C" void test_PF()
{
    // 1.读取npy数据
    typedef  uint16_t data_t;
    cnpy::NpyArray arr = cnpy::npy_load("./data/data_exit_sign.npy");
    data_t* ptr = arr.data<data_t>();
    int NX = 64;
    int NY = 64;
    int NZ = 2048;
    // rect_data是64*64*2048，64*64个扫描点，时序上2048个结果

    double* data_ptr = (double*)malloc(sizeof(double) * NX * NY * NZ);
    for (int i = 0; i < NX * NY * NZ; i++) {
        data_ptr[i] = (double)ptr[i];
    }

    // 2.进行LCT预处理
    double bin_resolution = 4e-12; //Native bin resolution for SPAD is 4 ps
    double c = 3e8; //Speed of light (meters per second)

    bool isbackprop = 0;// Toggle backprojection
    bool isdiffuse = 0;// Toggle diffuse reflection
    int K = 2;// Downsample data to (4 ps) * 2^K = 16 ps for K = 2
    double snr = 0.8;//SNR value
    int z_trim = 600;// Set first 600 bins to zero,去掉直流分量
    double width = 0.2;

    int z_offset = 350;
    double range = NZ * c * bin_resolution; //Maximum range for histogram
    double depth = 0.8;
    int sampling_coeff = 3;

    int M = NZ;// 时间bin的长度
    int N = NX;// X(或Y)方向采样点的数目

    M = 32;// 因为显存会超出，所以只能这样让M=64
    // 构造GPU张量，并且剔除最开始的直流信号
    // matlab存储的方式，表面上给出的形状是[64,64,2048]，不过实际上是[2048,64,64]的数组
    Matrix<double, 3> rect_data(data_ptr + N * N * z_trim, M, N, N, false, false);//in_gpu=false, need_copy=false
    rect_data.to("gpu");
    free(data_ptr);

    clock_t start, end;
    start = clock();
    // Define NLOS blur kernel 
    Matrix<double, 3> psf = definePsf(N, M, width / range);// psf是[M,N,N], width/range=0.0813802

    // Compute inverse filter of NLOS blur kernel
    Matrix<cuDoubleComplex, 3> fpsf = fft(psf);// psf是三维数组，这里沿着每个维度计算傅里叶变换
    Matrix<cuDoubleComplex, 3> invpsf = conj(fpsf);

    fpsf.release(); psf.release();

    // debug
    //Matrix<cuDoubleComplex, 1> psf1 = invpsf(1,0, ALL);
    //psf1.to("cpu");
    //for (int i = 0; i < 128; i++)
    //{
    //    std::cout << psf1[i].x<<"+"<<psf1[i].y<<"i" << std::endl;
    //}
    //return;

    // Define volume representing voxel distance from wall
    end = clock();
    std::cout << "phasor field run time: " << (end - start - 0.0) / CLK_TCK << std::endl;
    start = clock();

    std::cout << "Inverting..." << std::endl;

    // Step 1: Scale radiometric component
    // time: 0.006s
    Matrix<double, 3> data = zeros<double>(M, N, N);
    scale_z_kernel << <dim3(N, N), M >> > (data.get_ptr(), rect_data.get_ptr(), M, N);
    rect_data.release();

    // Step 2: Resample time axis and pad result
    // time: 0s
    Matrix<double, 3> tdata = zeros<double>(M, N, N, true);

    LCT_kernel << <256, BLOCK_NUM >> > (data.get_ptr(), tdata.get_ptr(), M, N);
    data.release();

    //// debug
    //Matrix<double, 1> tmp0 = tdata(2,ALL,1);
    //tmp0.to("cpu");
    //std::cout << tmp0 << std::endl;
    //return;

    // Step 3: Convolve with inverse filter and unpad result
    double virtualWaveLength = 2 * sampling_coeff * (100 * depth / (N - 1));
    int conv_size = 80;
    double alpha = 1 / 0.3;
    double s_z = bin_resolution * c * 100;
    double pi = 3.1415926;
    double coeff = 2 * pi * conv_size * s_z / virtualWaveLength;

    Matrix<cuDoubleComplex, 1>rsd_kernel = zeros<cuDoubleComplex>(conv_size, true);
    RSD_Kernel << <1, conv_size >> > (rsd_kernel.get_ptr(), conv_size, alpha, coeff);

    //// debug
    //Matrix<double, 1> tmp1 = real(rsd_kernel);
    //tmp1.to("cpu");
    //for (int i = 0; i < conv_size; i++)
    //{
    //    std::cout << tmp1[i]<< std::endl;
    //}
    //return;

    Matrix<cuDoubleComplex, 3> phasor_tol = zeros<cuDoubleComplex>(M, N, N, true);
    conv1d_Kernel << <dim3(N, N), M >> > (phasor_tol.get_ptr(), tdata.get_ptr(), rsd_kernel.get_ptr(), M, N, conv_size);
    CheckCudaStatus(cudaGetLastError());
    rsd_kernel.release(); tdata.release();

    //// debug
    //Matrix<cuDoubleComplex, -1> tmp2 = phasor_tol(ALL,1,2);
    //Matrix<double, -1> tmp3 = imag(tmp2);
    //tmp3.to("cpu"); tmp2.to("cpu");
    //std::cout << tmp3 << std::endl;
    //return;

    Matrix<cuDoubleComplex, 3> phasor_tol2 = zeros<cuDoubleComplex>(2 * M, 2 * N, 2 * N, true);// 两倍大小，为了和invpsf大小匹配上
    phasor_tol2(span(0, M - 1), span(0, N - 1), span(0, N - 1)) = phasor_tol;
    phasor_tol.release();

    Matrix<cuDoubleComplex, 3> tol = ifft(fft(phasor_tol2) * invpsf);
    Matrix<cuDoubleComplex, 3> tol2 = tol(span(0, M - 1), span(0, N - 1), span(0, N - 1));
    tol.release();

    // Step 4: Resample depth axis and clamp results
    Matrix<double, 3> vol = zeros<double>(M, N, N, true);

    iLCT_kernel << <256, BLOCK_NUM >> > (abs(tol2).get_ptr(), vol.get_ptr(), M, N);
    Matrix<double, 3> result = less_than(vol, 0.0);

    end = clock();
    std::cout << "phasor field run time: " << (end - start - 0.0) / CLK_TCK << std::endl;

    // Debug: 虽然这里结果和matlab程序不太一样，但是趋势大致一样。这可能和conv步骤稍微的偏差有关。
    Matrix<double, 1> tmp = result(0, ALL, 0);
    tmp.to("cpu");
    for (int i = 0; i < N; i++)
    {
        std::cout << tmp[i] << std::endl;
    }
}

extern "C" void test_FK()
{
    // 1.读取npy数据
    cnpy::NpyArray arr = cnpy::npy_load("./data/data_resolution_chart_40cm.npy");//"E:/Study/GPU-programming/test_LCT/data/data_resolution_chart_40cm.npy"
    uint16_t* ptr = arr.data<uint16_t>();
    int NX = 64;
    int NY = 64;
    int NZ = 2048;
    // rect_data是64*64*2048，64*64个扫描点，时序上2048个结果

    double* data_ptr = (double*)malloc(sizeof(double) * NX * NY * NZ);
    for (int i = 0; i < NX * NY * NZ; i++) {
        data_ptr[i] = (double)ptr[i];
    }

    // 2.进行LCT预处理
    double bin_resolution = 4e-12; //Native bin resolution for SPAD is 4 ps
    double c = 3e8; //Speed of light (meters per second)

    bool isbackprop = 0;// Toggle backprojection
    bool isdiffuse = 0;// Toggle diffuse reflection
    int K = 2;// Downsample data to (4 ps) * 2^K = 16 ps for K = 2
    double snr = 0.8;//SNR value
    int z_trim = 600;// Set first 600 bins to zero,去掉直流分量
    double width = 0.2;

    int z_offset = 350;
    double range = NZ * c * bin_resolution; //Maximum range for histogram

    int M = NZ;// 时间bin的长度
    int N = NX;// X(或Y)方向采样点的数目

    M = 32;// 因为显存会超出，所以只能这样让M=64
    // 构造GPU张量，并且剔除最开始的直流信号
    // matlab存储的方式，表面上给出的形状是[64,64,2048]，不过实际上是[2048,64,64]的数组
    Matrix<double, 3> rect_data(data_ptr + N * N * z_trim, M, N, N, false, false);//in_gpu=false, need_copy=false
    rect_data.to("gpu");
    free(data_ptr);

    typedef double data_t;
    typedef cuDoubleComplex complex_t;
    // Step 0: Pad data
    Matrix<data_t, 3> data = zeros<data_t>(M, N, N);
    sqrt_scale_z_kernel << <dim3(N, N), M >> > (data.get_ptr(), rect_data.get_ptr(), M, N);

    /*data.to("cpu");
    Matrix < data_t, 1 > tmp1= data(1, ALL,2);
    std::cout << tmp1;
    return;*/

    Matrix<data_t, 3> tdata = zeros<data_t>(2 * M, 2 * N, 2 * N, true);// 两倍大小，为了和invpsf大小匹配上
    tdata(span(0, M - 1), span(0, N - 1), span(0, N - 1)) = data;

   /* Matrix < data_t, 1 > tmp2 = tdata(1, ALL,2);
    tmp2.to("cpu");
    std::cout << tmp2;
    return;*/

    // Step 1: FFT
    Matrix<complex_t, 3> fftdata = circleshift(fft(as_complex(tdata)), { M,N,N });

    /*fftdata.to("cpu");
    Matrix < complex_t, 1 > tmp3 = fftdata(1, 2, ALL);
    std::cout << tmp3;
    return;*/

    // Step 2: Stolt trick
    Matrix<complex_t, 3> tvol = zeros<complex_t>(2 * M, 2 * N, 2 * N);
    interpn_kernel << <dim3(2 * N, 2 * N), M >> > (tvol.get_ptr(), fftdata.get_ptr(), M, N, range, width);
    Matrix<complex_t, 1> tmp4 = tvol(36,64,ALL);
    tmp4.to("cpu");
    for (int i = 0; i < 2*N; i++)
    {
        std::cout << tmp4[i].x<< std::endl; //
    }
    return;

    // Step 3: IFFT
    Matrix<complex_t, 3> ifft_tvol = ifft(circleshift(tvol, { M,N,N }));
    Matrix<data_t, 3> temp1 = abs(ifft_tvol) * abs(ifft_tvol);
    Matrix<data_t, 3> temp2 = temp1(span(0, M-1), span(0, N-1), span(0, N-1));
    Matrix<data_t, 3> result = abso(temp2);

    //Debug
    //Matrix<data_t, 1> tmp = result(0, ALL, 0);
    //tmp.to("cpu");
    //for (int i = 0; i < N; i++)
    //{
    //    std::cout << tmp[i] << std::endl; //
    //}
}