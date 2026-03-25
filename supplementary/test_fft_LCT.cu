//读取npy文件并测试三维傅里叶变换

#include<cufft.h>
#include<time.h>
#include<stdio.h>

#include <cnpy.h>
#include <math.h>
#include <iostream>
#include <stdio.h>

#include"matrix.h"
#include"util.h"

#include"test_fft_LCT.cuh"

using namespace gpu;

double print_data_info()
{
    cnpy::NpyArray arr = cnpy::npy_load("../data/data_resolution_chart_40cm.npy");
    double* data_ptr = arr.data<double>();

    int NX = 64; 
    int NY = 64;
    int NZ = 2048;
    //rect_data是64*64*2048，64*64个扫描点，时序上2048个结果

    /*2.进行LCT预处理*/
    double bin_resolution = 4e-12; //Native bin resolution for SPAD is 4 ps
    double c = 3e8; //Speed of light (meters per second)


    bool isbackprop = 0;//Toggle backprojection
    bool isdiffuse = 0;//Toggle diffuse reflection
    int K = 2;//Downsample data to (4 ps) * 2^K = 16 ps for K = 2
    double snr = 0.8;//SNR value
    int z_trim = 600;//Set first 600 bins to zero,去掉直流分量

    int z_offset = 350;
    double range = NZ * c * bin_resolution; //Maximum range for histogram

    //  进行降采样
    //  Downsample data to 16 picoseconds
    //  for(int _=0;_<K;_++)
    //  {
    //     NZ=NZ/2;
    //     bin_resolution = 2*bin_resolution;
    //     rect_data = rect_data(:,:,1:2:end) + rect_data(:,:,2:2:end);
    //     z_trim = round(z_trim./2);
    //     z_offset = round(z_offset./2);
    //  }

     clock_t start,end;
     start=clock();

     static const int LENGTH = 2048;

     cufftComplex* CompData = (cufftComplex*)malloc(LENGTH * sizeof(cufftComplex));//allocate memory for the data in host

     //generate data
     for (int i = 0; i < LENGTH; i++)
     {
         CompData[i].x =(float)data_ptr[i * 64 * 64];
         //std::cout << data_ptr[i*64*64] << ",";
         CompData[i].y = 0;
     }

     Matrix<cuComplex, 1> data(CompData, LENGTH, false);
     data.to("gpu");

     Matrix<cuComplex, 1> result = fft(data);
     Matrix<float, 1> abs_result = abs(result);
     abs_result.to("cpu");
     //std::cout<<abs_result<<std::endl;
    end = clock();

    return (end-start-0.0)/CLK_TCK;
}

/// <summary>
/// Define a psf function for diffraction
/// </summary>
/// <param name="N">scanning point counts in X axis(or in Y axis)</param>
/// <param name="M">the number of time bins</param>
/// <param name="slope"></param>
/// <returns>[2M,2N,2N] matrix</returns>
Matrix<double, 3> definePsf(int N, int M, double slope)
{
    //Local function to computeD NLOS blur kernel
    Matrix<double,1> x = linspace(-1.0, 1.0, 2*N);
    Matrix<double, 1> y= linspace(-1.0, 1.0,2*N);
    Matrix<double, 1> z = linspace(0.0, 2.0,2*M);

    auto [grid_z, grid_y, grid_x] = ndgrid(z,y,x);

    //Define PSF
    Matrix<double, 3> psf = abso(pow(4*slope,2)*(grid_x* grid_x + grid_y*grid_y) - grid_z);//use `abso` to get absolute values, `abs` get the amplitude of complex
    Matrix<double, 3> temp = repmat(min(psf, 1), { 2 * M,1,1 });
    psf =(psf == temp); //repmat(A, m, n)
    Matrix<double, -1> tmp=psf(ALL, M, M); //explicit type conversion
    psf = psf/sum(tmp);
    //std::cout << sum(tmp)<<std::endl;//1
    //std::cout << norm(psf) << std::endl;//
    psf = psf/norm(psf);
    psf = circleshift(psf, { 0,N,N });
    return psf;
}


void test_LCT() 
{
    // 1.读取npy数据
    cnpy::NpyArray arr = cnpy::npy_load("../data/data_resolution_chart_40cm.npy");
    double* data_ptr = arr.data<double>();

    int NX = 64; 
    int NY = 64;
    int NZ = 2048;
    //rect_data是64*64*2048，64*64个扫描点，时序上2048个结果

    /*2.进行LCT预处理*/
    double bin_resolution = 4e-12; //Native bin resolution for SPAD is 4 ps
    double c = 3e8; //Speed of light (meters per second)

    bool isbackprop = 0;//Toggle backprojection
    bool isdiffuse = 0;//Toggle diffuse reflection
    int K = 2;//Downsample data to (4 ps) * 2^K = 16 ps for K = 2
    double snr = 0.8;//SNR value
    int z_trim = 600;//Set first 600 bins to zero,去掉直流分量
    double width = 0.2;

    int z_offset = 350;
    double range = NZ * c * bin_resolution; //Maximum range for histogram

    int M = NZ;//时间bin的长度
    int N = NX;//X(或Y)方向采样点的数目

    //  进行降采样
    //  Downsample data to 16 picoseconds
    //  for(int _=0;_<K;_++)
    //  {
    //     NZ=NZ/2;
    //     bin_resolution = 2*bin_resolution;
    //     rect_data = rect_data(:,:,1:2:end) + rect_data(:,:,2:2:end);
    //     z_trim = round(z_trim./2);
    //     z_offset = round(z_offset./2);
    //  }
    M = 32;//因为显存会超出，所以只能这样让M=64
    //构造GPU张量，并且剔除最开始的直流信号
    // matlab存储的方式，表面上给出的形状是[64,64,2048]，不过实际上是[2048,64,64]的数组
    Matrix<double, 3> rect_data(data_ptr+N*N*z_trim, M,N,N,  false, false);//in_gpu=false, need_copy=false
    rect_data.to("gpu");
    
    // //debug代码
    // rect_data.to("cpu");
    // for (int i = 0; i < 64; i++)
    // {
    //     std::cout << rect_data[i] << std::endl;
    // }
    // return 0;

    //Define NLOS blur kernel 
    Matrix<double,3> psf = definePsf(N, M, width / range);//psf是[M,N,N], width/range=0.0813802
    
    // //debug代码
    // Matrix<double, 1> psf1 = psf(0, 0, ALL);
    // psf1.to("cpu");
    // for (int i = 0; i < 128; i++)
    // {
    //     std::cout << psf1[i] << std::endl;
    // }

    // Compute inverse filter of NLOS blur kernel
     Matrix<cuDoubleComplex,3> fpsf = fft(psf);//psf是三维数组，这里沿着每个维度计算傅里叶变换
     Matrix<cuDoubleComplex, 3> invpsf= conj(fpsf);
     if (!isbackprop)
         invpsf = conj(fpsf) / (abs(fpsf)* abs(fpsf) + 1/snr);
     
    //  //debug代码
    //  Matrix<cuDoubleComplex, 1> psf1 = invpsf(1,0, ALL);
    //  psf1.to("cpu");
    //  for (int i = 0; i < 128; i++)
    //  {
    //     std::cout << psf1[i].x<<"+"<<psf1[i].y<<"i" << std::endl;
    //  }

     // 
    // Define volume representing voxel distance from wall
     Matrix<double, 3>grid_z = (Matrix<double, 3>) reshape(linspace(0.0, 1.0, M), { M,1,1 });
     grid_z = repmat(grid_z, { 1,N,N });
     
    //  // debug代码
    //  Matrix<double, -1> tmp = grid_z(ALL, 3, 0);
    //  tmp.to("cpu");
    //  for (int i = 0; i < M; i++)
    //  {
    //      std::cout << tmp[i]<< std::endl;
    //  }
     std::cout << "Inverting..." << std::endl;

     // Step 1: Scale radiometric component
     Matrix<double,3> data = rect_data * (pow(grid_z,2));

    // Step 2: Resample time axis and pad result
    Matrix<double,3> tdata = zeros<double>(M,N,N,true);
    LCT_kernel<<<GRID_NUM, BLOCK_NUM >>>(data.get_ptr(),tdata.get_ptr(),M,N);
    ////debug代码
    //Matrix<double, -1> tmp = tdata(ALL, 3, 0);
    //tmp.to("cpu");
    //for (int i = 0; i < M; i++)
    //{
    //    std::cout << tmp[i] << std::endl;
    //}

    // Step 3: Convolve with inverse filter and unpad result
    Matrix<double, 3> tdata2 = zeros<double>(2*M, 2*N, 2*N, true);//两倍大小，为了和invpsf大小匹配上
    tdata2(span(0, M - 1), span(0, N - 1), span(0, N - 1)) = tdata;
    Matrix<cuDoubleComplex, 3> tol = ifft(fft(tdata2)*invpsf);
    Matrix<cuDoubleComplex, 3> tol2 = tol(span(0, M - 1), span(0, N - 1), span(0, N - 1));
    
    // //Debug代码
    // Matrix<cuDoubleComplex, 1> tmp = tol2(3, ALL, 3);
    // tmp.to("cpu");
    // for (int i = 0; i < M; i++)
    // {
    //     std::cout << tmp[i].x<<"+"<<tmp[i].y <<"i" << std::endl;
    // }

    // Step 4: Resample depth axis and clamp results
    Matrix<cuDoubleComplex,3> vol = zeros<cuDoubleComplex>(M, N, N, true);
    iLCT_kernel <<<GRID_NUM, BLOCK_NUM >>> (tol2.get_ptr(), vol.get_ptr(), M, N);
    Matrix<double,3> result  = less_than(real(vol),0.0);

    // //Debug代码
    // Matrix<double, 1> tmp = result(3, ALL, 1);
    // tmp.to("cpu");
    // for (int i = 0; i < M; i++)
    // {
    //     std::cout << tmp[i] << std::endl;
    // }
}