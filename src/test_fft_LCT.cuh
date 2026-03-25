//读取mat文件并测试三维傅里叶变换

#pragma once

#include<cuda_runtime.h>
#include"device_launch_parameters.h"
#include<cufft.h>

// 输入的数据data为[M,N,N]，输出的output也是[M,N,N]
template<typename T>
__global__ void LCT_kernel(const T* data, T* output, const int M, const int N)
{
    const int block_id = blockIdx.x;
    const int thread_id = threadIdx.x;
    // 每一个block处理一行，每一行都有M个元素相加
    for (int i = block_id; i < M; i = i + gridDim.x)
    {
        //先用单线程来做
        for (int j = i * M; j < (i + 1) * M; j++)
        {
            T coeff = sqrt(j + 1.0);
            int line_number = ceil(coeff);//对应的a_i这样i的行数
            //对应着输入data的(line_number-1)*N*N到line_number*N*N这一部分
            //写到output的(i-1)*N*N到i*N*N这一部分
            for (int k = thread_id; k < N * N; k = k + blockDim.x)
            {
                output[i * N * N + k] += data[(line_number - 1) * N * N + k] / (M * coeff);
            }
        }
    }
}

template<typename T>
__global__ void iLCT_kernel(const T* data, T* output, const int M, const int N)
{
    const int block_id = blockIdx.x;
    const int thread_id = threadIdx.x;

    for (int i = block_id; i < M; i = i + gridDim.x)
    {
        // 处理每一行从i^2到(i+1)^2的求和
        for (int j = i * i; j < (i + 1) * (i + 1); j++)
        {
            T coeff = sqrt(j + 1.0);
            int line_number = j / M;//每M个对应于同一个bj

            for (int k = thread_id; k < N * N; k = k + blockDim.x)
            {
                output[i * N * N + k] += data[line_number * N * N + k] / (M * coeff);
            }
        }
    }
}

template<typename T>
__global__ void psf_kernel(T* output, const int M, const int N, const T slope)
{
    const int yy = blockIdx.x;
    const int zz = blockIdx.y;
    const int xx = threadIdx.x;

    for (int i = threadIdx.x; i < 2 * M; i = i + blockDim.x) {
        const int idx = 2 * N * 2 * N * i + yy * 2 * N + zz;

        T val_x = -1.0 + 2.0 / (2 * N - 1) * yy;
        T val_y = -1.0 + 2.0 / (2 * N - 1) * zz;
        T val_z = 2.0 / (2 * M - 1) * i;
        T val = pow(4 * slope, 2) * (val_x * val_x + val_y * val_y) - val_z;

        output[idx] = val >= 0 ? val : -val;
    }
}

__global__ void wiener_kernel(cuComplex* output, const int M, const int N, const float snr)
{
    const int yy = blockIdx.x;
    const int zz = blockIdx.y;
    const int xx = threadIdx.x;

    for (int i = threadIdx.x; i < 2 * M; i = i + blockDim.x)
    {
        const int idx = 2 * N * 2 * N * i + yy * 2 * N + zz;
        float abs_val = cuCabsf(output[idx]);
        abs_val = abs_val * abs_val + 1 / snr;
        output[idx].x = output[idx].x / abs_val;
        output[idx].y = -output[idx].y / abs_val;
    }
}

__global__ void wiener_kernel(cuDoubleComplex* output, const int M, const int N, const double snr)
{
    const int yy = blockIdx.x;
    const int zz = blockIdx.y;
    const int xx = threadIdx.x;

    for (int i = threadIdx.x; i < 2 * M; i = i + blockDim.x)
    {
        const int idx = 2 * N * 2 * N * i + yy * 2 * N + zz;
        double abs_val = cuCabs(output[idx]);
        abs_val = abs_val * abs_val + 1 / snr;
        output[idx].x = output[idx].x / abs_val;
        output[idx].y = -output[idx].y / abs_val;
    }
}

template<typename T>
__global__ void scale_z_kernel(T* output, T* input, const int M, const int N)
{
    const int yy = blockIdx.x;
    const int zz = blockIdx.y;
    const int xx = threadIdx.x;

    const int idx = N * N * xx + yy * N + zz;

    for (int i = threadIdx.x; i < M; i = i + blockDim.x) {
        const int idx = N * N * i + yy * N + zz;

        T val_z = 1.0 / (M - 1) * i;

        output[idx] = val_z * val_z * input[idx];
    }
}


__global__ void RSD_Kernel(cuDoubleComplex* ker, int virtual_guassian_size, double alpha, double coeff)
{
    const int i = threadIdx.x;

    double phi = (i + 1) * coeff / virtual_guassian_size;
    double tmp = -1 + 2.0 * i / (virtual_guassian_size - 1);
    double ampli = exp(-alpha * alpha * tmp * tmp / 2);
    ker[i].x = ampli * cos(phi);
    ker[i].y = ampli * sin(phi);
}

__global__ void conv1d_Kernel(cuDoubleComplex* output, double* input, cuDoubleComplex* ker, int M, int N, int kernel_size)
{
    // visit memory use (xx,yy,zz)
    const int yy = blockIdx.x;
    const int zz = blockIdx.y;
    const int xx = threadIdx.x;

    const int idx = N * N * xx + yy * N + zz;

    //int start_index = xx - kernel_size / 2 >= 0 ? xx - kernel_size / 2 : 0;
    //int end_index = xx+kernel_size / 2 - 1 < M ? xx + kernel_size / 2 - 1 : M - 1;

    //for (int i = start_index; i <= end_index; i++) {
    //    /*output[idx].x += input[N * N * i + yy * N + zz] * ker[kernel_size / 2 + i - xx].x;
    //    output[idx].y += input[N * N * i + yy * N + zz] * ker[kernel_size / 2 + i - xx].y;*/
    //    output[idx].x += input[N * N * i + yy * N + zz] * ker[kernel_size / 2-1-i+ xx].x;
    //    output[idx].y += input[N * N * i + yy * N + zz] * ker[kernel_size / 2 - 1 - i + xx].y;
    //}

    int offset = (kernel_size - 1) / 2;
    for (size_t j = 0; j < kernel_size; ++j) {
        int id = xx - offset + j;
        // border setting
        if (id >= 0 && id < M) {
            output[idx].x += input[N * N * id + yy * N + zz] * ker[kernel_size - j].x;
            output[idx].y += input[N * N * id + yy * N + zz] * ker[kernel_size - j].y;
        }
    }

    //for (size_t j = 0; j < kernel_size; ++j) {
    //    // 边界处理，确保不越界
    //    if (xx - j >= 0 && (xx - j) < M) {
    //        output[idx].x += input[N * N * (xx - j) + yy * N + zz] * ker[kernel_size - j].x;
    //        output[idx].y += input[N * N * (xx - j) + yy * N + zz] * ker[kernel_size - j].y;
    //    }
    //}
}

/*FK kernel*/
template<typename T>
__global__ void sqrt_scale_z_kernel(T* output, T* input, const int M, const int N)
{
    const int yy = blockIdx.x;
    const int zz = blockIdx.y;
    const int xx = threadIdx.x;

    for (int i = threadIdx.x; i < M; i = i + blockDim.x) {
        const int idx = N * N * i + yy * N + zz;

        T val_z = 1.0 / (M - 1) * i;

        output[idx] = val_z * sqrt(input[idx]);
    }
}

template<typename T>
__global__ void interpn_kernel(typename oml::to_complex<T>::type* output, typename oml::to_complex<T>::type* input, const int M, const int N, const T range, const T width)
{
    const int yy = blockIdx.x;
    const int zz = blockIdx.y;
    const int xx = threadIdx.x;

    T val_x = (-N + yy) / 1.0 / N;
    T val_y = (-N + zz) / 1.0 / N;

    for (int i = threadIdx.x; i < M; i = i + blockDim.x) {
        const int idx = 2 * N * 2 * N * (i + M) + zz * 2 * N + yy;

        T val_z = i / 1.0 / M;

        T temp = (N * range) / (M * width * 4);

        T trans_z = sqrt(temp * temp * (val_x * val_x + val_y * val_y) + val_z * val_z);

        T coeff = trans_z > 1e-6 ? val_z / trans_z : val_z / 1e-6;
        int leftz = (trans_z+1)*M; int rightz = leftz + 1;

        if ((leftz < 0) || (rightz >= 2 * M))
            continue;

        // linear interpolation
        output[idx].x = ((trans_z + 1) * M - leftz) * input[2 * N * 2 * N * leftz + 2 * N * zz + yy].x + (rightz - (trans_z + 1) * M) * input[2 * N * 2 * N * rightz + 2 * N * zz + yy].x;
        output[idx].x = coeff * output[idx].x;

        output[idx].y = ((trans_z + 1) * M - leftz) * input[2 * N * 2 * N * leftz + 2 * N * zz + yy].y + (rightz - (trans_z + 1) * M) * input[2 * N * 2 * N * rightz + 2 * N * zz + yy].y;
        output[idx].y = coeff * output[idx].y;
    }
}