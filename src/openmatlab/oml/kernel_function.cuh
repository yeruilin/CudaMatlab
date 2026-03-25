/**
* @file kernel_function.cuh
* @author Ruilin Ye
* @brief 
* @version 0.1
* @date 2022-11-26
* 
* @copyright Copyright (c) 2022
* 
*/
#pragma once

template<typename T> class Vector;
/**
    * kernel funtions: add/subtract/multiply/divide item by item
*/
template<typename T>
__global__ void multi_by_item_kernel(const T* a,const T* b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=a[i]*b[i];
    }
}

template<typename T>
__global__ void divide_by_item_kernel(const T* a,const T* b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=a[i]/b[i];
    }
}

template<typename T>
__global__ void add_by_item_kernel(const T* a,const T* b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=a[i]+b[i];
    }
}

template<typename T>
__global__ void sub_by_item_kernel(const T* a,const T* b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=a[i]-b[i];
    }
}

/**
    * kernel funtions: add/subtract/multiply/divide a scalar
*/
template<typename T,typename V>//V is double,float, int...(basic data type)
__global__ void multi_scalar_kernel(const T* a,const V b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=a[i]*b;
    }
}

template<typename T,typename V>//V is double,float, int...(basic data type)
__global__ void divide_scalar_kernel(const T* a,const V b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=a[i]/b;
    }
}

template<typename T,typename V>//V is double,float, int...(basic data type)
__global__ void divide_scalar_kernel2(const T* a,const V b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=b/a[i];
    }
}

template<typename T,typename V>//V is double,float, int...(basic data type)
__global__ void add_scalar_kernel(const T* a,const V b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=a[i]+b;
    }
}

template<typename T,typename V>//V is double,float, int...(basic data type)
__global__ void sub_scalar_kernel(const T* a,const V b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=a[i]-b;
    }
}

template<typename T,typename V>//V is double,float, int...(basic data type)
__global__ void sub_scalar_kernel2(const T* a,const V b,T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=b-a[i];
    }
}

template<typename T>//submatrix copy to matrix
__global__ void sub2mat_kernel(T* destimat_ptr,const T* srcmat_ptr,const int size,const Vector<int>strides_in,
    const Vector<int> strides_out,const Vector<int> start_index)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex=subindex2matindex(i,strides_in,strides_out,start_index);
        destimat_ptr[i]=srcmat_ptr[matindex];
    }
}

template<typename T>//matrix copy to submatrix
__global__ void mat2sub_kernel(T* destimat_ptr,const T* srcmat_ptr,const int size,const Vector<int>strides_in,
        const Vector<int> strides_out,const Vector<int> start_index)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex=subindex2matindex(i,strides_in,strides_out,start_index);
        destimat_ptr[matindex]=srcmat_ptr[i];
    }
}

template<typename T>//submatrix copy to submatrix
__global__ void sub2sub_kernel(T* destimat_ptr,const T* srcmat_ptr,const int size, const Vector<int> dest_strides_in,
        const Vector<int> dest_strides_out, const Vector<int> dest_start_index,const Vector<int> src_strides_in,
        const Vector<int> src_strides_out, const Vector<int> src_start_index)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,dest_strides_in,dest_strides_out,dest_start_index);
        int matindex2=subindex2matindex(i,src_strides_in,src_strides_out,src_start_index);
        destimat_ptr[matindex1]=srcmat_ptr[matindex2];
    }
}

template<typename T>//fill the submatrix with value
__global__ void fillsub_value_kernel(T* destimat_ptr,const T value,const int size, const Vector<int> strides_in,
        const Vector<int> strides_out, const Vector<int> start_index)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in,strides_out,start_index);
        destimat_ptr[matindex1]=value;
    }
}

template<typename U, typename V>//submatrix adds scalar
__global__ void sub_scalar_add_by_item_kernel(const U* ptr1,const V val,U* result,const int size, const Vector<int> strides_in1,
        const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        result[i]=ptr1[matindex1]+val;
    }
}

template<typename U, typename V>//submatrix subtracts scalar
__global__ void sub_scalar_sub_by_item_kernel(const U* ptr1,const V val,U* result,const int size, const Vector<int> strides_in1,
        const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        result[i]=ptr1[matindex1]-val;
    }
}

template<typename U, typename V>//scalar subtracts submatrix
__global__ void scalar_sub_sub_by_item_kernel(const U* ptr1,const V val,U* result,const int size, const Vector<int> strides_in1,
        const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        result[i]=val-ptr1[matindex1];
    }
}

template<typename U, typename V>//submatrix multiplies scalar
__global__ void sub_scalar_multi_by_item_kernel(const U* ptr1,const V val,U* result,const int size, const Vector<int> strides_in1,
        const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        result[i]=ptr1[matindex1]*val;
    }
}

template<typename U, typename V>//submatrix divides scalar
__global__ void sub_scalar_divide_by_item_kernel(const U* ptr1,const V val,U* result,const int size, const Vector<int> strides_in1,
        const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        result[i]=ptr1[matindex1]/val;
    }
}

template<typename U, typename V>//scalar divides submatrix
__global__ void scalar_sub_divide_by_item_kernel(const U* ptr1,const V val,U* result,const int size, const Vector<int>& strides_in1,
        const Vector<int>& strides_out1, const Vector<int>& start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        result[i]=val/ptr1[matindex1];
    }
}

template<typename T>//submatrix adds submatrix
__global__ void sub2sub_add_by_item_kernel(const T* ptr1,const T* ptr2,T* result,const int size,
    const Vector<int> strides_in1, const Vector<int> strides_out1, const Vector<int> start_index1,
    const Vector<int> strides_in2, const Vector<int> strides_out2, const Vector<int> start_index2
)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        int matindex2=subindex2matindex(i,strides_in2,strides_out2,start_index2);
        result[i]=ptr1[matindex1]+ptr2[matindex2];

        // We can debug CUDA programming using `printf`, but we should ensure this code can run normally
        //printf("%d,%d,%d,%d\n", block_id, thread_id, matindex1, matindex2);
    }
}

template<typename T>//submatrix subtracts submatrix
__global__ void sub2sub_sub_by_item_kernel(const T* ptr1,const T* ptr2,T* result,const int size, const Vector<int> strides_in1,
        const Vector<int> strides_out1, const Vector<int> start_index1,const Vector<int> strides_in2,
        const Vector<int> strides_out2, const Vector<int> start_index2)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        int matindex2=subindex2matindex(i,strides_in2,strides_out2,start_index2);
        result[i]=ptr1[matindex1]-ptr2[matindex2];
    }
}

template<typename T>//submatrix multiplies submatrix
__global__ void sub2sub_multi_by_item_kernel(const T* ptr1,const T* ptr2,T* result,const int size, const Vector<int> strides_in1,
        const Vector<int> strides_out1, const Vector<int> start_index1,const Vector<int> strides_in2,
        const Vector<int> strides_out2, const Vector<int> start_index2)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        int matindex2=subindex2matindex(i,strides_in2,strides_out2,start_index2);
        result[i]=ptr1[matindex1]*ptr2[matindex2];
    }
}

template<typename T>//submatrix divides submatrix
__global__ void sub2sub_divide_by_item_kernel(const T* ptr1,const T* ptr2,T* result,const int size, const Vector<int> strides_in1,
        const Vector<int> strides_out1, const Vector<int> start_index1,const Vector<int> strides_in2,
        const Vector<int> strides_out2, const Vector<int> start_index2)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        int matindex2=subindex2matindex(i,strides_in2,strides_out2,start_index2);
        result[i]=ptr1[matindex1]/ptr2[matindex2];
    }
}

template<typename T>//Submatrix adds Matrix
__global__ void sub_mat_add_by_item_kernel(const T* submat_ptr, const T* mat_ptr, T* result, const int size, const Vector<int> strides_in1,
    const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1 = subindex2matindex(i, strides_in1, strides_out1, start_index1);
        result[i] = submat_ptr[matindex1]+mat_ptr[i];
    }
}

template<typename T>//Submatrix adds Matrix
__global__ void sub_mat_sub_by_item_kernel(const T* submat_ptr, const T* mat_ptr, T* result, const int size, const Vector<int> strides_in1,
    const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1 = subindex2matindex(i, strides_in1, strides_out1, start_index1);
        result[i] = submat_ptr[matindex1]-mat_ptr[i];
    }
}

template<typename T>//Matrix adds SubMatrix
__global__ void mat_sub_sub_by_item_kernel(const T* submat_ptr, const T* mat_ptr, T* result, const int size, const Vector<int> strides_in1,
    const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1 = subindex2matindex(i, strides_in1, strides_out1, start_index1);
        result[i] = mat_ptr[i]- submat_ptr[matindex1];
    }
}

template<typename T>//Submatrix multiplies Matrix
__global__ void sub_mat_multi_by_item_kernel(const T* submat_ptr, const T* mat_ptr, T* result, const int size, const Vector<int> strides_in1,
    const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1 = subindex2matindex(i, strides_in1, strides_out1, start_index1);
        result[i] = submat_ptr[matindex1] * mat_ptr[i];
    }
}

template<typename T>//Submatrix divides Matrix
__global__ void sub_mat_divide_by_item_kernel(const T* submat_ptr,const T* mat_ptr,T* result,const int size, const Vector<int> strides_in1,
        const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1=subindex2matindex(i,strides_in1,strides_out1,start_index1);
        result[i]=submat_ptr[matindex1]/mat_ptr[i];
    }
}

template<typename T>//Matrix divides SubMatrix
__global__ void mat_sub_divide_by_item_kernel(const T* submat_ptr, const T* mat_ptr, T* result, const int size, const Vector<int> strides_in1,
    const Vector<int> strides_out1, const Vector<int> start_index1)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        int matindex1 = subindex2matindex(i, strides_in1, strides_out1, start_index1);
        result[i] = mat_ptr[i]/submat_ptr[matindex1];
    }
}

/*complex kernel*/
template<typename T>
__global__ void to_complex_kernel(const typename to_basic<T>::type* a, T* output,const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    if constexpr(std::is_same<T, cuComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = make_cuComplex(a[i], 0);
        }
    }
    else if constexpr (std::is_same<T, cuDoubleComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = make_cuDoubleComplex(a[i], 0);
        }
    }
}

template<typename T>
__global__ void real_kernel(const T* a, typename to_basic<T>::type* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;
    if constexpr (std::is_same<T, cuComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = cuCrealf(a[i]);
        }
    }
    else if constexpr (std::is_same<T, cuDoubleComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = cuCreal(a[i]);
        }
    }
}

template<typename T>
__global__ void imag_kernel(const T* a, typename to_basic<T>::type* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;
    if constexpr (std::is_same<T, cuComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = cuCimagf(a[i]);
        }
    }
    else if constexpr (std::is_same<T, cuDoubleComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = cuCimag(a[i]);
        }
    }
}

template<typename T>
__global__ void abs_kernel(const T* a, typename to_basic<T>::type* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;
    if constexpr (std::is_same<T, cuComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = cuCabsf(a[i]);
        }
    }
    else if constexpr (std::is_same<T, cuDoubleComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = cuCabs(a[i]);
        }
    }
}

template<typename T>
__global__ void conj_kernel(const T* a, T* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    if constexpr (std::is_same<T, cuComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = make_cuComplex(a[i].x,-a[i].y);
        }
    }
    else if constexpr (std::is_same<T, cuDoubleComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = make_cuDoubleComplex(a[i].x, -a[i].y);
        }
    }
}

template<typename T>
__global__ void multi_complex_kernel(const T* a, const T* b,T* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    if constexpr(std::is_same<T,cuComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i]=cuCmulf(a[i],b[i]);
        }
    }
    else if constexpr(std::is_same<T,cuDoubleComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i]=cuCmul(a[i],b[i]);
            //printf("%lf,%lf,%lf\n", a[i].x, b[i].x, output[i].x);
        }
    } 
}

template<typename T>
__global__ void multi_complex_float_kernel(const T* a, const typename to_basic<T>::type* b,T* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    if constexpr(std::is_same<T,cuComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i]=cuCmulf(a[i],make_cuComplex(b[i],0));
        }
    }
    else if constexpr(std::is_same<T,cuDoubleComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i]=cuCmul(a[i],make_cuDoubleComplex(b[i],0));
        }
    } 
}

template<typename T>//T is cuDoubleComplex or cuComplex
__global__ void divide_complex_kernel(const T* a, const T* b, T* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    if constexpr (std::is_same<T, cuComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = cuCdivf(a[i], b[i]);
        }
    }
    else if constexpr (std::is_same<T, cuDoubleComplex>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = cuCdiv(a[i], b[i]);
        }
    }
}

template<typename T>
__global__ void divide_complex__float_kernel(const T* a, const typename to_basic<T>::type* b, T* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    if constexpr (std::is_same<T, cuComplex>::value) 
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = make_cuComplex(a[i].x / b[i], a[i].y / b[i]);
        }
    }
    else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = make_cuDoubleComplex(a[i].x / b[i], a[i].y / b[i]);
        }
    }
}

template<typename T>
__global__ void divide_complex__scalar_kernel(const T* a, const typename to_basic<T>::type b, T* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    if constexpr (std::is_same<T, cuComplex>::value) {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = make_cuComplex(a[i].x / b, a[i].y / b);
        }
    }
    else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = make_cuDoubleComplex(a[i].x / b, a[i].y / b);
        }
    }
}

template<typename T>
__global__ void fill_value_kernel(T*ptr,const T value, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        ptr[i]=value;
    }
}

template<typename T>
__global__ void mat_equal_kernel(const T* a, const T* b, T* output, const int size)//judge whether two matices are equal
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i]=(a[i]==b[i]);
    }
}
