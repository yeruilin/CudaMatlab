/**
 * @file util_kernel_function.cuh
 * @author Ruilin Ye
 * @brief Kernel functions used in util.h
 * @version 2.1
 * @date 2022-12-08
 * 
 * @copyright Copyright (c) 2022
 * 
 */
 
#pragma once

template <int UNROLL, int BLOCK_SIZE, typename T>
__global__ void transpose_kernel_v0(const T* data_in, T* data_out, uint32_t* perms, uint32_t* strides_in, uint32_t* strides_out,
    const int NUM_AXES, const size_t all_cnt) {
    #pragma unroll
    for (int idx = 0; idx < UNROLL; ++idx) {
        const uint32_t offset_out = blockIdx.x * BLOCK_SIZE + threadIdx.x +
            idx * gridDim.x * BLOCK_SIZE;
        if (offset_out >= all_cnt) return;

        uint32_t offset_tmp = offset_out;
        uint32_t offset_in = 0;
        #pragma unroll
        for (int i = 0; i < NUM_AXES; ++i) {
            offset_in += (offset_tmp / strides_out[i]) * strides_in[perms[i]];
            offset_tmp %= strides_out[i];
        }
        data_out[offset_out] = data_in[offset_in];
    }
}

template<typename T,int NUM>
__global__ void shift_kernel(T* ptr,const T* src_ptr,const int length, Array<int, NUM> size, Array<int, NUM> shift_array)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;

    Array<int, NUM> strides;
    strides[NUM - 1] = 1;
    for (int i = NUM - 2; i >= 0; i--)
    {
        strides[i] = strides[i + 1] * size[i + 1];
    }

    for (size_t i = start_id; i < length; i = i + step)
    {
        int index = 0; int cur_index = i;
        for (int j= 0;j< NUM; j++)
        {
            int temp = cur_index / strides[j];
            cur_index -= temp * strides[j];
            index += strides[j]*((temp + shift_array[j]) % size[j]);
        }
        ptr[index]=src_ptr[i];
    }
}

template<typename T>
__global__ void sum_kernel(T* ptr,const T* src_ptr,int length)
{
    //use a shared memory
    __shared__ T shared[BIG_BLOCK_NUM];//so blockDim.x must be BLOCK_NUM
    
    const int thread_id = threadIdx.x; 
    const int block_id = blockIdx.x; 
    shared[thread_id] = 0;
    
    for (size_t i = block_id * blockDim.x + thread_id; i < length; i = i + gridDim.x * blockDim.x)
    { 
        shared[thread_id] += src_ptr[i];
    } 
    
    __syncthreads();//make sure all data written to the shared memory

    //tree-like sum
    int offset = 1, mask = 1;

    while (offset < blockDim.x)
    {
        if ((thread_id & mask) == 0)
        {
            shared[thread_id] += shared[thread_id + offset];
        }

        offset += offset;
        mask = offset + mask;
        __syncthreads();
    }
    if (thread_id == 0)
    { 
        ptr[block_id] = shared[0];
    } 
}

template<typename T>
__global__ void square_sum_kernel(T* ptr,const T* src_ptr,int length)
{
    //use a shared memory
    __shared__ T shared[BIG_BLOCK_NUM];//so blockDim.x must be BLOCK_NUM

    const int thread_id = threadIdx.x;
    const int block_id = blockIdx.x;
    shared[thread_id] = 0;

    for (size_t i = block_id * blockDim.x + thread_id; i < length; i = i + gridDim.x * blockDim.x)
    {
        shared[thread_id] += src_ptr[i]* src_ptr[i];
    }

    __syncthreads();//make sure all data written to the shared memory

    //tree-like sum
    int offset = 1, mask = 1;

    while (offset < blockDim.x)
    {
        if ((thread_id & mask) == 0)
        {
            shared[thread_id] += shared[thread_id + offset];
        }

        offset += offset;
        mask = offset + mask;
        __syncthreads();
    }
    if (thread_id == 0)
    {
        ptr[block_id] = shared[0];
    }
}

template<typename T>
__global__ void one_d_max_kernel(T* result,int* index,const T* src_ptr,const int length)
{
    //use a shared memory
    __shared__ T shared[BIG_BLOCK_NUM];//so blockDim.x must be BIG_BLOCK_NUM
    __shared__ int max_index[BIG_BLOCK_NUM];
    
    const int thread_id = threadIdx.x; 
    const int block_id = blockIdx.x; 

    shared[thread_id] = FLOAT_MIN;//get the minimum of this type
    max_index[thread_id] = thread_id;
    
    for (size_t i = block_id * blockDim.x + thread_id; i < length; i = i + gridDim.x * blockDim.x)
    { 
        if (src_ptr[i] >shared[thread_id]) {
            max_index[thread_id] = i;
            shared[thread_id] = src_ptr[i];
        }
    } 
    
    __syncthreads();//make sure all data written to the shared memory

    //tree-like compare
    int offset = 1, mask = 1;

    while (offset < blockDim.x)
    {
        if ((thread_id & mask) == 0)
        {
            if(shared[thread_id]<shared[thread_id + offset]){
                max_index[thread_id]= max_index[thread_id + offset];
                shared[thread_id] = shared[thread_id + offset];
            }
        }

        offset += offset;
        mask = offset + mask;
        __syncthreads();
    }
    if (thread_id == 0)
    { 
        result[block_id] = shared[0];
        index[block_id] = max_index[0];
    } 
}

template<typename T>
__global__ void one_d_min_kernel(T* result,int* index,const T* src_ptr,const int length)
{
    //use a shared memory
    __shared__ T shared[BIG_BLOCK_NUM];//so blockDim.x must be BIG_BLOCK_NUM
    __shared__ int max_index[BIG_BLOCK_NUM];
    
    const int thread_id = threadIdx.x; 
    const int block_id = blockIdx.x; 

    shared[thread_id] = FLOAT_MAX;//get the minimum of this type
    max_index[thread_id] = thread_id;
    
    for (size_t i = block_id * blockDim.x + thread_id; i < length; i = i + gridDim.x * blockDim.x)
    { 
        if (src_ptr[i]<shared[thread_id]) {
            max_index[thread_id] = i;
            shared[thread_id] = src_ptr[i];
        }
    } 
    
    __syncthreads();//make sure all data written to the shared memory

    //tree-like compare
    int offset = 1, mask = 1;

    while (offset < blockDim.x)
    {
        if ((thread_id & mask) == 0)
        {
            if(shared[thread_id]>shared[thread_id + offset]){
                max_index[thread_id]= max_index[thread_id + offset];
                shared[thread_id] = shared[thread_id + offset];
            }
        }

        offset += offset;
        mask = offset + mask;
        __syncthreads();
    }
    if (thread_id == 0)
    { 
        result[block_id] = shared[0];
        index[block_id] = max_index[0];
    } 
}

template<typename T>//function used in two-dimensional columns
__global__ void d2_reduction_kernel(T* result, const T* src_ptr, const int length, const Array<int,2> length_vec, const Array<int,2> stride_vec, const int axis, const T init_val, T(*fp)(T,T))
{
    // length: the length of source array 'src_ptr'
    // result_length: the length of result array 'result'
    // strides: [n,1] for m*n matrices, [n*p,p,1] for m*n*p cubes
    // axis: 0,1 the reduction direction
    // fp: the function pointer for reduction operation, decorated with `__device__`
    const int thread_id = threadIdx.x;
    const int block_id = blockIdx.x;

    //one block deals with one column
    for(size_t j=block_id;j< length_vec[1];j=j+gridDim.x)
    {   
        //use a shared memory
        __shared__ T shared[BIG_BLOCK_NUM];//so blockDim.x must be BIG_BLOCK_NUM
        shared[thread_id] = init_val;//get the minimum of this type

        for (size_t i = thread_id;i< length_vec[0]; i = i + blockDim.x)
        { 
            int index = i * stride_vec[0] + j * stride_vec[1];
            shared[thread_id] = (*fp)(src_ptr[index], shared[thread_id]);  //fmaxf/fminf/sum/square_sum
        } 
        
        __syncthreads();//make sure all data written to the shared memory

        //tree-like compare
        int offset = 1, mask = 1;

        while (offset < blockDim.x)
        {
            if ((thread_id & mask) == 0)
            {
                shared[thread_id] = (*fp)(shared[thread_id], shared[thread_id + offset]);
            }

            offset += offset;
            mask = offset + mask;
            __syncthreads();
        }
        if (thread_id == 0)
        { 
            result[j] = shared[0];
        } 
    }
}

template<typename T>//function used in three-dimensional columns
__global__ void d3_reduction_kernel(T* result, const T* src_ptr, const int length, const Array<int,3> length_vec,const Array<int,3> stride_vec,const int step, const int axis, const T init_val, T(*fp)(T, T))
{
    // length: the length of source array 'src_ptr'
    // M,N,P: M*N*P cubes
    // axis: 0,1,2, the reduction direction
    // fp: the function pointer for reduction operation, decorated with `__device__`
    const int thread_id = threadIdx.x;
    const int block_idx = blockIdx.x;
    const int block_idy= blockIdx.y;
    
    //one block deals with one column
    for (size_t j = block_idx; j <length_vec[1]; j = j + gridDim.x)
    {
        for (size_t k = block_idy; k < length_vec[2]; k += gridDim.y)
        {
            //use a shared memory
            __shared__ T shared[BIG_BLOCK_NUM];//so blockDim.x must be BIG_BLOCK_NUM
            shared[thread_id] = init_val;//get the minimum of this type

            for (size_t i = thread_id; i<length_vec[0]; i = i + blockDim.x)
            {
                int index = i * stride_vec[0] + j * stride_vec[1] + k * stride_vec[2];
                shared[thread_id] = (*fp)(src_ptr[index], shared[thread_id]);  //fmaxf/fminf/sum/square_sum
            }

            __syncthreads();//make sure all data written to the shared memory
            
            //tree-like compare
            int offset = 1, mask = 1;

            while (offset < blockDim.x)
            {
                if ((thread_id & mask) == 0)
                {
                    shared[thread_id] = (*fp)(shared[thread_id], shared[thread_id + offset]);
                }

                offset += offset;
                mask = offset + mask;
                __syncthreads();
            }
            if (thread_id == 0)
            {
                result[j*step+k] = shared[0];
            }
        }
    }
}

template<typename T>
__global__ void matrix_trans_kernel(const T *A, T *B, const int M,const int N)//B is the output, A is M*N
{
    //+1 solves bank conflicts
    __shared__ float S[SHARED_MEMORY_DIM][SHARED_MEMORY_DIM + 1];
    // deal with SHARED_MEMORY_DIM*SHARED_MEMORY_DIM blocks
    // Comments below based on block1(bx=0,by=0) 
    int bx = blockIdx.x * SHARED_MEMORY_DIM;
    int by = blockIdx.y * SHARED_MEMORY_DIM;

    int nx1 = bx + threadIdx.x;//i
    int ny1 = by + threadIdx.y;//j
    if (nx1 <M && ny1 < N)
    {
        S[threadIdx.x][threadIdx.y] = A[nx1 * N +ny1 ];//S[i][j]=A[i][j]
    }
    __syncthreads();

    int nx2 = bx + threadIdx.y;//j
    int ny2 = by + threadIdx.x;//i
    if (nx2 < N && ny2 < M)//j<=N,i<=M
    {
        B[nx2 * M+ ny2] = S[threadIdx.x][threadIdx.y];//B[j][i]=S[i][j]
    }
}

template<typename T>
__global__ void identity_kernel(T*ptr, const int n)
{
    //one grid,one kernel,one thread
    for (size_t i =0; i < n; i++)
    {
        ptr[n*i+i]=1;
    }
}

template<typename T>
__global__ void linspace_kernel(T*ptr, const T start,const T step,const int num)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int steps = gridDim.x * gridDim.y * blockDim.x;

    for (size_t i = start_id; i < num; i = i + steps)
    {
        ptr[i]=start+i*step;
    }
}

template<typename T>
__global__ void fabs_kernel(const T* a, T* output, const int size)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;
    if constexpr (std::is_same<T, float>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = fabsf(a[i]);
        }
    }
    else if constexpr (std::is_same<T, double>::value)
    {
        for (size_t i = start_id; i < size; i = i + step)
        {
            output[i] = fabs(a[i]);
        }
    }
}

template<typename T>
__global__ void pow_kernel(const T* a, T* output, const int size, const size_t n)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x * gridDim.y * blockDim.x;
    for (size_t i = start_id; i < size; i = i + step)
    {
        T result = 1;
        for (int j = 0; j < n; j++)
        {
            result *= a[i];
        }
        output[i] = result;
    }
}

template<typename T>
__global__ void less_than_kernel(const T* a, T* output, const int size, const T val)
{
    const int block_idx = blockIdx.x;
    const int block_idy = blockIdx.y;
    const int thread_idx = threadIdx.x;

    const int start_id = thread_idx * gridDim.x * gridDim.y + block_idx * gridDim.y + block_idy;
    const int step = gridDim.x  * gridDim.y * blockDim.x;
    for (size_t i = start_id; i < size; i = i + step)
    {
        output[i] = (a[i]<val)?val:a[i];
    }
}