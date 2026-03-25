/**
 * @file matrix.inl
 * @author Ruilin Ye
 * @brief 
 * @version 0.1
 * @date 2022-11-25
 * 
 * @copyright Copyright (c) 2022
 * 
 */

#pragma once

inline uint16_t int2uint(int x)
{
    if (x >= 0)
        return x;
    else
        4294967296 + x;//2^32+x
}
inline std::vector<uint32_t> get_strides_from_dim(const std::vector<uint32_t>& dims)//used in `transpose`
{
    std::vector<uint32_t> strides(dims.size(), 1);
    for (int i = dims.size() - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    return strides;
}

template<typename T,int NUM> 
std::ostream& operator<<(std::ostream& out, const Matrix<T,NUM>& mat)
{
    int len=mat.length();
    for(int i=0;i<len-1;i++)
    {
        out<<mat[i]<<"\n";
    }
    out<<mat[len-1]<<std::endl;
    return out;
}

/*multiply in float*/
//2d*2d
template<typename data_t>
inline Matrix<data_t,2> operator^(const Matrix<data_t,2>& mat1,const Matrix<data_t,2>& mat2)
{
    std::vector<int> size1=mat1.size();
    std::vector<int> size2=mat2.size();

    assert(size1[1]==size2[0]);
    int M=size1[0];int N=size1[1];int K=size2[1];

    data_t* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(data_t)*M*K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));
    //here we should use CUBLAS_OP_T, because cuda stores data column-by-column
    if  constexpr (std::is_same<data_t, double>::value)
    {
        data_t alpha = 1;
        data_t beta = 0;
        CheckCublasStatus(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    else if constexpr (std::is_same<data_t, float>::value){
        data_t alpha = 1;
        data_t beta = 0;
        CheckCublasStatus(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    else if constexpr (std::is_same<data_t, cuComplex>::value) {
        data_t alpha = make_cuComplex(1,0);
        data_t beta = make_cuComplex(0,0);
        CheckCublasStatus(cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    else if constexpr (std::is_same<data_t, cuDoubleComplex>::value) {
        data_t alpha = make_cuDoubleComplex(1,0);
        data_t beta = make_cuDoubleComplex(0,0);
        CheckCublasStatus(cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }

    Matrix<data_t,2> result(cuda_C,M,K,true);

    CheckCublasStatus(cublasDestroy(handle));

    return result;
}
//2d*1d
template<typename data_t>
inline Matrix<data_t,-1> operator^(const Matrix<data_t,2>& mat1,const Matrix<data_t,-1>& mat2)
{
    std::vector<int> size1=mat1.size();
    std::vector<int> size2=mat2.size();

    assert(size1[1]==size2[0]);
    int M=size1[0];int N=size1[1];int K=1;

    data_t* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(data_t)*M*K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle)); 
    if constexpr (std::is_same<data_t, double>::value)
    {
        data_t alpha = 1;
        data_t beta = 0;
        CheckCublasStatus(cublasDgemv(handle, CUBLAS_OP_T, N, M, &alpha, mat1.get_ptr(), N, mat2.get_ptr(), 1, &beta, cuda_C, 1));
    }
    else if constexpr (std::is_same<data_t, float>::value)
    {
        data_t alpha = 1;
        data_t beta = 0;
        CheckCublasStatus(cublasSgemv(handle, CUBLAS_OP_T, N, M, &alpha, mat1.get_ptr(), N, mat2.get_ptr(), 1, &beta, cuda_C, 1));
    }
    else if constexpr (std::is_same<data_t, cuComplex>::value)
    {
        data_t alpha = make_cuComplex(1,0);
        data_t beta = make_cuComplex(0,0);
        CheckCublasStatus(cublasCgemv(handle, CUBLAS_OP_T, N, M, &alpha, mat1.get_ptr(), N, mat2.get_ptr(), 1, &beta, cuda_C, 1));
    }
    else if constexpr (std::is_same<data_t, cuDoubleComplex>::value)
    {
        data_t alpha = make_cuDoubleComplex(1,0);
        data_t beta = make_cuDoubleComplex(0,0);
        CheckCublasStatus(cublasZgemv(handle, CUBLAS_OP_T, N, M, &alpha, mat1.get_ptr(), N, mat2.get_ptr(), 1, &beta, cuda_C, 1));
    }
    Matrix<data_t,-1> result(cuda_C,M,true);

    CheckCublasStatus(cublasDestroy(handle));

    return result;
}

//1d*2d
template<typename data_t>
inline Matrix<data_t,1> operator^(const Matrix<data_t,1>& mat1,const Matrix<data_t,2>& mat2)
{
    // seen as a matrix multiple
    std::vector<int> size1=mat1.size();
    std::vector<int> size2=mat2.size();

    assert(size1[0]==size2[0]);
    int M=1;int N=size1[0];int K=size2[1];

    data_t* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(data_t)*M*K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));
    //here we should use CUBLAS_OP_T, because cuda stores data column-by-column
    if constexpr (std::is_same<data_t, double>::value)
    {
        data_t alpha = 1;
        data_t beta = 0;
        CheckCublasStatus(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    else if constexpr (std::is_same<data_t, float>::value)
    {
        data_t alpha = 1;
        data_t beta = 0;
        CheckCublasStatus(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    else if constexpr (std::is_same<data_t, cuComplex>::value)
    {
        data_t alpha = make_cuComplex(1,0);
        data_t beta = make_cuComplex(0,0);
        CheckCublasStatus(cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    else if constexpr (std::is_same<data_t, cuDoubleComplex>::value)
    {
        data_t alpha = make_cuDoubleComplex(1,0);
        data_t beta = make_cuDoubleComplex(0,0);
        CheckCublasStatus(cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    
    Matrix<data_t,1> result(cuda_C,K,true);

    CheckCublasStatus(cublasDestroy(handle));
    return result;
}

//1d*1d dot product
template<typename data_t>
inline Matrix<data_t,1> operator^(const Matrix<data_t,1>& mat1,const Matrix<data_t,-1>& mat2)
{
    std::vector<int> size1=mat1.size();
    std::vector<int> size2=mat2.size();

    assert(size1[0]==size2[0]);
    int M=size1[0];

    data_t* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(data_t) * 1));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle)); 
    if constexpr (std::is_same<data_t, double>::value)
    {
        CheckCublasStatus(cublasDdot(handle, M, mat1.get_ptr(), 1, mat2.get_ptr(), 1, cuda_C));
    }
    else if constexpr (std::is_same<data_t, float>::value)
    {
        CheckCublasStatus(cublasSdot(handle, M, mat1.get_ptr(), 1, mat2.get_ptr(), 1, cuda_C));
    }
    else if constexpr (std::is_same<data_t, cuComplex>::value)
    {
        CheckCublasStatus(cublasCdotu(handle, M, mat1.get_ptr(), 1, mat2.get_ptr(), 1, cuda_C));
    }
    else if constexpr (std::is_same<data_t, cuDoubleComplex>::value)
    {
        CheckCublasStatus(cublasZdotu(handle, M, mat1.get_ptr(), 1, mat2.get_ptr(), 1, cuda_C));
    }
    
    Matrix<data_t,1> result(cuda_C,1,true);

    CheckCublasStatus(cublasDestroy(handle));

    return result;
}

//1d*1d out product
template<typename data_t>
inline Matrix<data_t,2> operator^(const Matrix<data_t,-1>& mat1,const Matrix<data_t,1>& mat2)
{
    std::vector<int> size1=mat1.size();
    std::vector<int> size2=mat2.size();

    assert(size1[0]==size2[0]);

    int M=size1[0];int N=1;int K=size2[0];

    data_t* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(data_t)*M*K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));
    //here we should use CUBLAS_OP_T, because cuda stores data column-by-column
    if constexpr (std::is_same<data_t, double>::value)
    {
        data_t alpha = 1;
        data_t beta = 0;
        CheckCublasStatus(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    else if constexpr (std::is_same<data_t, float>::value)
    {
        data_t alpha = 1;
        data_t beta = 0;
        CheckCublasStatus(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    else if constexpr (std::is_same<data_t, cuComplex>::value)
    {
        data_t alpha = make_cuComplex(1,0);
        data_t beta = make_cuComplex(0, 0);
        CheckCublasStatus(cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }
    else if constexpr (std::is_same<data_t, cuDoubleComplex>::value)
    {
        data_t alpha = make_cuDoubleComplex(1, 0);
        data_t beta = make_cuDoubleComplex(0, 0);
        CheckCublasStatus(cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, mat1.get_ptr(), N, &beta, cuda_C, K));
    }

    Matrix<data_t,2> result(cuda_C,M,K,true);

    CheckCublasStatus(cublasDestroy(handle));
    return result;
}

//multiply item by item
template<typename T,int NUM>
Matrix<T,NUM> operator*(const Matrix<T,NUM>& mat1,const Matrix<T,NUM>& mat2)
{
    assert(mat1.size()==mat2.size());
    assert(mat1.device());assert(mat2.device());
    int len=mat1.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    multi_by_item_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),mat2.get_ptr(),cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,mat1.size(),true);
    return result; 

    /* 
        * Warning: in the main program, we will use :
        * Matrix<float> result = multi_by_item(mat2,mat2);
        * When returns, the local variable first copies to a temporary variable(Copy Constructor)
        * then assigns the temporary variable to a new object(Assignment Constructor).
        * In this situation, pointers created by `new` or `malloc` can be fred many times if we do not override those constructors.
        * This pointer is created in a local domain and is fred when return. The pointer in the new object now points to a fred memory.
        * So we should rewrite the Assignment Constructor to avoid this situation.
        * 
        * This call is not efficient
        */
}

template<typename U,typename V,int NUM> 
Matrix<U,NUM> operator*(const Matrix<U,NUM>& mat1, const V scalar)
{
    assert(mat1.device());
    int len=mat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    multi_scalar_kernel<U,V> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),scalar,cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,mat1.size(),true);
    return result;
};

template<typename U,typename V,int NUM> 
Matrix<U,NUM> operator*(const V scalar,const Matrix<U,NUM>& mat1)
{
    assert(mat1.device());
    int len=mat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    multi_scalar_kernel<U,V> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),scalar,cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,mat1.size(),true);
    return result;
};

//Add item by item
template<typename T,int NUM>
Matrix<T,NUM> operator+(const Matrix<T,NUM>& mat1,const Matrix<T,NUM>& mat2)
{
    assert(mat1.size()==mat2.size());
    assert(mat1.device());
    assert(mat2.device());
    int len=mat1.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    add_by_item_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),mat2.get_ptr(),cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,mat1.size(),true);
    return result;
}

template<typename U,typename V,int NUM> 
Matrix<U,NUM> operator+(const Matrix<U,NUM>& mat1, const V scalar)
{
    assert(mat1.device());
    int len=mat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    add_scalar_kernel<U,V> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),scalar,cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,mat1.size(),true);
    return result;
};

template<typename U,typename V,int NUM> 
Matrix<U,NUM> operator+(const V scalar,const Matrix<U,NUM>& mat1)
{
    assert(mat1.device());
    int len=mat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    add_scalar_kernel<U,V> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),scalar,cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,mat1.size(),true);
    return result;
};

//Subtract item by item
template<typename T,int NUM>
Matrix<T,NUM> operator-(const Matrix<T,NUM>& mat1,const Matrix<T,NUM>& mat2)
{
    assert(mat1.size()==mat2.size());
    assert(mat1.device());assert(mat2.device());
    int len=mat1.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub_by_item_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),mat2.get_ptr(),cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,mat1.size(),true);
    return result;
}

template<typename U,typename V,int NUM> 
Matrix<U,NUM> operator-(const Matrix<U,NUM>& mat1, const V scalar)
{
    assert(mat1.device());
    int len=mat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    sub_scalar_kernel<U,V> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),scalar,cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,mat1.size(),true);
    return result;
};

template<typename U,typename V,int NUM> 
Matrix<U,NUM> operator-(const V scalar,const Matrix<U,NUM>& mat1)
{
    assert(mat1.device());
    int len=mat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    sub_scalar_kernel2<U,V> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),scalar,cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,mat1.size(),true);
    return result;
};

//Divide item by item
template<typename T,int NUM>
Matrix<T,NUM> operator/(const Matrix<T,NUM>& mat1,const Matrix<T,NUM>& mat2)
{
    assert(mat1.size()==mat2.size());
    assert(mat1.device());assert(mat2.device());
    int len=mat1.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    divide_by_item_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),mat2.get_ptr(),cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,mat1.size(),true);
    return result;
}

template<typename U,typename V,int NUM> 
Matrix<U,NUM> operator/(const Matrix<U,NUM>& mat1, const V scalar)
{
    assert(mat1.device());
    int len=mat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    divide_scalar_kernel<U,V> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),scalar,cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,mat1.size(),true);
    return result;
};

template<typename U, typename V, int NUM>
Matrix<U, NUM> operator/(const V scalar, const Matrix<U, NUM>& mat1)
{
    assert(mat1.device());
    int len = mat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)&cuda_result, sizeof(U) * len));

    divide_scalar_kernel2<U, V> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), scalar, cuda_result, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<U, NUM> result(cuda_result, mat1.size(), true);
    return result;
};

//judge every elements in two matrices, return  Matrix<T,NUM> instead of Matrix<bool,NUM>
template<typename T,int NUM>
Matrix<T,NUM> operator==(const Matrix<T,NUM>& mat1,const Matrix<T,NUM>& mat2)
{
    assert(mat1.size()==mat2.size());
    assert(mat1.device()==1);assert(mat2.device()==1);

    int len=mat1.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    mat_equal_kernel<<<dim3(GRID_NUM, GRID_NUM),BLOCK_NUM>>>(mat1.get_ptr(),mat2.get_ptr(),cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,mat1.size(),true);
    return result; 
}

template<typename T>
Matrix<T,2> Matrix<T,2>::t() const//2d matrix transpose, use shared memory
{
    assert(this->device());

    int len=length();
    std::vector<int> size = this->size();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));
    
    dim3 blockdim(SHARED_MEMORY_DIM, SHARED_MEMORY_DIM, 1);//this dimension is unchangable for the transpose kernel
    matrix_trans_kernel<<<1, blockdim >>>(this->get_ptr(),cuda_result, size[0], size[1]);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,2> result(cuda_result, size[1], size[0],true);
    return result; 
}

template<typename T>
Matrix<T,-1> Matrix<T,1>::t() const//row to col
{
    assert(this->device());

    int len=length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));
    CheckCudaStatus(cudaMemcpy(cuda_result,this->get_ptr(),sizeof(T)*len, cudaMemcpyDeviceToDevice));

    Matrix<T,-1> result(cuda_result,len,true);

    return result; 
}

template<typename T>
Matrix<T,1> Matrix<T,-1>::t() const//col to row
{
    assert(this->device());

    int len=length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));
    CheckCudaStatus(cudaMemcpy(cuda_result,this->get_ptr(),sizeof(T)*len, cudaMemcpyDeviceToDevice));

    Matrix<T,1> result(cuda_result,len,true);

    return result; 
}