/**
 * @file matrix_complex.inl
 * @author Ruilin Ye
 * @brief matrix complex interface
 * @version 2.0
 * @date 2022-12-05
 * 
 * @copyright Copyright (c) 2022
 * 
 */

/*complex override*/
template<int NUM> 
std::ostream& operator<<(std::ostream& out, const Matrix<cuComplex,NUM>& mat)
{
    for(int i=0;i<mat.length();i++)
    {
        out << mat[i].x;
        if(mat[i].y < 0)
            out << mat[i].y << "i" << std::endl;
        else
            out << "+" << mat[i].y << "i" << std::endl;
    }
    return out;
}

template<int NUM> 
std::ostream& operator<<(std::ostream& out, const Matrix<cuDoubleComplex,NUM>& mat)
{
    for(int i=0;i<mat.length();i++)
    {
        out << mat[i].x;
        if(mat[i].y < 0)
            out << mat[i].y << "i"<<std::endl;
        else
            out << "+" << mat[i].y << "i"<<std::endl;
    }
    return out;
}

template<int NUM>
Matrix<cuComplex,NUM> operator*(const Matrix<cuComplex,NUM>& mat1,const Matrix<cuComplex,NUM>& mat2)
{
    typedef cuComplex T;
    assert(mat1.device()==1);//must in GPU
    assert(mat2.device()==1);
    assert(mat1.size()==mat2.size());

    T* result_cuda;
    int len = mat1.length();
    
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(T) * len));

    multi_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),mat2.get_ptr(),result_cuda,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(result_cuda, mat1.size(),true);
    return result;
}

template<int NUM> 
Matrix<cuDoubleComplex,NUM> operator*(const Matrix<cuDoubleComplex,NUM>& mat1,const Matrix<cuDoubleComplex,NUM>& mat2)
{
    typedef cuDoubleComplex T;
    assert(mat1.device()==1);//must in GPU
    assert(mat2.device()==1);
    assert(mat1.size()==mat2.size());

    T* result_cuda;
    int len = mat1.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(T) * len));

    multi_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),mat2.get_ptr(),result_cuda,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(result_cuda, mat1.size(),true);
    return result;
}

template<typename T,int NUM> 
Matrix<T,NUM> operator*(const Matrix<T,NUM>& mat1,const Matrix<typename to_basic<T>::type,NUM>& mat2)
{
    assert(mat1.device()==1);//must in GPU
    assert(mat2.device()==1);
    assert(mat1.size()==mat2.size());

    T* result_cuda;
    int len = mat1.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(T) * len));

    multi_complex_float_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),mat2.get_ptr(),result_cuda,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(result_cuda, mat1.size(),true);
    return result;
}

template<typename T,int NUM> 
Matrix<T,NUM> operator*(const Matrix<typename to_basic<T>::type,NUM>& mat2, const Matrix<T,NUM>& mat1)
{
    assert(mat1.device()==1);//must in GPU
    assert(mat2.device()==1);
    assert(mat1.size()==mat2.size());

    T* result_cuda;
    int len = mat1.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(T) * len));

    multi_complex_float_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(),mat2.get_ptr(),result_cuda,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(result_cuda, mat1.size(),true);
    return result;
}

//2d*2d complex matrix multiply
inline Matrix<cuComplex, 2> operator^(const Matrix<cuComplex, 2>& mat1, const Matrix<float, 2>& mat2)
{
    typedef cuComplex T;
    std::vector<int> size1 = mat1.size();
    std::vector<int> size2 = mat2.size();

    assert(size1[1] == size2[0]);
    int M = size1[0]; int N = size1[1]; int K = size2[1];

    T* cuda_B;
    CheckCudaStatus(cudaMalloc((void**)&cuda_B, sizeof(T)*mat2.length()));
    to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat2.get_ptr(),cuda_B,mat2.length());

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T) * M * K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));

    T alpha = make_cuComplex(1, 0);
    T beta = make_cuComplex(0, 0);
    CheckCublasStatus(cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, cuda_B, K, mat1.get_ptr(), N, &beta, cuda_C, K));

    Matrix<T, 2> result(cuda_C, M, K, true);
    CheckCudaStatus(cudaGetLastError());

    CheckCublasStatus(cublasDestroy(handle));
    return result;
}

inline Matrix<cuComplex, 2> operator^(const Matrix<float, 2>& mat1, const Matrix<cuComplex, 2>& mat2)
{
    typedef cuComplex T;
    std::vector<int> size1 = mat1.size();
    std::vector<int> size2 = mat2.size();

    assert(size1[1] == size2[0]);
    int M = size1[0]; int N = size1[1]; int K = size2[1];

    T* cuda_A;
    CheckCudaStatus(cudaMalloc((void**)&cuda_A, sizeof(T) * mat1.length()));
    to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), cuda_A, mat1.length());
    CheckCudaStatus(cudaGetLastError());

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T) * M * K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));

    T alpha = make_cuComplex(1, 0);
    T beta = make_cuComplex(0, 0);
    CheckCublasStatus(cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, cuda_A, N, &beta, cuda_C, K));

    Matrix<T, 2> result(cuda_C, M, K, true);

    CheckCublasStatus(cublasDestroy(handle));
    return result;
}
inline Matrix<cuComplex, -1> operator^(const Matrix<cuComplex, 2>& mat1, const Matrix<float, -1>& mat2)//2d*1d
{
        typedef cuComplex T;
        std::vector<int> size1=mat1.size();
        std::vector<int> size2=mat2.size();

        //convert float to cucomplex
        T* cuda_B;
        CheckCudaStatus(cudaMalloc((void**)&cuda_B, sizeof(T)*mat2.length()));
        to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat2.get_ptr(),cuda_B,mat2.length());
        CheckCudaStatus(cudaGetLastError());

    assert(size1[1]==size2[0]);
    int M=size1[0];int N=size1[1];int K=1;

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T)*M*K));

    T alpha = make_cuComplex(1, 0);
    T beta = make_cuComplex(0, 0);
    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle)); 
    CheckCublasStatus(cublasCgemv(handle, CUBLAS_OP_T,N,M,&alpha,mat1.get_ptr(),N,cuda_B,1,&beta,cuda_C,1));

    Matrix<T,-1> result(cuda_C,M,true);

    CheckCublasStatus(cublasDestroy(handle));

    return result;
}

inline Matrix<cuComplex, -1> operator^(const Matrix<float, 2>& mat1, const Matrix<cuComplex, -1>& mat2)//2d*1d
{
    typedef cuComplex T;
    std::vector<int> size1 = mat1.size();
    std::vector<int> size2 = mat2.size();

    //convert float to cucomplex
    T* cuda_A;
    CheckCudaStatus(cudaMalloc((void**)&cuda_A, sizeof(T) * mat1.length()));
    to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), cuda_A, mat1.length());
    CheckCudaStatus(cudaGetLastError());

    assert(size1[1] == size2[0]);
    int M = size1[0]; int N = size1[1]; int K = 1;

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T) * M * K));

    T alpha = make_cuComplex(1, 0);
    T beta = make_cuComplex(0, 0);
    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));
    CheckCublasStatus(cublasCgemv(handle, CUBLAS_OP_T, N, M, &alpha, cuda_A, N, mat2.get_ptr(), 1, &beta, cuda_C, 1));

    Matrix<T, -1> result(cuda_C, M, true);

    CheckCublasStatus(cublasDestroy(handle));

    return result;
}

inline Matrix<cuComplex, 1> operator^(const Matrix<cuComplex, 1>& mat1, const Matrix<float, 2>& mat2)//1d*2d
{
    typedef cuComplex T;
    std::vector<int> size1 = mat1.size();
    std::vector<int> size2 = mat2.size();

    //convert float to cucomplex
    T* cuda_B;
    CheckCudaStatus(cudaMalloc((void**)&cuda_B, sizeof(T) * mat2.length()));
    to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat2.get_ptr(), cuda_B, mat2.length());
    CheckCudaStatus(cudaGetLastError());

    assert(size1[0] == size2[0]);
    int M = 1; int N = size1[0]; int K = size2[1];

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T) * M * K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));
    
    T alpha = make_cuComplex(1, 0);
    T beta = make_cuComplex(0, 0);

    CheckCublasStatus(cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, cuda_B, K, mat1.get_ptr(), N, &beta, cuda_C, K));

    Matrix<T, 1> result(cuda_C, K, true);

    CheckCublasStatus(cublasDestroy(handle));
    return result;
}

inline Matrix<cuComplex, 1> operator^(const Matrix<float, 1>& mat1, const Matrix<cuComplex, 2>& mat2)//1d*2d
{
    typedef cuComplex T;
    std::vector<int> size1 = mat1.size();
    std::vector<int> size2 = mat2.size();

    //convert float to cucomplex
    T* cuda_A;
    CheckCudaStatus(cudaMalloc((void**)&cuda_A, sizeof(T) * mat1.length()));
    to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), cuda_A, mat1.length());
    CheckCudaStatus(cudaGetLastError());

    assert(size1[0] == size2[0]);
    int M = 1; int N = size1[0]; int K = size2[1];

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T) * M * K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));

    T alpha = make_cuComplex(1, 0);
    T beta = make_cuComplex(0, 0);

    CheckCublasStatus(cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K, cuda_A, N, &beta, cuda_C, K));

    Matrix<T, 1> result(cuda_C, K, true);

    CheckCublasStatus(cublasDestroy(handle));
    return result;
}

inline Matrix<cuComplex, 1> operator^(const Matrix<cuComplex, 1>& mat1, const Matrix<float, -1>& mat2)//1d dot product
{
    typedef cuComplex T;
    std::vector<int> size1 = mat1.size();
    std::vector<int> size2 = mat2.size();

    //convert float to cucomplex
    T* cuda_B;
    CheckCudaStatus(cudaMalloc((void**)&cuda_B, sizeof(T) * mat2.length()));
    to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat2.get_ptr(), cuda_B, mat2.length());
    CheckCudaStatus(cudaGetLastError());

    assert(size1[0] == size2[0]);
    int M=size1[0];

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T) * 1));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle)); 
    CheckCublasStatus(cublasCdotu(handle, M,mat1.get_ptr(),1,cuda_B,1,cuda_C));
    Matrix<T,1> result(cuda_C,1,true);

    CheckCublasStatus(cublasDestroy(handle));

    return result;
}
inline Matrix<cuComplex, 1> operator^(const Matrix<float, 1>& mat1, const Matrix<cuComplex, -1>& mat2)//1d dot product
{
    typedef cuComplex T;
    std::vector<int> size1 = mat1.size();
    std::vector<int> size2 = mat2.size();

    //convert float to cucomplex
    T* cuda_A;
    CheckCudaStatus(cudaMalloc((void**)&cuda_A, sizeof(T) * mat1.length()));
    to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), cuda_A, mat1.length());
    CheckCudaStatus(cudaGetLastError());

    assert(size1[0] == size2[0]);
    int M = size1[0];

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T) * 1));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));
    CheckCublasStatus(cublasCdotu(handle, M, cuda_A, 1, mat2.get_ptr(), 1, cuda_C));
    Matrix<T,1> result(cuda_C, 1, true);

    CheckCublasStatus(cublasDestroy(handle));

    return result;
}

inline Matrix<cuComplex, 2> operator^(const Matrix<cuComplex, -1>& mat1, const Matrix<float, 1>& mat2)//1d out product
{
    typedef cuComplex T;
    std::vector<int> size1 = mat1.size();
    std::vector<int> size2 = mat2.size();

    //convert float to cucomplex
    T* cuda_B;
    CheckCudaStatus(cudaMalloc((void**)&cuda_B, sizeof(T) * mat2.length()));
    to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat2.get_ptr(), cuda_B, mat2.length());
    CheckCudaStatus(cudaGetLastError());

    assert(size1[0] == size2[0]);

    int M = size1[0]; int N = 1; int K = size2[0];

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T) * M * K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));

    T alpha = make_cuComplex(1, 0);
    T beta = make_cuComplex(0, 0);
    CheckCublasStatus(cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, cuda_B, K, mat1.get_ptr(), N, &beta, cuda_C, K));

    Matrix<T, 2> result(cuda_C, M, K, true);

    CheckCublasStatus(cublasDestroy(handle));
    return result;
}

inline Matrix<cuComplex, 2> operator^(const Matrix<float, -1>& mat1, const Matrix<cuComplex, 1>& mat2)//1d out product
{
    typedef cuComplex T;
    std::vector<int> size1 = mat1.size();
    std::vector<int> size2 = mat2.size();

    //convert float to cucomplex
    T* cuda_A;
    CheckCudaStatus(cudaMalloc((void**)&cuda_A, sizeof(T) * mat1.length()));
    to_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), cuda_A, mat1.length());
    CheckCudaStatus(cudaGetLastError());

    assert(size1[0] == size2[0]);

    int M = size1[0]; int N = 1; int K = size2[0];

    T* cuda_C;
    CheckCudaStatus(cudaMalloc((void**)&cuda_C, sizeof(T) * M * K));

    cublasHandle_t handle;
    CheckCublasStatus(cublasCreate(&handle));

    T alpha = make_cuComplex(1, 0);
    T beta = make_cuComplex(0, 0);
    CheckCublasStatus(cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, mat2.get_ptr(), K,cuda_A , N, &beta, cuda_C, K));

    Matrix<T, 2> result(cuda_C, M, K, true);

    CheckCublasStatus(cublasDestroy(handle));
    return result;
}

/*complex divide*/
template<typename T, int NUM>
Matrix<typename std::enable_if<is_complex_type<T>::value, T>::type, NUM>
    operator/(const Matrix<T, NUM>& mat1, const Matrix<typename to_basic<T>::type, NUM>& mat2)
{
    assert(mat1.device());
    assert(mat1.device());
    assert(mat1.size() == mat2.size());
    int len = mat1.length();

    typedef typename  to_basic<T>::type data_t;
    //convert float to cucomplex
    T* ptr;
    CheckCudaStatus(cudaMalloc((void**)&ptr, sizeof(T) * len));
    divide_complex__float_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), mat2.get_ptr(), ptr, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T, NUM> result(ptr, mat1.size(), true);
    return result;
};

template<int NUM>
Matrix<cuComplex, NUM> operator/(const Matrix<cuComplex, NUM>& mat1, const float scalar)
{
    assert(mat1.device());
    int len = mat1.length();
    typedef cuComplex data_t;

    data_t* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)&cuda_result, sizeof(data_t) * len));

    divide_complex__scalar_kernel<data_t> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), scalar, cuda_result, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<data_t, NUM> result(cuda_result, mat1.size(), true);
    return result;
}

template<int NUM>
Matrix<cuDoubleComplex, NUM> operator/(const Matrix<cuDoubleComplex, NUM>& mat1, const double scalar)
{
    assert(mat1.device());
    int len = mat1.length();
    typedef cuDoubleComplex data_t;

    data_t* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)&cuda_result, sizeof(data_t) * len));

    divide_complex__scalar_kernel<data_t> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), scalar, cuda_result, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<data_t, NUM> result(cuda_result, mat1.size(), true);
    return result;
}

template<int NUM>
Matrix<cuComplex, NUM> operator/(const Matrix<cuComplex, NUM>& mat1, const Matrix<cuComplex, NUM>& mat2)
{
    typedef cuComplex T;
    assert(mat1.device() == 1);//must in GPU
    assert(mat2.device() == 1);
    assert(mat1.size() == mat2.size());

    T* result_cuda;
    int len = mat1.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(T) * len));

    divide_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), mat2.get_ptr(), result_cuda, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T, NUM> result(result_cuda, mat1.size(), true);
    return result;
}
template<int NUM>
Matrix<cuDoubleComplex, NUM> operator/(const Matrix<cuDoubleComplex, NUM>& mat1,
    const Matrix<cuDoubleComplex, NUM>& mat2)
{
    typedef cuDoubleComplex T;
    assert(mat1.device() == 1);//must in GPU
    assert(mat2.device() == 1);
    assert(mat1.size() == mat2.size());

    T* result_cuda;
    int len = mat1.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(T) * len));

    divide_complex_kernel<T> << <dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat1.get_ptr(), mat2.get_ptr(), result_cuda, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T, NUM> result(result_cuda, mat1.size(), true);
    return result;
}