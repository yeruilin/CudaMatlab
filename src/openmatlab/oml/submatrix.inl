/**
 * @file submatrix.inl
 * @author Ruilin Ye
 * @brief Achievement of the calculation of the template class SubMatrix: *+-/
 * @comment Matrix multiplication of SubMatrix is achieved by implicit type conversion to Matrix,because it is more efficient.
 * @version 2.0
 * @date 2022-12-06
 * 
 * @copyright Copyright (c) 2022
 * 
 */

template<typename T, int NUM> std::ostream& operator<<(std::ostream& out, const SubMatrix<T, NUM>& submat) {
    for (int i = 0; i < submat.length(); i++) {
        out << submat[i] << " ";
    }
    return out;
};

/*Add two matrix item by item and return a new one. The two matrices are in GPU*/
template<typename T,int NUM> Matrix<T,NUM> operator*(const SubMatrix<T,NUM>& submat1, const SubMatrix<T,NUM>& submat2)
{
    assert(submat1.size()==submat2.size());
    assert(submat1.in_gpu());assert(submat2.in_gpu());

    int len=submat1.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub2sub_multi_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),submat2.get_ptr(),cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index()),
        Vector<int>(submat2.strides), Vector<int>(submat2.mat.get_strides()), Vector<int>(submat2.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,submat1.size(),true);
    return result; 
}

template<typename T,int NUM> 
Matrix<T,NUM> operator*(const SubMatrix<T,NUM>& submat, const Matrix<T,NUM>& mat)
{
    assert(submat.size()==mat.size());//the same shape
    assert(submat.in_gpu());assert(mat.device());
    int len=submat.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub_mat_multi_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat.get_ptr(),mat.get_ptr(),cuda_result,len,
        Vector<int>(submat.strides), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,submat.size(),true);
    return result;
}

template<typename T,int NUM> 
Matrix<T,NUM> operator*(const Matrix<T,NUM>& mat,const SubMatrix<T,NUM>& submat)
{
    assert(submat.size()==mat.size());//the same shape
    assert(submat.in_gpu());assert(mat.device());
    int len=submat.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub_mat_multi_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat.get_ptr(),mat.get_ptr(),cuda_result,len,
        Vector<int>(submat.strides), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,submat.size(),true);
    return result;
}
template<typename U, typename V,int NUM> Matrix<U,NUM> operator* (const V scalar, const SubMatrix<U,NUM>& submat1)
{
    assert(submat1.in_gpu());
    int len=submat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    sub_scalar_multi_by_item_kernel<U,V><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),scalar,cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,submat1.size(),true);
    return result;
}
template<typename U,typename V,int NUM> Matrix<U,NUM> operator* (const SubMatrix<U,NUM>& submat1, const V scalar)
{
    assert(submat1.in_gpu());
    int len=submat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    sub_scalar_multi_by_item_kernel<U,V><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),scalar,cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,submat1.size(),true);
    return result;
}

/*Add two matrix item by item and return a new one. The two matrices are in GPU*/
template<typename T,int NUM> 
Matrix<T,NUM> operator+(const SubMatrix<T,NUM>& submat1, const SubMatrix<T,NUM>& submat2)
{
    assert(submat1.size()==submat2.size());
    assert(submat1.in_gpu());
    assert(submat2.in_gpu());

    int len=submat1.length();

    T* cuda_result = NULL;
    CheckCudaStatus(cudaMalloc((void**)&cuda_result, sizeof(T) * len));

    auto parent_mat1 = submat1.mat.get_strides();
    auto parent_mat2 = submat2.mat.get_strides();

    sub2sub_add_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),submat2.get_ptr(),cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(parent_mat1), Vector<int>(submat1.get_start_index()),
        Vector<int>(submat2.strides), Vector<int>(parent_mat2), Vector<int>(submat2.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T, NUM> result(cuda_result, submat1.size(), true);
    return result;
}

template<typename T,int NUM> Matrix<T,NUM> operator+(const SubMatrix<T,NUM>& submat, const Matrix<T,NUM>& mat)
{
    assert(submat.size()==mat.size());//the same shape
    assert(submat.in_gpu());assert(mat.device());
    int len=submat.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub_mat_add_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat.get_ptr(),mat.get_ptr(),cuda_result,len,
        Vector<int>(submat.strides), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,submat.size(),true);
    return result;
}
template<typename T,int NUM> Matrix<T,NUM> operator+(const Matrix<T,NUM>& mat,const SubMatrix<T,NUM>& submat)
{
    assert(submat.size()==mat.size());//the same shape
    assert(submat.in_gpu());assert(mat.device());
    int len=submat.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub_mat_add_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat.get_ptr(),mat.get_ptr(),cuda_result,len,
        Vector<int>(submat.strides), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,submat.size(),true);
    return result;
}
template<typename U, typename V,int NUM> Matrix<U,NUM> operator+(const V scalar, const SubMatrix<U,NUM>& submat1)
{
    assert(submat1.in_gpu());
    int len=submat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    sub_scalar_add_by_item_kernel<U,V><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),scalar,cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,submat1.size(),true);
    return result; 
}
template<typename U,typename V,int NUM> Matrix<U,NUM> operator+(const SubMatrix<U,NUM>& submat1, const V scalar)
{
    assert(submat1.in_gpu());
    int len=submat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    sub_scalar_add_by_item_kernel<U,V><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),scalar,cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,submat1.size(),true);
    return result; 
}

/*Substract two matrix item by item and return a new one. The two matrices are in GPU*/
template<typename T,int NUM> Matrix<T,NUM> operator-(const SubMatrix<T,NUM>& submat1, const SubMatrix<T,NUM>& submat2)
{
    assert(submat1.size()==submat2.size());
    assert(submat1.in_gpu());assert(submat2.in_gpu());

    int len=submat1.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub2sub_sub_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),submat2.get_ptr(),cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index()),
        Vector<int>(submat2.strides), Vector<int>(submat2.mat.get_strides()), Vector<int>(submat2.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,submat1.size(),true);
    return result; 
}
template<typename T,int NUM> Matrix<T,NUM> operator-(const SubMatrix<T,NUM>& submat, const Matrix<T,NUM>& mat)
{
    assert(submat.size()==mat.size());//the same shape
    assert(submat.in_gpu());assert(mat.device());
    int len=submat.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub_mat_sub_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat.get_ptr(),mat.get_ptr(),cuda_result,len,
        Vector<int>(submat.strides), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,submat.size(),true);
    return result;
}
template<typename T,int NUM> Matrix<T,NUM> operator-(const Matrix<T,NUM>& mat,const SubMatrix<T,NUM>& submat)
{
    assert(submat.size()==mat.size());//the same shape
    assert(submat.in_gpu());assert(mat.device());
    int len=submat.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    mat_sub_sub_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat.get_ptr(),mat.get_ptr(),cuda_result,len,
        Vector<int>(submat.strides), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,submat.size(),true);
    return result;
}
template<typename U, typename V,int NUM> Matrix<U,NUM> operator-(const V scalar, const SubMatrix<U,NUM>& submat1)
{
    assert(submat1.in_gpu());
    int len=submat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    sub_scalar_sub_by_item_kernel<U,V><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),scalar,cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,submat1.size(),true);
    return result; 
}
template<typename U,typename V,int NUM> Matrix<U,NUM> operator-(const SubMatrix<U,NUM>& submat1, const V scalar)
{
    assert(submat1.in_gpu());
    int len=submat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    scalar_sub_sub_by_item_kernel<U,V><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),scalar,cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,submat1.size(),true);
    return result;
}

/*Divide two matrix item by item and return a new one. The two matrices are in GPU*/
//@warning: these methods do not examine whether dividers are zero
template<typename T,int NUM> Matrix<T,NUM> operator/(const SubMatrix<T,NUM>& submat1, const SubMatrix<T,NUM>& submat2)
{
    assert(submat1.size()==submat2.size());
    assert(submat1.in_gpu());assert(submat2.in_gpu());

    int len=submat1.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub2sub_divide_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),submat2.get_ptr(),cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index()),
        Vector<int>(submat2.strides), Vector<int>(submat2.mat.get_strides()), Vector<int>(submat2.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,submat1.size(),true);
    return result; 
}
template<typename T,int NUM> Matrix<T,NUM> operator/(const SubMatrix<T,NUM>& submat, const Matrix<T,NUM>& mat)
{
    assert(submat.size()==mat.size());//the same shape
    assert(submat.in_gpu());assert(mat.device());
    int len=submat.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    sub_mat_divide_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat.get_ptr(),mat.get_ptr(),cuda_result,len,
        Vector<int>(submat.strides), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,mat.size(),true);
    return result;
}
template<typename T,int NUM> Matrix<T,NUM> operator/(const Matrix<T,NUM>& mat,const SubMatrix<T,NUM>& submat)
{
    assert(submat.size()==mat.size());//the same shape
    assert(submat.in_gpu());assert(mat.device());
    int len=submat.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    mat_sub_divide_by_item_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(submat.get_ptr(),mat.get_ptr(),cuda_result,len,
        Vector<int>(submat.strides), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(cuda_result,mat.size(),true);
    return result;
}
template<typename U, typename V,int NUM> Matrix<U,NUM> operator/(const V scalar, const SubMatrix<U,NUM>& submat1)
{
    assert(submat1.in_gpu());
    int len=submat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    sub_scalar_divide_by_item_kernel<U,V><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),scalar,cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,submat1.size(),true);
    return result;
}
template<typename U,typename V,int NUM> Matrix<U,NUM> operator/(const SubMatrix<U,NUM>& submat1, const V scalar)
{
    assert(submat1.in_gpu());
    int len=submat1.length();

    U* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(U)*len));

    scalar_sub_divide_by_item_kernel<U,V><<<GRID_NUM,BLOCK_NUM>>>(submat1.get_ptr(),scalar,cuda_result,len,
        Vector<int>(submat1.strides), Vector<int>(submat1.mat.get_strides()), Vector<int>(submat1.get_start_index())
    );
    CheckCudaStatus(cudaGetLastError());

    Matrix<U,NUM> result(cuda_result,submat1.size(),true);
    return result;
}