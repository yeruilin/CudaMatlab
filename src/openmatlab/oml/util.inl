/**
* @file util.inl
* @author Ruilin Ye
* @brief Achieve basic API in Matrix
* @version 2.0
* @date 2022-11-27
* 
* @copyright Copyright (c) 2022
* 
*/

/*transpose based on axis array `perms`*/
template<typename T,int NUM>
Matrix<T,NUM> transpose(const Matrix<T,NUM>& mat,const std::array<int,NUM>& perms)
{
    std::vector<int> size=mat.size();
    std::vector<uint32_t> dims_in;//input dimension
    for (int i = 0; i < mat.D; i++)
    {
        dims_in.push_back(int2uint(size[i]));
    }
    std::vector<uint32_t> dims_out(perms.size(),0);//output dimension
    for (int i = 0; i < perms.size(); ++i)
    {
        dims_out[i] = dims_in[perms[i]];
    }
    std::vector<uint32_t> strides_in = get_strides_from_dim(dims_in);//how many strides used in every dimension in input
    std::vector<uint32_t> strides_out = get_strides_from_dim(dims_out);//how many strides used in every dimension in output

    const int UNROLL = 8 / sizeof(T);//deal with `UNROLL` elements simultaneously 
    const int BLOCK_SIZE = 16;
    size_t all_cnt = mat.length();//the total number of elements
    const int GRID_SIZE = (all_cnt + BLOCK_SIZE * UNROLL - 1) / (BLOCK_SIZE * UNROLL);
        
    const int num_axes = perms.size();//how many dimensions to transpose, perms.size()

    //result
    T* cuda_ptr;
    CheckCudaStatus(cudaMalloc((void**)&cuda_ptr, sizeof(T) * all_cnt));

    uint32_t* perms_ptr=(uint32_t*)malloc(sizeof(uint32_t)* num_axes);
    uint32_t* strides_in_ptr = (uint32_t*)malloc(sizeof(uint32_t) * num_axes);
    uint32_t* strides_out_ptr= (uint32_t*)malloc(sizeof(uint32_t) * num_axes);

    Matrix<uint32_t,1> perms_array(perms_ptr,num_axes,false,false);
    Matrix<uint32_t,1> strides_in_array(strides_in_ptr,num_axes,false,false);
    Matrix<uint32_t,1> strides_out_array(strides_out_ptr,num_axes,false,false);

    for (int i = 0; i < num_axes; i++) {
        perms_array[i] = perms[i];
        strides_in_array[i] = strides_in[i];
        strides_out_array[i] = strides_out[i];
    }

    perms_array.to("gpu");
    strides_in_array.to("gpu");
    strides_out_array.to("gpu");
        
    transpose_kernel_v0<UNROLL, BLOCK_SIZE, T>
        << <GRID_SIZE, BLOCK_SIZE, 0 >> > (mat.get_ptr(), cuda_ptr,//data_in_dev and data_out_dev are given ny users in GPU
            perms_array.get_ptr(), strides_in_array.get_ptr(), strides_out_array.get_ptr(),num_axes, all_cnt);
    CheckCudaStatus(cudaGetLastError());
        
    Base newbase(cuda_ptr, dims_out, true);
    Matrix<T,NUM> result(newbase);

    return result;
}

template<typename T,int NUM> 
Base<T> reshape(const Matrix<T,NUM>& mat, std::vector<int> new_shape)
{
    Base newbase(mat.base);
    newbase.reshape(new_shape);
        
    return newbase;
}

/*Get a matrix filled with zero */
template<typename T> 
Matrix<T,1> zeros(const int i1,bool in_gpu)//1d 
{
    int len=i1;
    if(in_gpu)
    {
        T* ptr;
        CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*len));
        CheckCudaStatus(cudaMemset(ptr, 0, sizeof(T)*len));
        Matrix<T,1> result(ptr,i1,true);
        return result;
    }
    else{
        T* ptr=(T*)malloc(sizeof(T)*len);
        memset(ptr,0,sizeof(T)*len);
        Matrix<T,1> result(ptr,i1,false);
        return result;
    }
}

template<typename T> 
Matrix<T,2> zeros(const int i1,const int i2,bool in_gpu)//2d
{
    int len=i1*i2;
    if(in_gpu)
    {
        T* ptr;
        CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*len));
        CheckCudaStatus(cudaMemset(ptr, 0, sizeof(T)*len));
        Matrix<T,2> result(ptr,i1,i2,true);
        return result;
    }
    else{
        T* ptr=(T*)malloc(sizeof(T)*len);
        memset(ptr,0,sizeof(T)*len);
        Matrix<T,2> result(ptr,i1,i2,false);
        return result;
    }
} 
template<typename T> Matrix<T,3> zeros(const int i1,const int i2,const int i3,bool in_gpu)//3d
{
    int len=i1*i2*i3;
    if(in_gpu)
    {
        T* ptr;
        CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*len));
        CheckCudaStatus(cudaMemset(ptr, 0, sizeof(T)*len));
        Matrix<T,3> result(ptr,i1,i2,i3,true);
        return result;
    }
    else{
        T* ptr=(T*)malloc(sizeof(T)*len);
        memset(ptr,0,sizeof(T)*len);
        Matrix<T,3> result(ptr,i1,i2,i3,false);
        return result;
    }
}

template<typename T> Base<T> zeros(const std::vector<int>& shape,bool in_gpu)
{
    int len = 1;
    for (int i = 0; i < shape.size(); i++)
    {
        len *= shape[i];
    }

    if(in_gpu)
    {
        T* ptr;
        CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*len));
        CheckCudaStatus(cudaMemset(ptr, 0, sizeof(T)*len));
        Base<T> result(ptr,shape,true);
        return result;
    }
    else{
        T* ptr = (T*)malloc(sizeof(T) * len);
        memset(ptr, 0, sizeof(T) * len);
        Base<T> result(ptr, shape);
        return result;
    }
}


/*Get a identity matrix(2d) */
template<typename T> Matrix<T,2> identity(const int n,bool in_gpu)//n*n identity
{
    int len = n * n;
    if(in_gpu)
    {
        T* ptr;
        CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*len));
        CheckCudaStatus(cudaMemset(ptr,0,sizeof(T)*len));

        identity_kernel<T><<<1,1>>>(ptr,n);
        CheckCudaStatus(cudaGetLastError());

        Matrix<T,2> result(ptr,n,n,true);
        return result;
    }
    else{
        T* ptr = (T*)malloc(sizeof(T) * len);
        memset(ptr, 0, sizeof(T) * len);

        Matrix<T,2> result(ptr,n,n,false);
        #pragma omp parallel
        for (int i = 0; i < n; i++)
            result(i,i)= 1;
        return result;
    }
}

template<typename T> 
Matrix<T,1> linspace(const T start, const T end,const int num)
{
    assert(num>1);
        
    T* ptr;
    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*num));

    T step=(end-start)/(num-1);
    linspace_kernel<T><<<dim3(GRID_NUM, GRID_NUM),BLOCK_NUM>>>(ptr,start,step,num);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,1> result(ptr,num,true);
    return result;
}

template<typename T,int NUM> 
Matrix<T,NUM> repmat(const Matrix<T,NUM>& mat, const std::array<int,NUM>& rep_array)
{
    assert(mat.device());

    int total_len=1;
    std::vector<int> size_=mat.size();
    std::vector<int> new_size(NUM,0);//new shape 

    for(int i=0;i<NUM;i++){
        new_size[i]=size_[i]*rep_array[i];
        total_len*=new_size[i];
    }

    T* ptr;
    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*total_len));
    CheckCudaStatus(cudaMemset(ptr,0, sizeof(T) * total_len));
        
    int dim=NUM-1;
    T* src_ptr=mat.get_ptr();//At first, src_ptr is the origin data

    while(dim>=0){
        int repeat_number=1;
        for(int i=0;i<dim;i++)
        {
            repeat_number*=size_[i]; //for dim=1, repeat_number=nx
        }
        int output_strides=1;
        for(int i=dim;i<NUM;i++)
        {
            output_strides*=size_[i]*rep_array[i]; //for dim=1, input_strides=ny*NY*nz*NZ
        }
        int input_strides=output_strides/rep_array[dim];//for dim=1, input_strides=ny*nz*NZ

        for(int i=repeat_number-1;i>=0;i--)//copy from right to left. otherwise data might be overwritten
        {
            for(int j=0;j<rep_array[dim];j++)
            {
                CheckCudaStatus(cudaMemcpy(ptr+i*output_strides+j*input_strides,src_ptr+i*input_strides,sizeof(T)*input_strides,cudaMemcpyDeviceToDevice));
            }
        }
        dim--;
        src_ptr=ptr;
    }

    Matrix<T,NUM> result(ptr,new_size,true);
    return result;
}
    
template<typename T> 
std::array<Matrix<T,3>,3> ndgrid(const Matrix<T,1>& x, const Matrix<T,1>&y, const Matrix<T,1>&z)
{
    assert(x.device());assert(y.device());assert(z.device());

    T *ptr_x,*ptr_y,*ptr_z;

    //copy data and generate a new cube object
    CheckCudaStatus(cudaMalloc((void**)&ptr_x,sizeof(T)*x.length()));
    CheckCudaStatus(cudaMemcpy(ptr_x,x.get_ptr(),sizeof(T)*x.length(),cudaMemcpyDeviceToDevice));
    CheckCudaStatus(cudaMalloc((void**)&ptr_y,sizeof(T)*y.length()));
    CheckCudaStatus(cudaMemcpy(ptr_y,y.get_ptr(),sizeof(T)*y.length(), cudaMemcpyDeviceToDevice));
    CheckCudaStatus(cudaMalloc((void**)&ptr_z,sizeof(T)*z.length()));
    CheckCudaStatus(cudaMemcpy(ptr_z,z.get_ptr(),sizeof(T)*z.length(), cudaMemcpyDeviceToDevice));

    Matrix<T,3> result_x(ptr_x,x.length(),1,1,true);
    Matrix<T,3> result_y(ptr_y,1,y.length(),1,true);
    Matrix<T,3> result_z(ptr_z,1,1,z.length(),true);

    std::array<int, 3> a1 = { 1,y.length(),z.length() };
    std::array<int, 3> a2 = { x.length(),1,z.length() };
    std::array<int, 3> a3 = { x.length(),y.length(),1 };

    //use repmat to generate the new Cube
    std::array<Matrix<T,3>,3> result_array={
        repmat<T,3>(result_x,a1),
        repmat<T,3>(result_y,a2),
        repmat<T,3>(result_z,a3)
    };
    return result_array;
}

//move every dimension in a circle way
template<typename T,int NUM> 
Matrix<T,NUM> circleshift(const Matrix<T,NUM>& mat,const std::array<int,NUM>& shift_array)
{
    T* ptr;
    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*mat.length()));

    std::vector<int> size = mat.size();

    Array<int, NUM> gpu_size, gpu_shift_array;
    for (int i = 0; i < NUM; i++)
        gpu_size[i] = size[i];
    for (int i = 0; i < NUM; i++)
        gpu_shift_array[i] = shift_array[i];

    shift_kernel<T,NUM><<<dim3(GRID_NUM, GRID_NUM),BLOCK_NUM>>>(ptr,mat.get_ptr(), mat.length(), gpu_size, gpu_shift_array);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T,NUM> result(ptr,mat.size(),true);
    return result;
}

template<typename T,int NUM> 
T sum(const Matrix<T,NUM>& mat)
{
    assert(mat.device());
    T* ptr;
    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*1));
    CheckCudaStatus(cudaMemset(ptr,0,sizeof(T)*1));

    sum_kernel<T><<<1,BIG_BLOCK_NUM>>>(ptr,mat.get_ptr(),mat.length());
    CheckCudaStatus(cudaGetLastError());

    T result;
    CheckCudaStatus(cudaMemcpy(&result,ptr,sizeof(T)*1,cudaMemcpyDeviceToHost));
    return result;
}

//1d vector 2-norm
template<typename T,int NUM> 
T norm(const Matrix<T,NUM>& mat)
{
    assert(mat.device());
    T* ptr;
    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*1));
    CheckCudaStatus(cudaMemset(ptr,0,sizeof(T)*1));

    square_sum_kernel<T><<<1,BIG_BLOCK_NUM>>>(ptr,mat.get_ptr(),mat.length());
    CheckCudaStatus(cudaGetLastError());

    T result;
    CheckCudaStatus(cudaMemcpy(&result,ptr,sizeof(T)*1,cudaMemcpyDeviceToHost));
    return sqrt(double(result));
}

//1d max number, used to search the peek of spectrum
template<typename T> 
T max(const Matrix<T,1>& mat)
{
    assert(mat.device());

    T* ptr;
    int* index_ptr;

    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*1));
    CheckCudaStatus(cudaMalloc((void**)&index_ptr,sizeof(int)*1));

    one_d_max_kernel<T><<<1,BIG_BLOCK_NUM>>>(ptr,index_ptr,mat.get_ptr(),mat.length());
    CheckCudaStatus(cudaGetLastError());
        
    T result;
    int index;
    CheckCudaStatus(cudaMemcpy(&result,ptr,sizeof(T)*1,cudaMemcpyDeviceToHost));
    CheckCudaStatus(cudaMemcpy(&index,index_ptr,sizeof(int)*1,cudaMemcpyDeviceToHost));
    return result;
}

//return the maximum and its index
template<typename T> 
std::pair<T,int> max(const Matrix<T,1>& mat,const bool need_index)
{
    assert(mat.device());

    T* ptr;
    int* index_ptr;

    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*1));
    CheckCudaStatus(cudaMalloc((void**)&index_ptr,sizeof(int)*1));

    one_d_max_kernel<T><<<1,BIG_BLOCK_NUM>>>(ptr,index_ptr,mat.get_ptr(),mat.length());
    CheckCudaStatus(cudaGetLastError());
        
    T result;
    int index;
    CheckCudaStatus(cudaMemcpy(&result,ptr,sizeof(T)*1,cudaMemcpyDeviceToHost));
    CheckCudaStatus(cudaMemcpy(&index,index_ptr,sizeof(int)*1,cudaMemcpyDeviceToHost));
        
    return std::make_pair(result,index);
}

// 2d max towards a specific axis
template<typename T>
Matrix<T,2> max(const Matrix<T,2>& mat,const int axis_)
{
    assert(axis_<=2);
    assert(mat.device());

    std::vector<int> size=mat.size();
    int length=mat.length();

    int M=size[0];int N=size[1];
    int axis=axis_-1;

    T* ptr;
    int result_length=length/size[axis];
    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*result_length));

    //declare a function pointer for reduction
    typedef T(*funcFormat)(T,T);
        
    funcFormat hostFunc;
    //copy the function pointer from device to host, must use <T> for `_static_maxFunc`
    CheckCudaStatus(cudaMemcpyFromSymbol(&hostFunc, _static_maxFunc<T>, sizeof(funcFormat)));

    Array<int,2>length_vec;//axis==0
    Array<int,2>stride_vec;
    length_vec[0] = M; length_vec[1] = N;
    stride_vec[0] = N; stride_vec[1] = 1;
    if (axis == 1) {
        length_vec[0] = N; length_vec[1] = M;
        stride_vec[0] = 1; stride_vec[1] = N;
    }

    d2_reduction_kernel<<<GRID_NUM, BIG_BLOCK_NUM>>> (ptr, mat.get_ptr(), length, length_vec, stride_vec,axis, (T)FLOAT_MIN, hostFunc);
    CheckCudaStatus(cudaGetLastError());

    size[axis]=1;//new shape
    Matrix<T,2> result(ptr,size,true);
    return result;
}

// 3d max towards a specific axis
template<typename T>
Matrix<T,3> max(const Matrix<T,3>& mat,const int axis_)
{
    assert(axis_<=3);
    assert(mat.device());

    int axis=axis_-1;//convert matlab form to C-array form

    std::vector<int> size=mat.size();
    int length=mat.length();

    T* ptr;
    int result_length=length/size[axis];
    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*result_length));

    //declare a function pointer for reduction
    typedef T(*funcFormat)(T, T);

    funcFormat hostFunc;
    //copy the function pointer from device to host, must use <T> for `_static_maxFunc`
    CheckCudaStatus(cudaMemcpyFromSymbol(&hostFunc, _static_maxFunc<T>, sizeof(funcFormat)));

    int M=size[0], N=size[1], P=size[2];
    Array<int, 3>length_vec = {M,N,P};//axis==0
    Array<int, 3>stride_vec = {N*P,P,1};
    int step = P;

    if (axis == 1) {
        length_vec[0] = N; //axis=1
        length_vec[1] = M;
        length_vec[2] = P;
        stride_vec[0] = P;
        stride_vec[1] = N * P;
        stride_vec[2] = 1;
        step = P;
    }
    else if (axis == 2) {
        length_vec[0] = P; //axis=2
        length_vec[1] = M;
        length_vec[2] = N;
        stride_vec[0] = 1;
        stride_vec[1] = N * P;
        stride_vec[2] = P;
        step = N;
    }

    dim3 grid_size(GRID_NUM, GRID_NUM,1);
    dim3 block_size(BIG_BLOCK_NUM, 1, 1);
    d3_reduction_kernel << < grid_size, block_size >> > (ptr, mat.get_ptr(), length, length_vec,stride_vec,step, axis, (T)FLOAT_MIN, hostFunc);
    CheckCudaStatus(cudaGetLastError());

    size[axis]=1;//new shape
    Matrix<T,3> result(ptr,size,true);
    return result;
}

//1d min number, used to search the peek of spectrum
template<typename T> 
T min(const Matrix<T,1>& mat)
{
    assert(mat.device());

    T* ptr;
    int* index_ptr;

    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*1));
    CheckCudaStatus(cudaMalloc((void**)&index_ptr,sizeof(int)*1));

    one_d_min_kernel<T><<<1,BIG_BLOCK_NUM>>>(ptr,index_ptr,mat.get_ptr(),mat.length());
    CheckCudaStatus(cudaGetLastError());
        
    T result;
    int index;
    CheckCudaStatus(cudaMemcpy(&result,ptr,sizeof(T)*1,cudaMemcpyDeviceToHost));
    CheckCudaStatus(cudaMemcpy(&index,index_ptr,sizeof(int)*1,cudaMemcpyDeviceToHost));
    return result;
}

//return the minimum and its index
template<typename T> 
std::pair<T,int> min(const Matrix<T,1>& mat,const bool need_index)
{
    assert(mat.device());

    T* ptr;
    int* index_ptr;

    CheckCudaStatus(cudaMalloc((void**)&ptr,sizeof(T)*1));
    CheckCudaStatus(cudaMalloc((void**)&index_ptr,sizeof(int)*1));

    one_d_min_kernel<T><<<1,BIG_BLOCK_NUM>>>(ptr,index_ptr,mat.get_ptr(),mat.length());
    CheckCudaStatus(cudaGetLastError());
        
    T result;
    int index;
    CheckCudaStatus(cudaMemcpy(&result,ptr,sizeof(T)*1,cudaMemcpyDeviceToHost));
    CheckCudaStatus(cudaMemcpy(&index,index_ptr,sizeof(int)*1,cudaMemcpyDeviceToHost));
        
    return std::make_pair(result,index);
}

// 2d min towards a specific axis
template<typename T>
Matrix<T, 2> min(const Matrix<T, 2>& mat, const int axis_)
{
    assert(axis_ <= 2);
    assert(mat.device());

    std::vector<int> size = mat.size();
    int length = mat.length();

    int M = size[0]; int N = size[1];
    int axis = axis_ - 1;

    T* ptr;
    int result_length = length / size[axis];
    CheckCudaStatus(cudaMalloc((void**)&ptr, sizeof(T) * result_length));

    //declare a function pointer for reduction
    typedef T(*funcFormat)(T, T);

    funcFormat hostFunc;
    //copy the function pointer from device to host, must use <T> for `_static_minFunc`
    CheckCudaStatus(cudaMemcpyFromSymbol(&hostFunc, _static_minFunc<T>, sizeof(funcFormat)));

    Array<int, 2>length_vec;//axis==0
    Array<int, 2>stride_vec;
    length_vec[0] = M; length_vec[1] = N;
    stride_vec[0] = N; stride_vec[1] = 1;
    if (axis == 1) {
        length_vec[0] = N; length_vec[1] = M;
        stride_vec[0] = 1; stride_vec[1] = N;
    }

    d2_reduction_kernel << <GRID_NUM, BIG_BLOCK_NUM >> > (ptr, mat.get_ptr(), length, length_vec, stride_vec, axis, (T)FLOAT_MAX, hostFunc);
    CheckCudaStatus(cudaGetLastError());

    size[axis] = 1;//new shape
    Matrix<T, 2> result(ptr, size, true);
    return result;
}

// 3d min towards a specific axis
template<typename T>
Matrix<T, 3> min(const Matrix<T, 3>& mat, const int axis_)
{
    assert(axis_ <= 3);
    assert(mat.device());

    int axis = axis_ - 1;//convert matlab form to C-array form

    std::vector<int> size = mat.size();
    int length = mat.length();

    T* ptr;
    int result_length = length / size[axis];
    CheckCudaStatus(cudaMalloc((void**)&ptr, sizeof(T) * result_length));

    //declare a function pointer for reduction
    typedef T(*funcFormat)(T, T);

    funcFormat hostFunc;
    //copy the function pointer from device to host, must use <T> for `_static_minFunc`
    CheckCudaStatus(cudaMemcpyFromSymbol(&hostFunc, _static_minFunc<T>, sizeof(funcFormat)));

    int M = size[0], N = size[1], P = size[2];
    Array<int, 3>length_vec = { M,N,P };//axis==0
    Array<int, 3>stride_vec = { N * P,P,1 };
    int step = P;

    if (axis == 1) {
        length_vec[0] = N; //axis=1
        length_vec[1] = M;
        length_vec[2] = P;
        stride_vec[0] = P;
        stride_vec[1] = N * P;
        stride_vec[2] = 1;
        step = P;
    }
    else if (axis == 2) {
        length_vec[0] = P; //axis=2
        length_vec[1] = M;
        length_vec[2] = N;
        stride_vec[0] = 1;
        stride_vec[1] = N * P;
        stride_vec[2] = P;
        step = N;
    }

    dim3 grid_size(GRID_NUM, GRID_NUM, 1);
    dim3 block_size(BLOCK_NUM, 1, 1);
    d3_reduction_kernel << < grid_size, block_size >> > (ptr, mat.get_ptr(), length, length_vec, stride_vec, step, axis, (T)FLOAT_MAX, hostFunc);
    CheckCudaStatus(cudaGetLastError());

    size[axis] = 1;//new shape
    Matrix<T, 3> result(ptr, size, true);
    return result;
}

// get the absolute value of `float` or `complex` matrices
template<typename T, int NUM> 
Matrix<typename std::enable_if<is_float_or_double<T>::value, T>::type, NUM> abso(const Matrix<T, NUM>& mat)
{
    assert(mat.device() == 1);//must in GPU

    T* result_cuda;
    int len = mat.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(T) * len));
    fabs_kernel<T> <<<dim3(GRID_NUM, GRID_NUM), BLOCK_NUM >> > (mat.get_ptr(), result_cuda, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T, NUM> result(result_cuda, mat.size(), true);
    return result;
}

// exponential with only size_t as power
template<typename T, int NUM> 
Matrix<T, NUM> pow(const Matrix < T, NUM>& mat, const size_t n)
{
    assert(mat.device() == 1);//must in GPU

    T* result_cuda;
    int len = mat.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(T) * len));
    pow_kernel<T> << <dim3(GRID_NUM,GRID_NUM), BLOCK_NUM >> > (mat.get_ptr(), result_cuda, len,n);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T, NUM> result(result_cuda, mat.size(), true);
    return result;
}

// replace those elements less than `val` with `val`
template<typename T, int NUM> 
Matrix<T, NUM> less_than(const Matrix < T, NUM>& mat, const T val)
{
    assert(mat.device() == 1);//must in GPU

    T* result_cuda;
    int len = mat.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(T) * len));

    dim3 grid_size(GRID_NUM, GRID_NUM,1);
    dim3 block_size(BLOCK_NUM, 1, 1);
    less_than_kernel<T> << <grid_size, block_size >> > (mat.get_ptr(), result_cuda, len, val);
    CheckCudaStatus(cudaGetLastError());

    Matrix<T, NUM> result(result_cuda, mat.size(), true);
    return result;
}

// /*complex basic operation*/
template<typename T, int NUM> 
Matrix<typename to_basic<T>::type, NUM> real(const Matrix<T, NUM>& mat)
{
    typedef  typename to_basic<T>::type data_t;
    assert(mat.device()==1);//must in GPU

    data_t* result_cuda;
    int len=mat.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda,sizeof(data_t)*len));
    real_kernel<T><<<GRID_NUM,BLOCK_NUM>>>(mat.get_ptr(),result_cuda,len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<data_t,NUM> result(result_cuda,mat.size(),true);
    return result;
}

template<typename T, int NUM>
Matrix<typename to_basic<T>::type, NUM> imag(const Matrix<T, NUM>& mat)
{
    typedef  typename to_basic<T>::type data_t;
    assert(mat.device() == 1);//must in GPU

    data_t* result_cuda;
    int len = mat.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(data_t) * len));
    imag_kernel<T> << <GRID_NUM, BLOCK_NUM >> > (mat.get_ptr(), result_cuda, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<data_t, NUM> result(result_cuda, mat.size(), true);
    return result;
}

template<typename T, int NUM>
Matrix<typename to_basic<T>::type, NUM> abs(const Matrix<T, NUM>& mat)
{
    typedef  typename to_basic<T>::type data_t;
    assert(mat.device() == 1);//must in GPU

    data_t* result_cuda;
    int len = mat.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(data_t) * len));

    abs_kernel<T> << <GRID_NUM, BLOCK_NUM >> > (mat.get_ptr(), result_cuda, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<data_t, NUM> result(result_cuda, mat.size(), true);
    return result;
}

template<typename T, int NUM> Matrix<T, NUM> conj(const Matrix<T, NUM>& mat)
{
    typedef  T data_t;
    assert(mat.device() == 1);//must in GPU

    data_t* result_cuda;
    int len = mat.length();
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(data_t) * len));
    conj_kernel<T> << <GRID_NUM, BLOCK_NUM >> > (mat.get_ptr(), result_cuda, len);
    CheckCudaStatus(cudaGetLastError());

    Matrix<data_t, NUM> result(result_cuda, mat.size(), true);
    return result;
}

/*FFT*/
template<int NUM> Matrix<cuComplex, NUM> fft(const Matrix<cuComplex, NUM>& mat)
{
    assert(mat.device()==1);//must in GPU
    typedef cuComplex data_t;
    int len=mat.length();

    data_t* result_cuda;
    CheckCudaStatus(cudaMalloc((void**)&result_cuda,sizeof(data_t)*len));

    if constexpr(NUM==1)//1D
    {
        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan1d(&plan, len, CUFFT_C2C, 1));//complex to complex
        CheckCufftStatus(cufftExecC2C(plan,mat.get_ptr(),result_cuda, CUFFT_FORWARD));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done
            
        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t,NUM> result(result_cuda,len,true);
        return result;
    }
    else if constexpr(NUM==2)
    {
        std::vector<int> size=mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan2d(&plan,size[0] ,size[1], CUFFT_C2C));//complex to complex
        CheckCufftStatus(cufftExecC2C(plan,mat.get_ptr(),result_cuda, CUFFT_FORWARD));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done
            
        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t,NUM> result(result_cuda,size[0],size[1],true);
        return result;
    }
    else if constexpr(NUM==3)
    {
        std::vector<int> size=mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan3d(&plan,size[0] ,size[1],size[2], CUFFT_C2C));//complex to complex
        CheckCufftStatus(cufftExecC2C(plan,mat.get_ptr(),result_cuda, CUFFT_FORWARD));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done
            
        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t,NUM> result(result_cuda,size[0],size[1],size[2],true);
        return result;
    }
}

template<int NUM> Matrix<cuDoubleComplex, NUM> fft(const Matrix<cuDoubleComplex, NUM>& mat)
{
    assert(mat.device() == 1);//must in GPU
    typedef cuDoubleComplex data_t;
    int len = mat.length();

    data_t* result_cuda;
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(data_t) * len));

    if constexpr (NUM == 1)//1D
    {
        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan1d(&plan, len, CUFFT_Z2Z, 1));//complex to complex
        CheckCufftStatus(cufftExecZ2Z(plan, mat.get_ptr(), result_cuda, CUFFT_FORWARD));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, len, true);
        return result;
    }
    else if constexpr (NUM == 2)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan2d(&plan, size[0], size[1], CUFFT_Z2Z));//complex to complex
        CheckCufftStatus(cufftExecZ2Z(plan, mat.get_ptr(), result_cuda, CUFFT_FORWARD));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], true);
        return result;
    }
    else if constexpr (NUM == 3)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan3d(&plan, size[0], size[1], size[2], CUFFT_Z2Z));//complex to complex
        CheckCufftStatus(cufftExecZ2Z(plan, mat.get_ptr(), result_cuda, CUFFT_FORWARD));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], size[2], true);
        return result;
    }
}
template<int NUM> Matrix<cuComplex, NUM> fft(const Matrix<float, NUM>& mat)
{
    assert(mat.device() == 1);//must in GPU
    typedef cuComplex complex_t;
    int len = mat.length();

    complex_t* result_cuda;
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(complex_t) * len));

    if constexpr (NUM == 1)//1D
    {
        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan1d(&plan, len, CUFFT_R2C, 1));//complex to complex
        CheckCufftStatus(cufftExecR2C(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<complex_t, NUM> result(result_cuda, len, true);
        return result;
    }
    else if constexpr (NUM == 2)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan2d(&plan, size[0], size[1], CUFFT_R2C));//complex to complex
        CheckCufftStatus(cufftExecR2C(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<complex_t, NUM> result(result_cuda, size[0], size[1], true);
        return result;
    }
    else if constexpr (NUM == 3)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan3d(&plan, size[0], size[1], size[2], CUFFT_R2C));//complex to complex
        CheckCufftStatus(cufftExecR2C(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<complex_t, NUM> result(result_cuda, size[0], size[1], size[2], true);
        return result;
    }
}

template<int NUM> Matrix<cuDoubleComplex, NUM> fft(const Matrix<double, NUM>& mat)
{
    assert(mat.device() == 1);//must in GPU
    typedef cuDoubleComplex data_t;
    int len = mat.length();

    data_t* result_cuda;
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(data_t) * len));

    if constexpr (NUM == 1)//1D
    {
        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan1d(&plan, len, CUFFT_D2Z, 1));//complex to complex
        CheckCufftStatus(cufftExecD2Z(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, len, true);
        return result;
    }
    else if constexpr (NUM == 2)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan2d(&plan, size[0], size[1], CUFFT_D2Z));//complex to complex
        CheckCufftStatus(cufftExecD2Z(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], true);
        return result;
    }
    else if constexpr (NUM == 3)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan3d(&plan, size[0], size[1], size[2], CUFFT_D2Z));//complex to complex
        CheckCufftStatus(cufftExecD2Z(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], size[2], true);
        return result;
    }
}

template<int NUM> Matrix<cuComplex, NUM> ifft(const Matrix<cuComplex, NUM>& mat)
{
    assert(mat.device() == 1);//must in GPU
    typedef cuComplex data_t;
    int len = mat.length();

    data_t* result_cuda;
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(data_t) * len));

    if constexpr (NUM == 1)//1D
    {
        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan1d(&plan, len, CUFFT_C2C, 1));//complex to complex
        CheckCufftStatus(cufftExecC2C(plan, mat.get_ptr(), result_cuda, CUFFT_INVERSE));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, len, true);
        float length = len;
        return result/ length;
    }
    else if constexpr (NUM == 2)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan2d(&plan, size[0], size[1], CUFFT_C2C));//complex to complex
        CheckCufftStatus(cufftExecC2C(plan, mat.get_ptr(), result_cuda, CUFFT_INVERSE));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], true);
        float length = size[0]*size[1];
        return result / length;
    }
    else if constexpr (NUM == 3)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan3d(&plan, size[0], size[1], size[2], CUFFT_C2C));//complex to complex
        CheckCufftStatus(cufftExecC2C(plan, mat.get_ptr(), result_cuda, CUFFT_INVERSE));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], size[2], true);
        float length = size[0] * size[1]*size[2];
        return result / length;
    }
}
template<int NUM> Matrix<cuDoubleComplex, NUM> ifft(const Matrix<cuDoubleComplex, NUM>& mat)
{
    assert(mat.device() == 1);//must in GPU
    typedef cuDoubleComplex data_t;
    int len = mat.length();

    data_t* result_cuda;
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(data_t) * len));

    if constexpr (NUM == 1)//1D
    {
        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan1d(&plan, len, CUFFT_Z2Z, 1));//complex to complex
        CheckCufftStatus(cufftExecZ2Z(plan, mat.get_ptr(), result_cuda, CUFFT_INVERSE));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, len, true);
        double length = len;
        return result/ length;
    }
    else if constexpr (NUM == 2)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan2d(&plan, size[0], size[1], CUFFT_Z2Z));//complex to complex
        CheckCufftStatus(cufftExecZ2Z(plan, mat.get_ptr(), result_cuda, CUFFT_INVERSE));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], true);
        double length = size[0]*size[1];
        return result / length;
    }
    else if constexpr (NUM == 3)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan3d(&plan, size[0], size[1], size[2], CUFFT_Z2Z));//complex to complex
        CheckCufftStatus(cufftExecZ2Z(plan, mat.get_ptr(), result_cuda, CUFFT_INVERSE));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], size[2], true);
        double length = size[0] * size[1] * size[2];
        return result / length;
    }
}
template<int NUM> Matrix<float, NUM> ifft_c2r(const Matrix<cuComplex, NUM>& mat)
{
    assert(mat.device() == 1);//must in GPU
    typedef float data_t;
    int len = mat.length();

    data_t* result_cuda;
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(data_t) * len));

    if constexpr (NUM == 1)//1D
    {
        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan1d(&plan, len, CUFFT_C2R, 1));//complex to real
        CheckCufftStatus(cufftExecC2R(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, len, true);
        float length = len;
        return result / length;
    }
    else if constexpr (NUM == 2)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan2d(&plan, size[0], size[1], CUFFT_C2R));//complex to real
        CheckCufftStatus(cufftExecC2R(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], true);
        float length = size[0] * size[1];
        return result / length;
    }
    else if constexpr (NUM == 3)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan3d(&plan, size[0], size[1], size[2], CUFFT_C2R));//complex to real
        CheckCufftStatus(cufftExecC2R(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], size[2], true);
        float length = size[0] * size[1] * size[2];
        return result / length;
    }
}
template<int NUM> Matrix<double, NUM> ifft_c2r(const Matrix<cuDoubleComplex, NUM>& mat)
{
    assert(mat.device() == 1);//must in GPU
    typedef double data_t;
    int len = mat.length();

    data_t* result_cuda;
    CheckCudaStatus(cudaMalloc((void**)&result_cuda, sizeof(data_t) * len));

    if constexpr (NUM == 1)//1D
    {
        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan1d(&plan, len, CUFFT_Z2D, 1));//complex to real
        CheckCufftStatus(cufftExecZ2Z(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, len, true);
        double length = len;
        return result / length;
    }
    else if constexpr (NUM == 2)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan2d(&plan, size[0], size[1], CUFFT_Z2D));//complex to real
        CheckCufftStatus(cufftExecZ2D(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], true);
        double length = size[0] * size[1];
        return result / length;
    }
    else if constexpr (NUM == 3)
    {
        std::vector<int> size = mat.size();

        cufftHandle plan;// cuda library function handle
        CheckCufftStatus(cufftPlan3d(&plan, size[0], size[1], size[2], CUFFT_Z2D));//complex to real
        CheckCufftStatus(cufftExecZ2D(plan, mat.get_ptr(), result_cuda));//execute
        CheckCudaStatus(cudaDeviceSynchronize());//wait to be done

        CheckCufftStatus(cufftDestroy(plan));
        Matrix<data_t, NUM> result(result_cuda, size[0], size[1], size[2], true);
        double length = size[0] * size[1] * size[2];
        return result / length;
    }
}