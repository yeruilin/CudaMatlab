/**
 * @file base.inl
 * @author Ruilin Ye
 * @brief 
 * @version 2.0
 * @date 2022-12-05
 * 
 * @copyright Copyright (c) 2022
 * 
 */
#pragma once

template<typename T> class Vector;

//initialization a 1-d Base
template<typename T>
Base<T>::Base(T* start, const int NX,bool in_gpu,bool need_copy) :_share_memory(!need_copy)
{
    _size[0] = NX;
    D=1;
    _in_gpu=in_gpu;

    if(!in_gpu)//cpu
    {
        if(need_copy)
        {
            _ptr = (T*)malloc(sizeof(T) * NX);
            memcpy(_ptr, start, sizeof(T) * NX);
        }
        //GPU not copy
        else{_ptr = start;}
    }
    else
    {
        //if in gpu, do not copy
        _ptr = start;
    }
};

//initialization a 2-d Base
template<typename T>
Base<T>::Base(T* start, const int NX, const int NY,bool in_gpu,bool need_copy) :_share_memory(!need_copy)
{
    _size[0] = NX; _size[1] = NY;
    D=2;
    _in_gpu=in_gpu;

    if(!in_gpu)//cpu
    {
        if(need_copy)
        {
            _ptr = (T*)malloc(sizeof(T) * NX*NY);
            memcpy(_ptr, start, sizeof(T) * NX*NY);
        }
        //GPU not copy
        else{_ptr = start;}
    }
    else
    {
        //if in gpu, do not copy
        _ptr = start;
    }
};

//initialization a 3-d Base
template<typename T>
Base<T>::Base(T* start, const int NX, const int NY, const int NZ,bool in_gpu,bool need_copy) :_share_memory(!need_copy)
{
    _size[0] = NX; _size[1] = NY; _size[2] = NZ;
    D=3;
    _in_gpu=in_gpu;

    if(!in_gpu)//cpu
    {
        if(need_copy)
        {
            _ptr = (T*)malloc(sizeof(T) * NX*NY*NZ);
            memcpy(_ptr, start, sizeof(T) * NX*NY*NZ);
        }
        //GPU not copy
        else{_ptr = start;}
    }
    else
    {
        //if in gpu, do not copy
        _ptr = start;
    }
};

template<typename T>
Base<T>::Base(T* start, const std::vector<int>& size_array,bool in_gpu,bool need_copy) :_share_memory(!need_copy)
{
    assert(size_array.size()<=MAX_DIMENSION);

    D=size_array.size();

    size_t len=1;
    for(int i=0;i<D;i++)
    {
        _size[i]=size_array[i];
        len*=size_array[i];
    }

    _in_gpu=in_gpu;

    if(!in_gpu)//cpu
    {
        if(need_copy)
        {
            _ptr = (T*)malloc(sizeof(T) *len);
            memcpy(_ptr, start, sizeof(T) *len);
        }
        //GPU not copy
        else{_ptr = start;}
    }
    else
    {
        //if in gpu, do not copy
        _ptr = start;
    }
}

template<typename T>
Base<T>::Base(T* start, const std::vector<uint32_t>& size_array,bool in_gpu,bool need_copy) :_share_memory(!need_copy)
{
    assert(size_array.size()<=MAX_DIMENSION);

    D=size_array.size();

    size_t len=1;
    for(int i=0;i<D;i++)
    {
        _size[i]=(int)size_array[i];//this will not make error
        len*=_size[i];
    }

    _in_gpu=in_gpu;

    if(!in_gpu)//cpu
    {
        if(need_copy)
        {
            _ptr = (T*)malloc(sizeof(T) *len);
            memcpy(_ptr, start, sizeof(T) *len);
        }
        //GPU not copy
        else{_ptr = start;}
    }
    else
    {
        //if in gpu, do not copy
        _ptr = start;
    }
}

//initialization using a submatix, allocate the memory
template<typename T>
Base<T>::Base(const SubBase<T>& submat)//for type conversion
{
    std::vector<int> shape=submat.size();
    size_t len=submat.length();
    D = submat.base_D;
    for (int i = 0; i < D; i++)
    {
        _size[i] = shape[i];
    }

    _in_gpu = submat.in_gpu();

    if (_in_gpu)//gpu copy
    {
        CheckCudaStatus(cudaMalloc(&_ptr, sizeof(T) * len));
        sub2mat_kernel <<<GRID_NUM,BLOCK_NUM>>>(_ptr,submat.get_ptr(),len, Vector<int>(submat.get_strides()), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index()));
        CheckCudaStatus(cudaGetLastError());
    }
    else//cpu copy
    {
        _ptr = (T*)malloc(sizeof(T) * len);
        //copy data
        for(int i=0;i<len;i++)
        {
            _ptr[i]=submat[i];
        }
    }
}

// only copy the data in order, instead of any allocate or free memory. So the number of elements must be the same
template<typename T>
Base<T>& Base<T>::operator=(const SubBase<T>& submat)
{
    assert(_in_gpu==submat.in_gpu());
    assert(this->length()==submat.length());

    size_t len=submat.length();

    if (_in_gpu)//gpu copy
    {
        sub2mat_kernel <<<GRID_NUM,BLOCK_NUM>>>(_ptr,submat.get_ptr(),len,Vector<int>(submat.get_strides()), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index()));
        CheckCudaStatus(cudaGetLastError());
    }
    else//cpu copy
    {
        for(int i=0;i<len;i++)
        {
            _ptr[i]=submat[i];
        }
    }
    return *this;
}

//destructor function
template<typename T>
Base<T>::~Base()
{
    if (!_share_memory) {
        if (_in_gpu)
        {
            cudaFree(_ptr);
        }
        else
        {
            free(_ptr);
        }
    }
};

template<typename T>
void Base<T>::release()
{
    if (!_share_memory) {
        _share_memory = true;
        if (_in_gpu)
        {
            cudaFree(_ptr);
        }
        else
        {
            free(_ptr);
        }
    }
};

// copy constructor
template<typename T>
Base<T>::Base(const Base<T>& other)
{
    D = other.D;

    size_t len = 1;
    for (int i = 0; i < D; i++)
    {
        _size[i] = other._size[i];
        len *= _size[i];
    }
    _in_gpu = other._in_gpu;
    len = sizeof(T) * len;

    if (_in_gpu)//gpu copy
    {
        CheckCudaStatus(cudaMalloc(&_ptr, len));
        CheckCudaStatus(cudaMemcpy(_ptr,other._ptr,len, cudaMemcpyDeviceToDevice));
    }
    else//cpu copy
    {
        _ptr = (T*)malloc(len);
        memcpy(_ptr, other._ptr, len);
    }
    _share_memory = false;
}

// assignment constructor
template<typename T>
Base<T>& Base<T>::operator=(const Base<T>& other)
{
    //assign to self
    if (this == &other) {
        return *this;
    }
    
    /*These three sentences are used if we want only the same shape can be assigned*/
    //assert(_in_gpu == other._in_gpu);//the same device
    //assert(this->length()==other.length());//the same length
    //int len=this->length();

        D = other.D; 
        size_t len = 1;
        for (int i = 0; i < D; i++)
        {
            _size[i] = other._size[i];
            len *= _size[i];
        }
        //release the old pointer
        if(_ptr!=NULL){
            if(_in_gpu){
                if ((_ptr != NULL) && (!_share_memory)) {
                    CheckCudaStatus(cudaFree(_ptr));
                }
            }
            else{
                if ((_ptr != NULL) && (!_share_memory)) {
                    free(_ptr);
                }
            }
        }
        _in_gpu = other._in_gpu;

    len = sizeof(T) * len;

    if (other._in_gpu)//gpu copy
    {
        CheckCudaStatus(cudaMalloc(&_ptr, len)); 
        CheckCudaStatus(cudaMemcpy(_ptr, other._ptr,len, cudaMemcpyDeviceToDevice));
    }
    else//cpu copy
    {
        _ptr = (T*)malloc(len);
        memcpy(_ptr, other._ptr, len);
    }
    _share_memory = false;
    return *this;
}

template<typename T>
Base<T>& Base<T>::operator=(const T val)
{
    if(_in_gpu){
        fill_value_kernel<<<GRID_NUM,GRID_NUM>>>(_ptr,val,length());
        CheckCudaStatus(cudaGetLastError());
    }
    else
    {
        for(int i=0;i<length();i++)
        {
            _ptr[i]=val;
        }
    }
    return *this;
}

// move constructor
template<typename T>
Base<T>::Base(Base<T>&& mat)
{
    for (int i = 0; i < mat.D; i++)
        _size[i] = mat._size[i];

    D = mat.D;
    _ptr = mat._ptr;
    _share_memory = mat._share_memory;
    _in_gpu = mat._in_gpu;

    mat._ptr = NULL;
    mat._share_memory = true; // no free pointer in `mat`

    // std::cout << "move constructor of class Base" << std::endl;
}

// move assignment
template<typename T>
Base<T>& Base<T>::operator=(Base<T>&& other)
{
    if (this != &other)
    {
        if ((_ptr != NULL) && !_share_memory)
        {
            if (_in_gpu) {
                CheckCudaStatus(cudaFree(_ptr));
            }
            else {
                free(_ptr);
            }
        }
            

        for (int i = 0; i < other.D; i++)
            _size[i] = other._size[i];

        D = other.D;
        _ptr = other._ptr;
        _share_memory = other._share_memory;
        _in_gpu = other._in_gpu;

        other._ptr = NULL;
        other._share_memory = true; // no free pointer in `other`

        // std::cout << "move assignment of class Base" << std::endl;
    }
    return *this;
}

//how many elements are in the Base
template<typename T>
size_t Base<T>::length() const
{
    size_t size=1;
    for(int i=0;i<D;i++)
    {
        size*=_size[i];
    }
    return size;
}

//copy this object to CPU or GPU
template<typename T>
void Base<T>::to(std::string device,bool destroy_origin)
{
    if(_in_gpu &&(device=="cpu"))//copy the data from gpu to cpu
    {
        size_t size=sizeof(T)*length();
        T* temp_ptr=(T*)malloc(size);
        CheckCudaStatus(cudaMemcpy(temp_ptr,_ptr,size,cudaMemcpyDeviceToHost));
        if(destroy_origin)
        {
            CheckCudaStatus(cudaFree(_ptr));
        }
        _ptr=temp_ptr;
        _in_gpu = false;
    }
    else//copy the data from cpu to gpu
    {
        size_t size=sizeof(T)*length();
        T* temp_ptr;
        CheckCudaStatus(cudaMalloc(&temp_ptr,size));
        CheckCudaStatus(cudaMemcpy(temp_ptr,_ptr,size,cudaMemcpyHostToDevice));
        if(destroy_origin)
        {
            free(_ptr);
        }
        _ptr=temp_ptr;
        _in_gpu = true;
    }
}

//return the size
template<typename T>
std::vector<int> Base<T>::size() const
{
    std::vector<int> vec;
    for(int i=0;i<D;i++)
    {
        vec.push_back(_size[i]);
    }
    return vec;
}

//get strides in every direction within the Base
template<typename T>
std::vector<int> Base<T>::get_strides() const
{
    std::vector<int> strides(D,0);
    strides[D-1]=1;
    for(int i=D-2;i>=0;i--)
    {
        strides[i]=_size[i+1]*strides[i+1];
    }
    return strides;
}

/*reshape*/
template<typename T>
void Base<T>::reshape(const std::vector<int>& new_shape)
{
    size_t len=length();//old length

    D=new_shape.size();
    assert(D<=MAX_DIMENSION);

    memset(_size,0,MAX_DIMENSION*sizeof(int));//clear old shape

    size_t s=1;
    for(int i=0;i<D;i++)
    {
        _size[i]=new_shape[i];
        s*=_size[i];
    }

    assert(s==len);//`reshape` can not change the element number
}

//print all elements
template<typename T>
inline std::ostream& operator<<(std::ostream& out, const Base<T>& mat)
{
    assert(!mat.device());//make sure the Base is in CPU
    T* ptr = mat.get_ptr();
    for (int i = 0; i < mat.length() - 1; i++)
    {
        out << ptr[i] << ",";
    }
    out << ptr[mat.length() - 1];
    return out;
}

//judge every elements in two matrices
template<typename T>
inline Base<T> operator==(const Base<T>& mat1,const Base<T>& mat2)
{
    assert(mat1.size()==mat2.size());
    assert(mat1.device()==1);
    assert(mat2.device()==1);

    size_t len=mat1.length();

    T* cuda_result;
    CheckCudaStatus(cudaMalloc((void**)& cuda_result,sizeof(T)*len));

    mat_equal_kernel<<<GRID_NUM,BLOCK_NUM>>>(mat1.get_ptr(),mat2.get_ptr(),cuda_result,len);
    CheckCudaStatus(cudaGetLastError());

    Base<T> result(cuda_result,mat1.size(),true);
    return result; 
}

template<typename T> inline T& Base<T>::operator[](const int ii)//visit the matrix like a 1d array
{
    return _ptr[ii];
}

template<typename T> inline T Base<T>::operator[](const int ii) const
{
    return _ptr[ii];
}
