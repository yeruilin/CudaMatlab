/**
 * @file gpuvector.h
 * @author Ruilin Ye
 * @brief a vector which can be used in both CPU and GPU
 * @version 0.1
 * @date 2022-12-03
 * 
 * @copyright Copyright (c) 2022
 * 
 */
#pragma once

// host & device array with fixed length
template <typename T, int NUM>
struct Array {
    CUDA_HOST_DEVICE T& operator[](unsigned int index) { return data[index]; }
    CUDA_HOST_DEVICE const T& operator[](unsigned int index) const {
        return data[index];
    }
    CUDA_HOST_DEVICE constexpr int size() const { return NUM; }

    CUDA_HOST_DEVICE Array() {
    #ifndef __CUDA_ARCH__
        for (int i = 0; i < NUM; i++) {
            data[i] = T();
        }
    #endif
    }

    CUDA_HOST_DEVICE Array(std::initializer_list<T> list) // Here we cannot add & reference
    {
        #ifndef __CUDA_ARCH__
        for (int i = 0; i < NUM; i++)
            data[i] = T();
        #endif
        int i = 0;
        for (auto it = list.begin(); it != list.end(); ++it)
        {
            data[i++] = *it;
            if (i > NUM) { break; }
        }
    };

    T data[NUM];
};

// host & device array with changable length
template<typename T> 
class Vector
{
    public:
    //__host__ __device__ Vector(){};//no default constructor because this will not allocate space in GPU
    __host__ __device__ Vector(const int size) {
        #ifndef __CUDA_ARCH__
        for (int i = 0; i < size; i++)
            _ptr[i] = T();
        #endif
        _size = size;
    };
    
    __host__ __device__ Vector(const Vector<T>& other)
    {
        _size = other.size();
        #ifndef __CUDA_ARCH__
        for (int i = 0; i < _size; i++)
            _ptr[i] = T();
        #endif
        for (int i=0; i < other.size(); i++)
        {
            _ptr[i] = other[i];
        }
    };

    __host__ __device__ Vector(const std::vector<T>& other)
    {
        _size = other.size();
        #ifndef __CUDA_ARCH__
        for (int i = 0; i < _size; i++)
            _ptr[i] = T();
        #endif
        for (int i = 0; i < _size; i++)
        {
            _ptr[i] = other[i];
        }
    };

    __host__ __device__ Vector(std::initializer_list<T> list)
    {
        #ifndef __CUDA_ARCH__
        for (int i = 0; i < list.size(); i++)
            _ptr[i] = T();
        #endif
        int i = 0;
        for (auto it = list.begin(); it != list.end(); ++it)
        {
            _ptr[i++]=*it;
        }
        _size = list.size();
    };

    __host__ __device__ Vector<T>& operator=(std::initializer_list<T> list)
    {
        #ifndef __CUDA_ARCH__
        for (int i = 0; i < list.size(); i++)
            _ptr[i] = T();
        #endif
        int i = 0;
        for (auto it = list.begin(); it != list.end(); ++it)
        {
            _ptr[i++] = *it;
        }
        _size = i;
        return *this;
    };

    __host__ __device__ Vector<T>& operator=(Vector<T>& other)
    {
        if (this == &other)
        {
            return *this;
        }
        #ifndef __CUDA_ARCH__
        for (int i = 0; i < other.size(); i++)
            _ptr[i] = T();
        #endif
        int i = 0;
        for (;i<other.size();i++)
        {
            _ptr[i] =other[i];
        }
        _size = i;
        return *this;
    };

    __host__ __device__ Vector(const int size,const T& val){
        #ifndef __CUDA_ARCH__
        for (int i = 0; i < size; i++)
            _ptr[i] = T();
        #endif
        for(int i=0;i<size;i++)
            _ptr[i]=val;
        _size=size;
    };

    __host__ __device__ int size() const{return _size;};

    __host__ __device__ bool equals(const Vector<T>& other) const {
        if(other.size()!=_size){
            return false;
        }
        for(int i=0;i<_size;i++)
        {
            if(other[i]!=_ptr[i]){
                return false;
            }
        }
        return true;
    };

    __host__ __device__ void push_back(const T& val){
        //assert(size<_capacity);
        #ifndef __CUDA_ARCH__
        _ptr[_size] = T();
        #endif
        _ptr[_size++]=val;
    };

    __host__ __device__ T& operator[](const unsigned int index) {
        return _ptr[index];
    };

    __host__ __device__ const T& operator[](const unsigned int index) const {
        return _ptr[index];
    };

    __host__ __device__ void remove(const unsigned int index) const {
        if(index<_size-1){
            #ifndef __CUDA_ARCH__
            memcpy(_ptr+index,_ptr+index+1,sizeof(T)*(_size-index-1));
            #else
            cudaMemcpy(_ptr+index,_ptr_index+1,sizeof(T)*(_size-index-1),cudaMemcpyDeviceToDevice);
            #endif
        }
    };

    private:
    int _capacity=MAX_DIMENSION;
    T _ptr[MAX_DIMENSION];
    int _size=0;
};
