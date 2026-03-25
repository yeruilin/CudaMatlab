#pragma once

// use these device function pointer to simplify similar functions like `max`, `min`, `sum` etc.
template<typename T>
__device__ T _maxFunc(T x, T y)
{
    return x > y ? x : y;
}

// define a instance of device function pointer in GPU
// This must be defined outside the __host__ function
// use `static` to ensure no multi-definition
// use `reduction_pointer<T>::fPtrType` to declare the class of function pointer
template<typename T>
static __device__ typename reduction_pointer<T>::fPtrType _static_maxFunc = _maxFunc<T>;


/*get the minimum of  two operands*/
template<typename T>
__device__ T _minFunc(T x, T y)
{
    return x < y ? x : y;
}

template<typename T>
static __device__ typename reduction_pointer<T>::fPtrType _static_minFunc = _minFunc<T>;


/*sum two operands*/
template<typename T>
__device__ T _sumFunc(T x, T y)
{
    return x+y;
}

template<typename T>
static __device__ typename reduction_pointer<T>::fPtrType _static_sumFunc = _sumFunc<T>;

/*square sum of two operands*/
template<typename T>
__device__ T _square_sumFunc(T x, T y)
{
    return x*x + y*y;
}

template<typename T>
static __device__ typename reduction_pointer<T>::fPtrType _static_square_sumFunc = _square_sumFunc<T>;