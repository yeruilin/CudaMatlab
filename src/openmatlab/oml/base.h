/**
 * @file base.h
 * @author Ruilin Ye
 * @brief A base class managing memory in GPU
 * @version 0.1
 * @date 2022-11-25
 * 
 * @copyright Copyright (c) 2022
 * 
 */
#pragma once

//Do not use ifndef macro here!

//declare template class and friend function first
template<typename T> class Base;
template<typename T> class SubBase;

// examine memory for Base
template<typename T> inline std::ostream& operator<<(std::ostream& out, const Base<T>& mat);//print elements
template<typename T> inline Base<T> operator==(const Base<T>& mat1, const Base<T>& mat2);//whether two mats are equal

// define class Base 
template<typename T>
class Base
{
public:
    Base() {};
    //initialization a 1-d Base
    Base(T* start, const int NX,bool in_gpu=true,bool need_copy=true);

    //initialization a 2-d Base
    Base(T* start, const int NX, const int NY,bool in_gpu=true,bool need_copy=true);

    //initialization a 3-d Base
    Base(T* start, const int NX, const int NY, const int NZ,bool in_gpu=true,bool need_copy=true);

    //initialization using a vector
    Base(T* start, const std::vector<int>& size_array,bool in_gpu=true,bool need_copy=true);
    Base(T* start, const std::vector<uint32_t>& size_array,bool in_gpu=true,bool need_copy=true);

    //initialization using a submatix
    Base(const SubBase<T>& submat);//explicit type conversion

    //destructor function
    ~Base();

    // copy constructor
    Base(const Base<T>& other);

    // assignment constructor
    Base<T>& operator=(const Base<T>& other);
    Base<T>& operator=(const SubBase<T>& submat);
    Base<T>& operator=(const T val);//assign the elements with a uniform value

    // move constructor
    Base(Base<T>&& mat);
    // move assignment constructor
    Base<T>& operator=(Base<T>&& other);

    void release();// release memory
    size_t length() const;//return how many elements are restored
    std::vector<int> size() const;//return the size
    bool device() const { return _in_gpu; }// 0: CPU, 1:GPU
    void to(std::string device, bool destroy_origin = false);//copy this object to CPU or GPU,if `destroy_origin`, free the memory in the origin place
    T* get_ptr() const{ return _ptr; };//return the array pointer
    std::vector<int> get_strides() const;//get strides in every direction within the Base
    void reshape(const std::vector<int>& new_shape);//reshape

    /**
        * @brief visit elements or slice like matlab
        */
    inline T& operator[](const int ii);//visit the subBase like a 1d array
    inline T operator[](const int ii) const;
    
public:
    int D=0;//dimension, less than MAX_DIMENSION

private:
    T* _ptr = NULL;
    int _size[MAX_DIMENSION];//restore the size in each dimension
    bool _in_gpu = true;//whether the pointer is in the host or in GPU
    bool _share_memory = false;
};

#include"base.inl"//achieve this template class in the .inl file
