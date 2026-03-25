/**
 * @file util.h
 * @author Ruilin Ye
 * @brief Some basic apis to use Matrix: these APIs are supposed to use in GPU 
 * @version 2.2
 * @date 2022-12-10
 * 
 * @copyright Copyright (c) 2022
 * 
 */

#pragma once

/*transpose based on axis array `perms`*/
template<typename T,int NUM> Matrix<T,NUM> transpose(const Matrix<T,NUM>& mat,const std::array<int,NUM>& perms);

/*reshape*/
template<typename T, int NUM> Base<T> reshape(const Matrix<T, NUM>& mat, std::vector<int> new_shape);

/*Get a matrix filled with zero */
template<typename T> Matrix<T,1> zeros(const int i1,bool in_gpu=true);//1d 
template<typename T> Matrix<T,2> zeros(const int i1,const int i2,bool in_gpu=true);//2d 
template<typename T> Matrix<T,3> zeros(const int i1,const int i2,const int i3,bool in_gpu=true);//3d
template<typename T> Base<T> zeros(const std::vector<int>& size,bool in_gpu=true);

/*Get a identity matrix(2d) */
template<typename T> Matrix<T,2> identity(const int n,bool in_gpu=true);//n*n identity,T=float/double

template<typename T> Matrix<T,1> linspace(const T start, const T end,const int num);//sample `num` equidistant points in [start,end]  

template<typename T,int NUM> 
Matrix<T,NUM> repmat(const Matrix<T,NUM>& mat, const std::array<int,NUM>& rep_array);//the same dimension copy extension

//form three 3-d cube, use structural binding to get the return number: auto [nx,ny,nz]=ndgrid(x,y,z)
template<typename T> std::array<Matrix<T,3>,3> ndgrid(const Matrix<T,1>& x,const Matrix<T,1>&y,const Matrix<T,1>&z);

template<typename T,int NUM> Matrix<T,NUM> circleshift(const Matrix<T,NUM>& mat,const std::array<int,NUM>& shift_array);//move every dimension in a circle way

template<typename T,int NUM> T norm(const Matrix<T,NUM>& mat); //sum of all elements
template<typename T,int NUM> T sum(const Matrix<T,NUM>& mat); //square sum of all elements

template<typename T> T max(const Matrix<T,1>& mat);//1d max number, used to search the peek of spectrum
template<typename T> std::pair<T,int> max(const Matrix<T,1>& mat,const bool need_index);//return the maximum and its index
template<typename T, int NUM> Matrix<T, NUM> max(const Matrix<T, NUM>& mat, const int axis);//2d or 3d max towards a specific axis(0,1,2,...)

template<typename T> T min(const Matrix<T,1>& mat);//1d min number, used to search the pillow of spectrum
template<typename T> std::pair<T,int> min(const Matrix<T,1>& mat,const bool need_index);//return the minimum and its index
template<typename T,int NUM> Matrix<T,NUM> min(const Matrix<T,NUM>& mat,const int axis);//2d or 3d max towards a specific axis

template<typename T, int NUM> Matrix<T, NUM> pow(const Matrix < T, NUM>& mat, const size_t n);
template<typename T, int NUM> Matrix<T, NUM> less_than(const Matrix < T, NUM>& mat, const T val);// replace those elements less than `val` with `val`


// get the absolute value of `float` or `double` matrices
template<typename T,int NUM> Matrix<typename std::enable_if<is_float_or_double<T>::value, T>::type, NUM> abso(const Matrix<T, NUM>& mat);

// /*basic complex operation: real, imag, abs*/
// //warning:used in GPU
template<typename T,int NUM> Matrix<typename to_basic<T>::type,NUM> real(const Matrix<T,NUM>& mat);
template<typename T, int NUM> Matrix<typename to_basic<T>::type, NUM> imag(const Matrix<T, NUM>& mat);
template<typename T, int NUM> Matrix<typename to_basic<T>::type, NUM> abs(const Matrix<T, NUM>& mat);
template<typename T, int NUM> Matrix<T, NUM> conj(const Matrix<T, NUM>& mat);

// /*basic complex operation: fft and ifft*/
template<int NUM> Matrix<cuComplex, NUM> fft(const Matrix<cuComplex, NUM>& mat);
template<int NUM> Matrix<cuDoubleComplex, NUM> fft(const Matrix<cuDoubleComplex, NUM>& mat);
template<int NUM> Matrix<cuComplex, NUM> fft(const Matrix<float, NUM>& mat);
template<int NUM> Matrix<cuDoubleComplex, NUM> fft(const Matrix<double, NUM>& mat);
template<int NUM> Matrix<cuComplex, NUM> ifft(const Matrix<cuComplex, NUM>& mat);  //inverse Fourier Transform
template<int NUM> Matrix<cuDoubleComplex, NUM> ifft(const Matrix<cuDoubleComplex, NUM>& mat);
template<int NUM> Matrix<float, NUM> ifft_c2r(const Matrix<cuComplex, NUM>& mat);
template<int NUM> Matrix<double, NUM> ifft_c2r(const Matrix<cuDoubleComplex, NUM>& mat);


/*type conversion*/
// `as_complex` can only instantiated when T=float or double
template<typename T, int NUM> inline Matrix<typename std::enable_if<is_float_or_double<T>::value, typename to_complex<T>::type>::type, NUM> as_complex(const Matrix<T, NUM>& mat);

#include"util.inl"
#include"util_type_conversion.inl"