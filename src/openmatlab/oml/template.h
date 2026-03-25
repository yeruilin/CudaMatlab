/**
 * @file template.h
 * @author Ruilin Ye
 * @brief Template for meta-programming 
 * @version 2.1
 * @date 2022-12-08
 * 
 * @copyright Copyright (c) 2022
 * 
 */
#pragma once

//for complex template programming
template<typename T>
struct to_complex{
    using type = T;
};

template<>
struct to_complex<float> {
    using type = cuComplex;
};

template<>
struct to_complex<double> {
    using type = cuDoubleComplex;
};

template<typename T>
struct to_basic {
    using type = T;
};

template<>
struct to_basic<cuComplex> {
    using type = float;
};

template<>//here must use <> to demonstrate it is a template
struct to_basic<cuDoubleComplex> {
    using type = double;
};

template <typename T>
struct reduction_pointer {
    using fPtrType = T(*)(T,T);
};

// is_float_or_double can use with enable_if to make sure only effective to `float` and `double`
template<typename T>
struct is_float_or_double {
    constexpr static bool value = false;
};

template<>
struct is_float_or_double<double> {
    constexpr static bool value = true;
};

template<>
struct is_float_or_double<float> {
    constexpr static bool value = true;
};

// judge whether T is cuDoubleComplex or cuComplex
template<typename T>
struct is_complex_type {
    constexpr static bool value = false;
};

template<>
struct is_complex_type<cuComplex> {
    constexpr static bool value = true;
};

template<>
struct is_complex_type<cuDoubleComplex> {
    constexpr static bool value = true;
};