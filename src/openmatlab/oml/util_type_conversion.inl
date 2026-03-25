/** 
 * @file: util_type_conversion.inl
 * @author: Ruilin Ye
 * @brief: type conversion API in `util`
 * @version 2.2
 * @date:2023-03-12
 *
 * @copyright Copyright (c) 2022
 *
 */
#pragma once

// `as_complex` can only instantiated when T=float or double
template<typename T, int NUM> 
inline Matrix<typename std::enable_if<is_float_or_double<T>::value, typename to_complex<T>::type>::type, NUM>
	as_complex(const Matrix<T, NUM>& mat)
{
	typedef  typename to_complex<T>::type data_t;
	int len = mat.length();
	data_t* ptr;
	CheckCudaStatus(cudaMalloc((void**)&ptr, sizeof(data_t) * len));

	to_complex_kernel<data_t> <<<GRID_NUM, BLOCK_NUM >>> (mat.get_ptr(), ptr, len);
	CheckCudaStatus(cudaGetLastError());

	Matrix<data_t, NUM> result(ptr, mat.size(), true);
	return result;
}