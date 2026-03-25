/**
 * @file config.h
 * @author Ruilin Ye
 * @brief Configure constants in the program
 * @version 0.1
 * @date 2022-11-27
 * 
 * @copyright Copyright (c) 2022
 * 
 */
#pragma once

/*
* @brief Check Cuda status
* 
* @param status 
*/
inline void CheckCudaStatus(cudaError_t status) {
    if (status != cudaSuccess) {
        printf("Cuda API failed with status %d: %s\n", status,
            cudaGetErrorString(status));
        throw std::logic_error("Cuda API failed");
    }
}


inline void CheckCublasStatus(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("CuBLAS API failed with status %d, %d, %s\n", status, __LINE__,
            __FILE__);
        throw std::logic_error("Cuda API failed");
    }
}

inline void CheckCufftStatus(cufftResult status) {
    if (status != CUFFT_SUCCESS) {
        printf("CuFFT API failed with status %d, %d, %s\n", status, __LINE__,
            __FILE__);
        throw std::logic_error("Cuda API failed");
    }
}