/**
 * @file auxilliary.h
 * @author Ruilin Ye
 * @brief 
 * @version 0.1
 * @date 2022-12-03
 * 
 * @copyright Copyright (c) 2022
 * 
 */
#pragma once

template<typename T> class Vector;
template<typename T, int NUM> struct Array;

//used in submatrix visit
__host__ __device__ static int subindex2matindex(const int _index,const Vector<int> strides_in,const Vector<int> strides_out,const Vector<int> start_index)
{
    int D = strides_in.size();//dimension of the matrix
    Vector<int> index_array(3);
    int index=_index;
    
    //calculate the index in local coordinate
    for(int i=0;i<D;i++)
    {
        int tempindex=index/strides_in[i];
        index_array[i]=tempindex;
        index=index- tempindex*strides_in[i];
    }
    //add bias from the start position
    for(int i=0;i<D;i++)
    {
        index_array[i]+=start_index[i];//get n-d index in the larget matrix
    }

    int matindex=0;
    for(int i=0;i<D;i++)
    {
        matindex+=index_array[i]*strides_out[i];//get the linear index in the large matrix
    }
    return matindex;
}