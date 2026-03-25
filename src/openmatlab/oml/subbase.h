/**
 * @file subbase.h
 * @author Ruilin Ye
 * @brief 
 * @version 2.0
 * @date 2022-12-06
 * 
 * @copyright Copyright (c) 2022
 * 
 */
 
#pragma once

//Here we must declare this template class first, otherwise debugger claims `Matrix is not a template`
template<typename T,int NUM> class Matrix;
template<typename T>class Base;

class span;

/**
    * @brief SubBase is the base class of SubMatrix<T>
    * 
    * @tparam T 
    */
template<typename T>
class SubBase
{
public:
    Base<T>& mat;//reference of a existed memory block

    span span_x;//span in xyz direction
    span span_y;
    span span_z;

    int base_D;//mat.D

    std::vector<int> strides;//strides in every direction within submat

public:
    SubBase(Base<T>& mat, const span& row_span):mat(mat),base_D(1)
    {
        assert(mat.D==1); std::vector<int> size_=mat.size();
        if (!row_span.is_all()){span_x=row_span;}
        else {span_x = span(0,size_[0]-1);}
        strides.push_back(1);
    }

    SubBase(Base<T>& mat, const span& row_span, const span& col_span):mat(mat),base_D(2)
    {
        assert(mat.D==2); std::vector<int> size_=mat.size();
        if (!row_span.is_all()){span_x=row_span;}
        else {span_x = span(0,size_[0]-1);}
        if (!col_span.is_all()){span_y=col_span;}
        else {span_y = span(0,size_[1]-1);}
        strides.push_back(span_y.length());
        strides.push_back(1);
    }

    SubBase(Base<T>& mat, const span& row_span, const span& col_span,const span& depth_span):mat(mat),base_D(3)
    {
        assert(mat.D==3); std::vector<int> size_=mat.size();
        if (!row_span.is_all()){span_x=row_span;}
        else {span_x = span(0,size_[0]-1);}
        if (!col_span.is_all()){span_y=col_span;}
        else {span_y = span(0,size_[1]-1);}
        if (!depth_span.is_all()){span_z=depth_span;}
        else {span_z = span(0,size_[2]-1);}
        strides.push_back(span_z.length()*span_y.length());
        strides.push_back(span_z.length());
        strides.push_back(1);
    }

    //copy destructor is default

    //assignment constructor
    inline SubBase<T>& operator=  (const SubBase<T>& submat){
        assert(this->in_gpu() == submat.in_gpu());
        assert(this->length() == submat.length());

        size_t len = submat.length();
        if (this->in_gpu()){//gpu copy
            sub2sub_kernel << <GRID_NUM, BLOCK_NUM >> > (this->get_ptr(), submat.mat.get_ptr(), len,
                Vector<int>(this->get_strides()), Vector<int>(this->mat.get_strides()), Vector<int>(this->get_start_index()),
                Vector<int>(submat.get_strides()), Vector<int>(submat.mat.get_strides()), Vector<int>(submat.get_start_index()));
            CheckCudaStatus(cudaGetLastError());
        }
        else{//cpu copy
            for (int i = 0; i < len; i++){(*this)[i] = submat[i];}
        }
        return *this;
    };
    
    inline SubBase<T>& operator=(const Base<T>& othermat){
        assert(othermat.device() == this->in_gpu());
        assert(this->length() == othermat.length());

        size_t len = othermat.length();
        if (this->in_gpu()){//gpu copy
            mat2sub_kernel<<<dim3(GRID_NUM, GRID_NUM), BLOCK_NUM>>>(this->get_ptr(), othermat.get_ptr(), len,
                Vector<int>(this->get_strides()), Vector<int>(this->mat.get_strides()), Vector<int>(this->get_start_index()));
            CheckCudaStatus(cudaGetLastError());
        }
        else{//cpu copy
            for (int i = 0; i < len; i++){(*this)[i] = othermat[i];}
        }
        return *this;
    };

    inline SubBase<T>& operator=(const T val){
        size_t len = this->length();
        if (this->in_gpu()){//gpu copy
            fillsub_value_kernel<<<GRID_NUM, BLOCK_NUM>>>(this->get_ptr(), val, len,
                Vector<int>(this->get_strides()), Vector<int>(this->mat.get_strides()), Vector<int>(this->get_start_index()));
            CheckCudaStatus(cudaGetLastError());
        }
        else{//cpu copy
            for (int i = 0; i < len; i++){(*this)[i] =val;}
        }
        return *this;
    };

    ~SubBase(){};

public:
    //visit the SubBase like a 1d array
    inline T& operator[](const int ii){
        int matindex=subindex2matindex(ii,this->strides,mat.get_strides(),this->get_start_index());
        return mat[matindex];
    };
    inline T operator[](const int ii) const{
        int matindex=subindex2matindex(ii,this->strides,mat.get_strides(),this->get_start_index());
        return mat[matindex];
    };

public:
    //how many elements are included in the SubBase
    size_t length() const{
        size_t len=1; std::vector<int> size_=size();
        for(int i=0;i<size_.size();i++){len*=size_[i];}
        return len;
    };

    bool in_gpu() const{return mat.device();};//whether it is in GPU

    //dimension in every direction, with `base_D` elements in the vector
    inline std::vector<int> size() const{
        std::vector<int> vec;vec.push_back(span_x.length());
        if(base_D==2){vec.push_back(span_y.length());}
        else if(base_D==3){vec.push_back(span_y.length());vec.push_back(span_z.length());}
        return vec;
    };
    //get strides in every direction within submat
    inline std::vector<int> get_strides() const{
        std::vector<int> shape=size(); std::vector<int> strides=shape;strides[base_D-1]=1;
        for(int i=base_D-2;i>=0;i--){strides[i]=shape[i+1]*strides[i+1];}
        return strides;
    }
    //get start indices in every direction
    inline std::vector<int> get_start_index() const{
        std::vector<int> index;
        if(base_D==1){index.push_back(span_x.start);}
        else if(base_D==2){index.push_back(span_x.start);index.push_back(span_y.start);}
        else if(base_D==3){index.push_back(span_x.start);index.push_back(span_y.start);index.push_back(span_z.start);}
        return index;
    };
    inline T* get_ptr() const{return mat.get_ptr();};//get the pointer in `mat`
};