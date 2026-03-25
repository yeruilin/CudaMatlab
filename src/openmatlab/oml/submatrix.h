/**
 * @file submatrix.h
 * @author Ruilin Ye
 * @brief API for submatrix
 * @version 2.0
 * @date 2022-12-06
 * 
 * @copyright Copyright (c) 2022
 * 
 */
#pragma once

//Here we must declare this template class first, otherwise debugger claims `Matrix is not a template`
template<typename T,int NUM> class Matrix;
template<typename T> class SubBase;

class span;

/*this class will not be called*/
template<typename T,int NUM>
class SubMatrix:public SubBase<T>
{
public:
    const int D=NUM;
};

/*SubRol*/
template<typename T>
class SubMatrix<T,1>:public SubBase<T>
{
public:
    const int D=1;//dimension
    int ele_index1=0;//span in this dimension

public:
    //mat.D==1
    SubMatrix(Base<T>& mat, const span& row_span):SubBase<T>(mat,row_span)
    {ele_index1=0;};

    //mat.D==2
    SubMatrix(Base<T>& mat, const int row_id, const span& col_span):SubBase<T>(mat,span(row_id,row_id),col_span)
    {ele_index1=1;};

    //mat.D==3
    SubMatrix(Base<T>& mat, const int row_id, const span& col_span,const int depth_id):SubBase<T>(mat,span(row_id,row_id),col_span,span(depth_id,depth_id))
    {ele_index1=1;};

    SubMatrix(Base<T>& mat, const int row_id, const int col_id,const span& depth_span):SubBase<T>(mat,span(row_id,row_id),span(col_id,col_id),depth_span)
    {ele_index1=2;};

    //copy destructor is default

    //assignment constructor: can not use `T` here, because of used in class SubMatrix<T>
    template<typename U,int NUM> inline SubMatrix<U,1>& operator=(const SubMatrix<U,NUM>& other){
        if(this!=&other){
            SubBase<U>::operator=(other);
        }
        return *this;
    };
    template<typename U,int NUM> inline SubMatrix<U,1>& operator=(const Matrix<U,NUM>& othermat){
        SubBase<U>::operator=(othermat.base);
        return *this;
    };
    inline SubMatrix<T,1>& operator=(const T val){
        SubBase<T>::operator=(val);
        return *this;
    };

    ~SubMatrix(){};

public:
    inline T& operator()(const int in_row)//visit an element
    {
        std::vector<int> index(this->base_D,0);
        index[ele_index1]=in_row;

        std::vector<int> start_index = this->get_start_index();
        for (int i = 0; i < this->base_D; i++) { index[i] = index[i] + start_index[i]; }//now we get the this->base_D-dimension index
        
        std::vector<int> matstrides= this->mat.get_strides();
        int matindex=0;
        for(int i=0;i<matstrides.size();i++){
            matindex+=index[i]*matstrides[i];
        }
        T* ptr= this->mat.get_ptr();
        return ptr[matindex];
    }
    inline T operator()(const int in_row) const{
        std::vector<int> index(this->base_D, 0);
        index[ele_index1] = in_row;

        std::vector<int> start_index = this->get_start_index();
        for (int i = 0; i < this->base_D; i++) { index[i] = index[i] + start_index[i]; }//now we get the this->base_D-dimension index

        std::vector<int> matstrides = this->mat.get_strides();
        int matindex = 0;
        for (int i = 0; i < matstrides.size(); i++) {
            matindex += index[i] * matstrides[i];
        }
        T* ptr = this->mat.get_ptr();
        return ptr[matindex];
    }
};

/*SubCol*/
template<typename T>
class SubMatrix<T,-1>:public SubBase<T>
{
public:
    const int D=1;//dimension
    int ele_index1=0;//span in this dimension

public:
    //mat.D==1
    SubMatrix(Base<T>& mat, const span& row_span):SubBase<T>(mat,row_span)
    {ele_index1=0;};

    //mat.D==2
    SubMatrix(Base<T>& mat, const span& row_span, const int col_id):SubBase<T>(mat,row_span,span(col_id,col_id))
    {ele_index1=0;};

    //mat.D==3
    SubMatrix(Base<T>& mat, const span& row_span, const int col_id,const int depth_id):SubBase<T>(mat,row_span,span(col_id,col_id),span(depth_id,depth_id))
    {ele_index1=0;};

    //copy destructor is default

    //assignment constructor
    template<typename U,int NUM> inline SubMatrix<U,-1>& operator=(const SubMatrix<U,NUM>& other){
        SubBase<U>::operator=(other);
        return *this;
    };
    template<typename U,int NUM> inline SubMatrix<U,-1>& operator=(const Matrix<U,NUM>& othermat){
        SubBase<U>::operator=(othermat.base);
        return *this;
    };
    inline SubMatrix<T,-1>& operator=(const T val){
        SubBase<T>::operator=(val);
        return *this;
    };

    ~SubMatrix(){};

public:
    inline T& operator()(const int in_row)//visit an element
    {
        std::vector<int> index(this->base_D,0);
        index[ele_index1]=in_row;

        std::vector<int> start_index = this->get_start_index();
        for (int i = 0; i < this->base_D; i++) { index[i] = index[i] + start_index[i]; }//now we get the this->base_D-dimension index
        
        std::vector<int> matstrides= this->mat.get_strides();
        int matindex=0;
        for(int i=0;i<matstrides.size();i++){
            matindex+=index[i]*matstrides[i];
        }
        T* ptr= this->mat.get_ptr();
        return ptr[matindex];
    }
    inline T operator()(const int in_row) const{
        std::vector<int> index(this->base_D, 0);
        index[ele_index1] = in_row;

        std::vector<int> start_index = this->get_start_index();
        for (int i = 0; i < this->base_D; i++) { index[i] = index[i] + start_index[i]; }//now we get the this->base_D-dimension index

        std::vector<int> matstrides = this->mat.get_strides();
        int matindex = 0;
        for (int i = 0; i < matstrides.size(); i++) {
            matindex += index[i] * matstrides[i];
        }
        T* ptr = this->mat.get_ptr();
        return ptr[matindex];
    }
};

/*SubMat*/
template<typename T>
class SubMatrix<T,2>:public SubBase<T>
{
public:
    const int D=2;//dimension
    int ele_index1=0;//span in this dimension
    int ele_index2=1;

public:
    //mat.D==2
    SubMatrix(Base<T>& mat, const span& row_span, const span& col_span):SubBase<T>(mat,row_span,col_span)
    {ele_index1=0;ele_index2=1;};

    //mat.D==3
    SubMatrix(Base<T>& mat, const span& row_span, const span& col_span,const int depth_id):SubBase<T>(mat,row_span,col_span,span(depth_id,depth_id))
    {ele_index1=0;ele_index2=1;};

    SubMatrix(Base<T>& mat, const span& row_span, const int col_id,const span& depth_span):SubBase<T>(mat,row_span,span(col_id,col_id),depth_span)
    {ele_index1=0;ele_index2=2;};

    SubMatrix(Base<T>& mat, const int row_id, const span& col_span,const span& depth_span):SubBase<T>(mat,span(row_id,row_id),col_span,depth_span)
    {ele_index1=1;ele_index2=2;};

    //copy destructor is default

    //assignment constructor
    template<typename U,int NUM> inline SubMatrix<U,2>& operator=(const SubMatrix<U,NUM>& other){
        if(this!=&other){
            SubBase<U>::operator=(other);
        }
        return *this;
    };
    template<typename U,int NUM> inline SubMatrix<U,2>& operator=(const Matrix<U,NUM>& othermat){
        SubBase<U>::operator=(othermat.base);
        return *this;
    };
    inline SubMatrix<T,2>& operator=(const T val){
        SubBase<T>::operator=(val);
        return *this;
    };

    ~SubMatrix(){};

public:
    inline T& operator()(const int in_row,const int in_col)//visit an element
    {
        std::vector<int> index(this->base_D,0);
        index[ele_index1]=in_row;
        index[ele_index2]=in_col;

        std::vector<int> start_index = this->get_start_index();
        for (int i = 0; i < this->base_D; i++) { index[i] = index[i] + start_index[i]; }//now we get the this->base_D-dimension index
        
        std::vector<int> matstrides= this->mat.get_strides();
        int matindex=0;
        for(int i=0;i<matstrides.size();i++){
            matindex+=index[i]*matstrides[i];
        }
        T* ptr= this->mat.get_ptr();
        return ptr[matindex];
    }
    inline T operator()(const int in_row,const int in_col) const{
        std::vector<int> index(this->base_D,0);
        index[ele_index1]=in_row;
        index[ele_index2]=in_col;

        std::vector<int> start_index = this->get_start_index();
        for (int i = 0; i < this->base_D; i++) { index[i] = index[i] + start_index[i]; }//now we get the this->base_D-dimension index
        
        std::vector<int> matstrides= this->mat.get_strides();
        int matindex=0;
        for(int i=0;i<matstrides.size();i++){
            matindex+=index[i]*matstrides[i];
        }
        T* ptr= this->mat.get_ptr();
        return ptr[matindex];
    }
};

/*SubCube*/
template<typename T>
class SubMatrix<T,3>:public SubBase<T>
{
public:
    const int D=3;//dimension

public:
    //mat.D==3
    SubMatrix(Base<T>& mat, const span& row_span, const span& col_span,const span& depth_span):SubBase<T>(mat,row_span,col_span,depth_span)
    {};

    //copy destructor is default

    //assignment constructor
    template<typename U,int NUM> inline SubMatrix<U,3>& operator=(const SubMatrix<U,NUM>& other){
        if(this!=&other){
            SubBase<T>::operator=(other);
        }
        return *this;
    };
    template<typename U,int NUM> inline SubMatrix<U,3>& operator=(const Matrix<U,NUM>& othermat){
        SubBase<T>::operator=(othermat.base);
        return *this;
    };
    inline SubMatrix<T,3>& operator=(const T val){
        SubBase<T>::operator=(val);
        return *this;
    };

    ~SubMatrix(){};

public:
    inline T& operator()(const int in_row,const int in_col,const int in_depth)//visit an element
    {
        std::vector<int> index={in_row,in_col,in_depth};

        std::vector<int> start_index = this->get_start_index();
        for (int i = 0; i < this->base_D; i++) { index[i] = index[i] + start_index[i]; }//now we get the this->base_D-dimension index
        
        std::vector<int> matstrides= this->mat.get_strides();
        int matindex=0;
        for(int i=0;i<matstrides.size();i++){
            matindex+=index[i]*matstrides[i];
        }
        T* ptr= this->mat.get_ptr();
        return ptr[matindex];
    }

    inline T operator()(const int in_row,const int in_col,const int in_depth) const{
        std::vector<int> index={in_row,in_col,in_depth};

        std::vector<int> start_index = this->get_start_index();
        for (int i = 0; i < this->base_D; i++) { index[i] = index[i] + start_index[i]; }//now we get the this->base_D-dimension index
        
        std::vector<int> matstrides= this->mat.get_strides();
        int matindex=0;
        for(int i=0;i<matstrides.size();i++){
            matindex+=index[i]*matstrides[i];
        }
        T* ptr= this->mat.get_ptr();
        return ptr[matindex];
    }
};

/**
    * @brief Achievement of the calculation of the template class SubMatrix: +*-/ in "submatrix.inl"
    * 
    */
/*Add two matrix item by item and return a new one. The two matrices are in GPU*/
template<typename T,int NUM> Matrix<T,NUM> operator*(const SubMatrix<T,NUM>& submat1, const SubMatrix<T,NUM>& submat2);
template<typename T,int NUM> Matrix<T,NUM> operator*(const SubMatrix<T,NUM>& submat, const Matrix<T,NUM>& mat);
template<typename T,int NUM> Matrix<T,NUM> operator*(const Matrix<T,NUM>& mat,const SubMatrix<T,NUM>& submat);
template<typename U, typename V,int NUM> Matrix<U,NUM> operator* (const V scalar, const SubMatrix<U,NUM>& submat1);
template<typename U,typename V,int NUM> Matrix<U,NUM> operator* (const SubMatrix<U,NUM>& submat1, const V scalar);

/*Add two matrix item by item and return a new one. The two matrices are in GPU*/
template<typename T,int NUM> Matrix<T,NUM> operator+(const SubMatrix<T,NUM>& submat1, const SubMatrix<T,NUM>& submat2);
template<typename T,int NUM> Matrix<T,NUM> operator+(const SubMatrix<T,NUM>& submat, const Matrix<T,NUM>& mat);
template<typename T,int NUM> Matrix<T,NUM> operator+(const Matrix<T,NUM>& mat,const SubMatrix<T,NUM>& submat);
template<typename U, typename V,int NUM> Matrix<U,NUM> operator+(const V scalar, const SubMatrix<U,NUM>& submat1);
template<typename U,typename V,int NUM> Matrix<U,NUM> operator+(const SubMatrix<U,NUM>& submat1, const V scalar);

/*Substract two matrix item by item and return a new one. The two matrices are in GPU*/
template<typename T,int NUM> Matrix<T,NUM> operator-(const SubMatrix<T,NUM>& submat1, const SubMatrix<T,NUM>& submat2);
template<typename T,int NUM> Matrix<T,NUM> operator-(const SubMatrix<T,NUM>& submat, const Matrix<T,NUM>& mat);
template<typename T,int NUM> Matrix<T,NUM> operator-(const Matrix<T,NUM>& mat,const SubMatrix<T,NUM>& submat);
template<typename U, typename V,int NUM> Matrix<U,NUM> operator-(const V scalar, const SubMatrix<U,NUM>& submat1);
template<typename U,typename V,int NUM> Matrix<U,NUM> operator-(const SubMatrix<U,NUM>& submat1, const V scalar);

/*Divide two matrix item by item and return a new one. The two matrices are in GPU*/
//@warning: these methods do not examine whether dividers are zero
template<typename T,int NUM> Matrix<T,NUM> operator/(const SubMatrix<T,NUM>& submat1, const SubMatrix<T,NUM>& submat2);
template<typename T,int NUM> Matrix<T,NUM> operator/(const SubMatrix<T,NUM>& submat, const Matrix<T,NUM>& mat);
template<typename T,int NUM> Matrix<T,NUM> operator/(const Matrix<T,NUM>& mat,const SubMatrix<T,NUM>& submat);
template<typename U, typename V,int NUM> Matrix<U,NUM> operator/(const V scalar, const SubMatrix<U,NUM>& submat1);
template<typename U,typename V,int NUM> Matrix<U,NUM> operator/(const SubMatrix<U,NUM>& submat1, const V scalar);

#include"submatrix.inl"