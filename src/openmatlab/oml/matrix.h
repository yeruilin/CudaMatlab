/**
* @file matrix.h
* @author Ruilin Ye
* @brief 
* @version 2.0
* @date 2022-12-05
* 
* @copyright Copyright (c) 2022
* 
*/
#pragma once


template<typename T, int NUM> class SubMatrix;
template<typename T>class vector;

// this class is no need to implement
template<typename T,int NUM> 
class Matrix
{
public:
    Matrix(T* start, const int NX,bool in_gpu=true,bool need_copy=true);

    //initialization a 2-d Base
    Matrix(T* start, const int NX, const int NY,bool in_gpu=true,bool need_copy=true);

    //initialization a 3-d Base
    Matrix(T* start, const int NX, const int NY, const int NZ,bool in_gpu=true,bool need_copy=true);

    //initialization using a vector
    Matrix(T* start, const std::vector<int>& size_array,bool in_gpu=true,bool need_copy=true);
    Matrix(T* start, const std::vector<uint32_t>& size_array,bool in_gpu=true,bool need_copy=true);

    //destructor function
    ~Matrix();

    // copy constructor
    Matrix(const Matrix<T,NUM>& other);
    Matrix(const SubMatrix<T, NUM>& other);

    // assignment constructor
    Matrix<T,NUM>& operator=(const Matrix<T,NUM>& other);
    Matrix<T,NUM>& operator=(const SubMatrix<T,NUM>& other);
    Matrix<T,NUM>& operator=(const T val);//assign the elements with a uniform value

public:
    size_t length() const { return base.length(); };//return how many elements are restored
    std::vector<int> size() const{return base.size();};//return the size
    bool device() const { return base.device(); };// 0: CPU, 1:GPU
    //copy this object to CPU or GPU,if `destroy_origin`, free the memory in the origin place
    void to(std::string device, bool destroy_origin = false){return base.to(device,destroy_origin);};
    T* get_ptr() const{ return base.get_ptr(); };//return the array pointer
    std::vector<int> get_strides() const { return base.get_strides(); };//get strides in every direction within the Base
    void release() const { return base.release(); };// release memory

public:
    int D;//dimension
    Base<T> base;//manage memory
};

/*Row*/
template<typename T>
class Matrix<T,1>
{
public:
    Matrix(T* start, const int NX,bool in_gpu=true,bool need_copy=true):base(start,NX,in_gpu,need_copy)
    {};
    Matrix(T* start, const std::vector<int>& size_array,bool in_gpu=true,bool need_copy=true):base(start,size_array,in_gpu,need_copy)
    {};
    explicit Matrix(Base<T>& base):base(base)
    {};
    
    ~Matrix(){};//destructor function
    // copy constructor
    Matrix(const Matrix<T,1>& other){
        base=other.base;
    };

    // assignment constructor
    Matrix<T,1>& operator=(const Matrix<T,1>& other){
        base=other.base;return *this;
    };

    //assign the elements with a uniform value
    Matrix<T,1>& operator=(const T val){
        base=val;return *this;
    };

    /*from submatrix to matrix*/
    template<typename U,int NUM> Matrix<U,1>& operator=(const SubMatrix<U,NUM>& other){base=other;return *this;};
    Matrix(const SubMatrix<T,1>& other):base(other){};

public:
    //visit the subBase like a 1d array
    inline T& operator[](const int ii){T* ptr=base.get_ptr();return ptr[ii];};
    inline T operator[](const int ii) const{T* ptr=base.get_ptr();return ptr[ii];};
    //slice
    inline T& operator()(const int in_row){T* ptr=base.get_ptr();return ptr[in_row];};//visit an element
    inline T operator()(const int in_row) const{T* ptr=base.get_ptr();return ptr[in_row];};

    inline SubMatrix<T,1> operator()(const span& row_span){//visit an span
        assert(D==1); std::vector<int> size_=size();
        span row_span_(0,size_[0]-1);
        if(!row_span.is_all())
        {
            assert(row_span.in(row_span_));
            row_span_=row_span;
        }
        
        SubMatrix<T,1> submat(this->base,row_span_);
        return submat;
    };
    inline const SubMatrix<T,1> operator()(const span& row_span) const;

public:
    void release() { return base.release(); };// release memory
    size_t length() const { return base.length(); };//return how many elements are restored
    std::vector<int> size() const{return base.size();};//return the size
    bool device() const { return base.device(); }// 0: CPU, 1:GPU
    //copy this object to CPU or GPU,if `destroy_origin`, free the memory in the origin place
    void to(std::string device, bool destroy_origin = false){return base.to(device,destroy_origin);};
    T* get_ptr() const{ return base.get_ptr(); };//return the array pointer
    std::vector<int> get_strides() const { return base.get_strides(); };//get strides in every direction within the Base

    Matrix<T,-1> t() const;

public:
    const int D=1;//dimension
    Base<T> base;//manage memory
};

/*Col*/
template<typename T>
class Matrix<T,-1>
{
public:
    Matrix(T* start, const int NX,bool in_gpu=true,bool need_copy=true):base(start,NX,in_gpu,need_copy){};
    Matrix(T* start, const std::vector<int>& size_array,bool in_gpu=true,bool need_copy=true):base(start,size_array,in_gpu,need_copy){};
    explicit Matrix(Base<T> base):base(base){};
    ~Matrix(){};//destructor function
    // copy constructor
    Matrix(const Matrix<T,-1>& other){
        base=other.base;
    };

    // assignment constructor
    Matrix<T,-1>& operator=(const Matrix<T,-1>& other){
        base=other.base;return *this;
    };
    //assign the elements with a uniform value
    Matrix<T,-1>& operator=(const T val){
        base=val;return *this;
    };

    /*from submatrix to matrix*/
    template<typename U,int NUM> Matrix<U,-1>& operator=(const SubMatrix<U,NUM>& other){base=other;return *this;};
    Matrix(const SubMatrix<T,-1>& other):base(other){};

public:
    //visit the subBase like a 1d array
    inline T& operator[](const int ii){T* ptr=base.get_ptr();return ptr[ii];};
    inline T operator[](const int ii) const{T* ptr=base.get_ptr();return ptr[ii];};
    //slice
    inline T& operator()(const int in_col){T* ptr=base.get_ptr();return ptr[in_col];};//visit an element
    inline T operator()(const int in_col) const{T* ptr=base.get_ptr();return ptr[in_col];};

    inline SubMatrix<T,-1> operator()(const span& col_span){//visit an span
        assert(D==1); std::vector<int> size_=size();
        span col_span_(0,size_[0]-1);
        if(!col_span.is_all())
        {
            assert(col_span.in(col_span_));
            col_span_=col_span;
        }
        
        SubMatrix<T,-1> submat(this->base,col_span_);
        return submat;        
    }
    inline const SubMatrix<T,-1> operator()(const span& col_span) const;

public:
    void release() { return base.release(); };// release memory
    size_t length() const { return base.length(); };//return how many elements are restored
    std::vector<int> size() const{return base.size();};//return the size
    bool device() const { return base.device(); }// 0: CPU, 1:GPU
    //copy this object to CPU or GPU,if `destroy_origin`, free the memory in the origin place
    void to(std::string device, bool destroy_origin = false){return base.to(device,destroy_origin);};
    T* get_ptr() const{ return base.get_ptr(); };//return the array pointer
    std::vector<int> get_strides() const { return base.get_strides(); };//get strides in every direction within the Base
    Matrix<T,1> t() const;

public:
    const int D=1;//dimension
    Base<T> base;//manage memory
};

/*Mat*/
template<typename T>
class Matrix<T,2>
{
public:
    Matrix(T* start, const int NX,const int NY,bool in_gpu=true,bool need_copy=true):base(start, NX, NY, in_gpu, need_copy) {};
    Matrix(T* start, const std::vector<int>& size_array,bool in_gpu=true,bool need_copy=true):base(start,size_array,in_gpu,need_copy){};
    explicit Matrix(Base<T>& base):base(base){};
    ~Matrix(){};//destructor function
    // copy constructor
    Matrix(const Matrix<T,2>& other){
        base=other.base;
    };

    // assignment constructor
    Matrix<T,2>& operator=(const Matrix<T,2>& other){
        base=other.base;return *this;
    };
    //assign the elements with a uniform value
    Matrix<T,2>& operator=(const T val){
        base=val;return *this;
    };

    /*from submatrix to matrix*/
    template<typename U,int NUM> Matrix<U,2>& operator=(const SubMatrix<U,NUM>& other){base=other;return *this;};
    Matrix(const SubMatrix<T,2>& other):base(other){};

public:
    //visit the subBase like a 1d array
    inline T& operator[](const int ii){T* ptr=base.get_ptr();return ptr[ii];};
    inline T operator[](const int ii) const{T* ptr=base.get_ptr();return ptr[ii];};

    /*slice*/
    //visit an element
    inline T& operator()(const int in_row, const int in_col)
    {
        std::vector<int> size_=size();int index=size_[1]*in_row+in_col;
        T* ptr=base.get_ptr();return ptr[index];
    };
    inline T operator()(const int in_row, const int in_col) const{
        std::vector<int> size_=size();int index=size_[1]*in_row+in_col;
        T* ptr=base.get_ptr();return ptr[index];
    };

    inline SubMatrix<T,1> operator()(const int row_num, const span& col_span){//one row within a column span
        assert(D==2); std::vector<int> size_=size();
        span row_span_(0,size_[0]-1);
        span col_span_(0,size_[1]-1);
        if(!col_span.is_all())
        {
            assert(col_span.in(col_span_));
            col_span_=col_span;
        }
        
        assert(row_span_.include(row_num));
        
        SubMatrix<T,1> submat(this->base,row_num,col_span_);
        return submat;
    };
    inline SubMatrix<T,1> operator()(const int row_num, const span& col_span) const;

    inline SubMatrix<T,-1> operator()(const span& row_span, const int col_num){//one span within a row span
        assert(D==2); std::vector<int> size_=size();
        span row_span_(0,size_[0]-1);
        span col_span_(0,size_[1]-1);
        if(!row_span.is_all())
        {
            assert(row_span.in(row_span_));
            row_span_=row_span;
        }
        
        assert(col_span_.include(col_num));
        
        SubMatrix<T,-1> submat(this->base,row_span_,col_num);
        return submat;
    };
    inline const SubMatrix<T,-1> operator()(const span& row_span, const int col_num) const;

    inline SubMatrix<T,2> operator()(const span& row_span, const span& col_span){//subBase in row and column span
        assert(D==2); std::vector<int> size_=size();
        span row_span_(0, size_[0]-1);
        span col_span_(0, size_[1]-1);
        if(!row_span.is_all())
        {
            assert(row_span.in(row_span_));
            row_span_=row_span;
        }
        if(!col_span.is_all())
        {
            assert(col_span.in(col_span_));
            col_span_=col_span;
        }
        
        SubMatrix<T,2> submat(this->base,row_span_,col_span_);
        return submat;
    };
    inline const SubMatrix<T,2> operator()(const span& row_span, const span& col_span) const;

public:
    void release() { return base.release(); };// release memory
    size_t length() const { return base.length(); };//return how many elements are restored
    std::vector<int> size() const{return base.size();};//return the size
    bool device() const { return base.device(); }// 0: CPU, 1:GPU
    //copy this object to CPU or GPU,if `destroy_origin`, free the memory in the origin place
    void to(std::string device, bool destroy_origin = false){return base.to(device,destroy_origin);};
    T* get_ptr() const{ return base.get_ptr(); };//return the array pointer
    std::vector<int> get_strides() const { return base.get_strides(); };//get strides in every direction within the Base
    
    Matrix<T,2> t() const;

public:
    const int D=2;//dimension
    Base<T> base;//manage memory
};

/*Cube*/
template<typename T>
class Matrix<T,3>
{
public:
    Matrix(T* start, const int NX,const int NY,const int NZ,bool in_gpu=true,bool need_copy=true):base(start,NX,NY,NZ,in_gpu,need_copy){};
    Matrix(T* start, const std::vector<int>& size_array,bool in_gpu=true,bool need_copy=true):base(start,size_array,in_gpu,need_copy){};
    explicit Matrix(Base<T> base):base(base){};
    ~Matrix(){};//destructor function
    // copy constructor
    Matrix(const Matrix<T,3>& other){
        base=other.base;
    };

    // assignment constructor
    Matrix<T,3>& operator=(const Matrix<T,3>& other){
        base=other.base;return *this;
    };
    //assign the elements with a uniform value
    Matrix<T,3>& operator=(const T val){
        base=val;return *this;
    };

    /*from submatrix to matrix*/
    template<typename U,int NUM> Matrix<T,3>& operator=(const SubMatrix<U,NUM>& other){base=other;return *this;};
    Matrix(const SubMatrix<T,3>& other):base(other){};

public:
    //visit the subBase like a 1d array
    inline T& operator[](const int ii){T* ptr=this->base.get_ptr();return ptr[ii];};
    inline T operator[](const int ii) const{T* ptr=this->base.get_ptr();return ptr[ii];};
    //slice
    inline T& operator()(const int in_row, const int in_col,const int in_depth){//visit an element
        std::vector<int> size_=size();int index=size_[1]*size_[2]*in_row+size_[2]*in_col+in_depth;
        T* ptr=base.get_ptr();return ptr[index];
    };
    inline T operator()(const int in_row, const int in_col,const int in_depth) const{
        std::vector<int> size_=size();int index=size_[1]*size_[2]*in_row+size_[2]*in_col+in_depth;
        T* ptr=base.get_ptr();return ptr[index];
    };

    inline SubMatrix<T, -1> operator()(const span& row_span, const int in_col, const int in_depth)//only row has span
    {
        assert(this->D == 3); std::vector<int> size_ = this->size();
        span row_span_(0, size_[0] - 1);
        span col_span_(0, size_[1] - 1);
        span depth_span_(0, size_[2] - 1);
        if (!row_span.is_all())
        {
            assert(row_span.in(row_span_));
            row_span_ = row_span;
        }
        assert(col_span_.include(in_col));

        assert(depth_span_.include(in_depth));

        SubMatrix<T, -1> submat(this->base, row_span_, in_col, in_depth);
        return submat;
    };
    inline const SubMatrix<T,-1> operator()(const span& row_span, const int in_col,const int in_depth) const;

    inline SubMatrix<T, 1> operator()(const int in_row, const span& col_span, const int in_depth)//only column has span
    {
        assert(this->D == 3); std::vector<int> size_ = this->size();
        span row_span_(0, size_[0] - 1);
        span col_span_(0, size_[1] - 1);
        span depth_span_(0, size_[2] - 1);

        assert(row_span_.include(in_row));

        if (!col_span.is_all())
        {
            assert(col_span.in(col_span_));
            col_span_ = col_span;
        }
        assert(depth_span_.include(in_depth));

        SubMatrix<T, 1> submat(this->base, in_row, col_span_, in_depth);
        return submat;
    };
    inline const SubMatrix<T,1> operator()(const int in_row, const span& col_span,const int in_depth) const;

    inline SubMatrix<T, 1> operator()(const int in_row, const int in_col, const span& depth_span)//only depth has span
    {
        assert(this->D == 3); std::vector<int> size_ =this->size();
        span row_span_(0, size_[0] - 1);
        span col_span_(0, size_[1] - 1);
        span depth_span_(0, size_[2] - 1);

        assert(row_span_.include(in_row));

        assert(col_span_.include(in_col));

        if (!depth_span.is_all())
        {
            assert(depth_span.in(depth_span_));
            depth_span_ = depth_span;
        }
        SubMatrix<T, 1> submat(this->base, in_row, in_col, depth_span_);
        return submat;
    };
    inline const SubMatrix<T,1> operator()(const int in_row, const int in_col,const span& depth_span) const;

    inline SubMatrix<T, 2> operator()(const span& row_span, const span& col_span, const int in_depth)////row and column have span
    {
        assert(D == 3); std::vector<int> size_ = size();
        span row_span_(0, size_[0] - 1);
        span col_span_(0, size_[1] - 1);
        span depth_span_(0, size_[2] - 1);
        if (!row_span.is_all())
        {
            assert(row_span.in(col_span_));
            row_span_ = row_span;
        }
        if (!col_span.is_all())
        {
            assert(col_span.in(col_span_));
            col_span_ = col_span;
        }
        assert(depth_span_.include(in_depth));

        SubMatrix<T, 2> submat(this->base, row_span_, col_span_, in_depth);
        return submat;
    };
    inline const SubMatrix<T,2> operator()(const span& row_span, const span& col_span,const int in_depth) const;

    inline SubMatrix<T, 2> operator()(const span& row_span, const int in_col, const span& depth_span)//row and depth have span
    {
        assert(D == 3); std::vector<int> size_ = size();
        span row_span_(0, size_[0] - 1);
        span col_span_(0, size_[1] - 1);
        span depth_span_(0, size_[2] - 1);
        if (!row_span.is_all())
        {
            assert(row_span.in(col_span_));
            row_span_ = row_span;
        }
        assert(col_span_.include(in_col));

        if (!depth_span.is_all())
        {
            assert(depth_span.in(depth_span_));
            depth_span_ = depth_span;
        }
        SubMatrix<T, 2> submat(this->base, row_span_, in_col, depth_span_);
        return submat;
    };
    inline const SubMatrix<T,2> operator()(const span& row_span, const int in_col,const span& depth_span) const;

    inline SubMatrix<T,2> operator()(const int in_row, const span& col_span,const span& depth_span)//column and depth have span
    {
        assert(D == 3); std::vector<int> size_ = size();
        span row_span_(0, size_[0] - 1);
        span col_span_(0, size_[1] - 1);
        span depth_span_(0, size_[2] - 1);

        assert(row_span_.include(in_row));

        if (!col_span.is_all())
        {
            assert(col_span.in(col_span_));
            col_span_ = col_span;
        }
        if (!depth_span.is_all())
        {
            assert(depth_span.in(depth_span_));
            depth_span_ = depth_span;
        }
        SubMatrix<T, 2> submat(this->base, in_row, col_span_, depth_span_);
        return submat;
    };
    inline const SubMatrix<T,3> operator()(const int in_row, const span& col_span,const span& in_depth) const;
    
    inline SubMatrix<T,3> operator()(const span& row_span, const span& col_span,const span& depth_span)//row,column,depth all have span
    {
        assert(D == 3); std::vector<int> size_ = size();
        span row_span_(0, size_[0] - 1);
        span col_span_(0, size_[1] - 1);
        span depth_span_(0, size_[2] - 1);
        if (!row_span.is_all())
        {
            assert(row_span.in(row_span_));
            row_span_ = row_span;
        }
        if (!col_span.is_all())
        {
            assert(col_span.in(col_span_));
            col_span_ = col_span;
        }
        if (!depth_span.is_all())
        {
            assert(depth_span.in(depth_span_));
            depth_span_ = depth_span;
        }
        SubMatrix<T, 3> submat(this->base, row_span_, col_span_, depth_span_);
        return submat;
    };
    inline const SubMatrix<T,3> operator()(const span& row_span, const span& col_span,const span& depth_span) const;

public:
    void release() { return base.release(); };// release memory
    size_t length() const { return base.length(); };//return how many elements are restored
    std::vector<int> size() const{return base.size();};//return the size
    bool device() const { return base.device(); };// 0: CPU, 1:GPU
    //copy this object to CPU or GPU,if `destroy_origin`, free the memory in the origin place
    void to(std::string device, bool destroy_origin = false){return base.to(device,destroy_origin);};
    T* get_ptr() const{ return base.get_ptr(); };//return the array pointer
    std::vector<int> get_strides() const { return base.get_strides(); };//get strides in every direction within the Base

public:
    const int D=3;//dimension
    Base<T> base;//manage memory
};

template<typename T,int NUM> std::ostream& operator<<(std::ostream& out, const Matrix<T,NUM>& mat);
template<typename T,int NUM> Matrix<T,NUM> operator==(const Matrix<T,NUM>& mat1,const Matrix<T,NUM>& mat2);

// //add item by item
template<typename T, int NUM>Matrix<T, NUM> operator+(const Matrix<T, NUM>& mat1, const Matrix<T, NUM>& mat2);
template<typename U, typename V, int NUM> Matrix<U, NUM> operator+(const V scalar, const Matrix<U, NUM>& mat1);
template<typename U, typename V, int NUM> Matrix<U, NUM> operator+(const Matrix<U, NUM>& mat1, const V scalar);

// //substract item by item
template<typename T, int NUM>Matrix<T, NUM> operator-(const Matrix<T, NUM>& mat1, const Matrix<T, NUM>& mat2);
template<typename U,typename V,int NUM> Matrix<U,NUM> operator-(const V scalar,const Matrix<U,NUM>& mat1);
template<typename U,typename V,int NUM> Matrix<U,NUM> operator-(const Matrix<U,NUM>& mat1, const V scalar);

// //multiple item by item
template<typename T, int NUM>Matrix<T, NUM> operator*(const Matrix<T, NUM>& mat1, const Matrix<T, NUM>& mat2);
template<typename U, typename V, int NUM> Matrix<U, NUM> operator*(const V scalar, const Matrix<U, NUM>& mat1);
template<typename U, typename V, int NUM> Matrix<U, NUM> operator*(const Matrix<U, NUM>& mat1, const V scalar);

// //divide item by item
template<typename T, int NUM>Matrix<T, NUM> operator/(const Matrix<T, NUM>& mat1, const Matrix<T, NUM>& mat2);
template<typename U,typename V,int NUM> Matrix<U,NUM> operator/(const V scalar,const Matrix<U,NUM>& mat1);
template<typename U,typename V,int NUM> Matrix<U,NUM> operator/(const Matrix<U,NUM>& mat1, const V scalar);

//vector and Matrix multiple 
template<typename T>inline Matrix<T,2> operator^(const Matrix<T,2>& mat1,const Matrix<T,2>& mat2);//2d*2d
template<typename T>inline Matrix<T,-1> operator^(const Matrix<T,2>& mat1,const Matrix<T,-1>& mat2);//2d*1d
template<typename T>inline Matrix<T,1> operator^(const Matrix<T,-1>& vec,const Matrix<T,2>& mat);//1d*2d
template<typename T>inline Matrix<T,1> operator^(const Matrix<T,1>& mat1,const Matrix<T,-1>& mat2);//1d dot product
template<typename T>inline Matrix<T,2> operator^(const Matrix<T,-1>& mat1,const Matrix<T,1>& mat2);//1d out product

//complex
template<int NUM> std::ostream& operator<<(std::ostream& out, const Matrix<cuComplex,NUM>& mat);
template<int NUM> std::ostream& operator<<(std::ostream& out, const Matrix<cuDoubleComplex,NUM>& mat);

//multi item by item
template<int NUM> Matrix<cuDoubleComplex,NUM> operator*(const Matrix<cuDoubleComplex,NUM>& mat1,const Matrix<cuDoubleComplex,NUM>& mat2);
template<int NUM> Matrix<cuComplex,NUM> operator*(const Matrix<cuComplex,NUM>& mat1,const Matrix<cuComplex,NUM>& mat2);
template<typename T,int NUM> Matrix<T,NUM> operator*(const Matrix<T,NUM>& mat1,const Matrix<typename to_basic<T>::type,NUM>& mat2);
template<typename T,int NUM> Matrix<T,NUM> operator*(const Matrix<typename to_basic<T>::type,NUM>& mat2, const Matrix<T,NUM>& mat1);
// divide-by-item for complex
template<int NUM> Matrix<cuComplex, NUM> operator/(const Matrix<cuComplex, NUM>& mat1, const float scalar);
template<int NUM> Matrix<cuDoubleComplex, NUM> operator/(const Matrix<cuDoubleComplex, NUM>& mat1, const double scalar);
template<int NUM> Matrix<cuComplex, NUM> operator/(const Matrix<cuComplex, NUM>& mat1, const Matrix<cuComplex, NUM>& mat2);
template<int NUM> Matrix<cuDoubleComplex, NUM> operator/(const Matrix<cuDoubleComplex, NUM>& mat1, const Matrix<cuDoubleComplex, NUM>& mat2);
template<typename T, int NUM> Matrix<typename std::enable_if<is_complex_type<T>::value, T>::type, NUM>
    operator/(const Matrix<T, NUM>& mat1, const Matrix<typename to_basic<T>::type, NUM>& mat2);

//U is cuComplex/cuDoubleComplex. V is float/double.
inline Matrix<cuComplex,2> operator^(const Matrix<cuComplex,2>& mat1,const Matrix<float,2>& mat2);//2d*2d
inline Matrix<cuComplex, 2> operator^(const Matrix<float, 2>& mat1, const Matrix<cuComplex, 2>& mat2);//2d*2d
inline Matrix<cuComplex, -1> operator^(const Matrix<cuComplex, 2>& mat1, const Matrix<float, -1>& mat2);//2d*1d
inline Matrix<cuComplex, -1> operator^(const Matrix<float, 2>& mat1, const Matrix<cuComplex, -1>& mat2);//2d*1d
inline Matrix<cuComplex, 1> operator^(const Matrix<cuComplex, 1>& mat1, const Matrix<float, 2>& mat2);//1d*2d
inline Matrix<cuComplex, 1> operator^(const Matrix<float, 1>& mat1, const Matrix<cuComplex, 2>& mat2);//1d*2d
inline Matrix<cuComplex, 1> operator^(const Matrix<cuComplex, 1>& mat1, const Matrix<float, -1>& mat2);//1d dot product
inline Matrix<cuComplex, 1> operator^(const Matrix<float, 1>& mat1, const Matrix<cuComplex, -1>& mat2);//1d dot product
inline Matrix<cuComplex, 2> operator^(const Matrix<cuComplex, -1>& mat1, const Matrix<float, 1>& mat2);//1d out product
inline Matrix<cuComplex, 2> operator^(const Matrix<float, -1>& mat1, const Matrix<cuComplex, 1>& mat2);//1d out product

/*NOT IMPLEMENT*/
/*NOT IMPLEMENT*/
/*NOT IMPLEMENT*/
/*NOT IMPLEMENT*/
inline Matrix<cuDoubleComplex, 2> operator^(const Matrix<cuDoubleComplex, 2>& mat1, const Matrix<double, 2>& mat2);//2d*2d
inline Matrix<cuDoubleComplex, 2> operator^(const Matrix<double, 2>& mat1, const Matrix<cuDoubleComplex, 2>& mat2);//2d*2d
inline Matrix<cuDoubleComplex, -1> operator^(const Matrix<cuDoubleComplex, 2>& mat1, const Matrix<double, -1>& mat2);//2d*1d
inline Matrix<cuDoubleComplex, -1> operator^(const Matrix<double, 2>& mat1, const Matrix<cuDoubleComplex, -1>& mat2);//2d*1d
inline Matrix<cuDoubleComplex, 1> operator^(const Matrix<cuDoubleComplex, 1>& mat1, const Matrix<double, 2>& mat2);//1d*2d
inline Matrix<cuDoubleComplex, 1> operator^(const Matrix<double, 1>& mat1, const Matrix<cuDoubleComplex, 2>& mat2);//1d*2d
inline Matrix<cuDoubleComplex, 1> operator^(const Matrix<cuDoubleComplex, 1>& mat1, const Matrix<double, -1>& mat2);//1d dot product
inline Matrix<cuDoubleComplex, 1> operator^(const Matrix<double, 1>& mat1, const Matrix<cuDoubleComplex, -1>& mat2);//1d dot product
inline Matrix<cuDoubleComplex, 2> operator^(const Matrix<cuDoubleComplex, -1>& mat1, const Matrix<double, 1>& mat2);//1d out product
inline Matrix<cuDoubleComplex, 2> operator^(const Matrix<double, -1>& mat1, const Matrix<cuDoubleComplex, 1>& mat2);//1d out product
/*NOT IMPLEMENT*/
/*NOT IMPLEMENT*/
/*NOT IMPLEMENT*/
/*NOT IMPLEMENT*/

#include"matrix.inl"
#include"matrix_complex.inl"