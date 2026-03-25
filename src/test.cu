#include<openmatlab>

using namespace oml;

//了解复数的基本接口
void test_complex()
{
    //cucomplex
    cuComplex a; a.x = 1; a.y = 1;
    cuComplex b = make_cuFloatComplex(-1, 1);
    cuComplex r1 = cuCmulf(a, b);//乘法
    std::cout << r1.x << " " << r1.y << std::endl;
    r1 = cuCdivf(a, b);//除法
    std::cout << r1.x << " " << r1.y << std::endl;
    r1 = cuCaddf(a, b);//加法
    std::cout << r1.x << " " << r1.y << std::endl;
    r1 = cuCsubf(a, b);//减法
    std::cout << r1.x << " " << r1.y << std::endl;
    float r2 = cuCabsf(a);//复振幅
    std::cout << r2 << std::endl;

    //cudouble
    cuDoubleComplex c = make_cuDoubleComplex(1, 1);
    cuDoubleComplex d = make_cuDoubleComplex(-1, 1);
    cuDoubleComplex r3 = cuCmul(c, d);//乘法
    std::cout << r3.x << " " << r3.y << std::endl;
    r3 = cuCdiv(c, d);//除法
    std::cout << r3.x << " " << r3.y << std::endl;
    r3 = cuCadd(c, d);//加法
    std::cout << r3.x << " " << r3.y << std::endl;
    r3 = cuCsub(c, d);//减法
    std::cout << r3.x << " " << r3.y << std::endl;
    float r4 = cuCabs(c);//复振幅
    std::cout << r4 << std::endl;

    //类型转化
    r1 = cuComplexDoubleToFloat(cuCsub(c,d));
    r3= cuComplexFloatToDouble(cuCsubf(a,b));
}

//测试单精度复数的乘法
void test_cuComplex()
{
    cuComplex data1[4];//matrix
    for(int i=0;i<4;i++)
    {
        data1[i]=make_cuComplex(i,-i);
    }
    Matrix<cuComplex,2> mat1(data1,2,2,false);

    float data2[4]={3,2,1,0};
    Matrix<float,2> mat2(data2, 2, 2); mat2.to("gpu");

    cuComplex data3[2];//vector
    for (int i = 0; i < 2; i++)
    {
        data3[i] = make_cuComplex(i, -i);
    }
    Matrix<cuComplex,-1> mat3(data3,2,false); mat3.to("gpu");

    float data4[4] = { 3,2 };
    Matrix<float, 1> mat4(data4, 2); mat4.to("gpu");
    
    //multiply item by item
    mat1.to("gpu");
    Matrix<cuComplex,2> result=mat1*mat1;
    result.to("cpu");
    std::cout<<"cuComplex multiply item by item"<<std::endl;
    std::cout<<result<<std::endl;

     result=mat1^mat1;
     result.to("cpu");
     std::cout<<"cuComplex matrix multiply "<<std::endl;
     std::cout<<result<<std::endl;

     result=mat1^mat2;
     result.to("cpu");
     std::cout<<"cuComplex and float matrix multiply "<<std::endl;
     std::cout<<result<<std::endl;

     result=mat2^mat1;
     result.to("cpu");
     std::cout<<"float and cuComplex matrix multiply "<<std::endl;
     std::cout<<result<<std::endl;

     //matrix-vector multiplication
     Matrix<cuComplex,-1>result2 = mat1^mat3;
     result2.to("cpu");
     std::cout << "cuComplex and cuComplex matrix-vector multiply " << std::endl;
     std::cout << result2 << std::endl;

     result2 = mat2^mat3;
     result2.to("cpu");
     std::cout << "float and cuComplex matrix-vector multiply " << std::endl;
     std::cout << result2 << std::endl;

     //1d dot product
     Matrix<cuComplex, 1>result3 = mat3.t()^mat3;
     result3.to("cpu");
     std::cout << "cuComplex dot multiply " << std::endl;
     std::cout << result3 << std::endl;

     result3 = mat4 ^ mat3;
     result3.to("cpu");
     std::cout << "float and cuComplex dot multiply " << std::endl;
     std::cout << result3 << std::endl;

     //1d*2d 
     result3 = mat4^mat1;
     result3.to("cpu");
     std::cout << "float multiply cuComplex,1d*2d " << std::endl;
     std::cout << result3 << std::endl;

    // real
     Matrix<float,2> result10 = real(mat1); result10.to("cpu");
     std::cout<<"real"<<std::endl;
     std::cout<< result10 <<std::endl;

     result10 =imag(mat1); result10.to("cpu");
     std::cout<<"image"<<std::endl;
     std::cout<< result10 <<std::endl;

     result10 =abs(mat1); result10.to("cpu");
    
     std::cout<<"abs"<<std::endl;
     std::cout<< result10 <<std::endl;

     // complex and scalar
     //复数运算
     /*Matrix<cuComplex, 2> result11 = mat1 + 2;
     result11.to("cpu");
     std::cout << "complex adds scalar: " << result11 << std::endl;*/
}

// //测试双精度浮点的乘法
// void test_cuDoubleComplex()
// {
//     typedef cuDoubleComplex data_t;
//     typedef double data_t2;
//     data_t data1[4];//matrix
//     for(int i=0;i<4;i++)
//     {
//         data1[i]=make_cuDoubleComplex(i,-i);
//     }
//     Matrix<data_t> mat1(data1,2,2);

//     data_t2 data2[4]={3,2,1,0};
//     Matrix<data_t2> mat2(data2, 2, 2); mat2.to("gpu");

//     data_t data3[2];//vector
//     for (int i = 0; i < 2; i++)
//     {
//         data3[i] = make_cuDoubleComplex(i, -i);
//     }
//     Matrix<data_t> mat3(data3, 2,false); mat3.to("gpu");
    
//     //multiply item by item
//     mat1.to("gpu");
//     Matrix<data_t> result=mat1*mat1;
//     result.to("cpu");
//     std::cout<<"cuDoubleComplex multiply item by item"<<std::endl;
//     std::cout<<result<<std::endl;

//     result=multi(mat1,mat1);
//     result.to("cpu");
//     std::cout<<"cuDoubleComplex matrix multiply "<<std::endl;
//     std::cout<<result<<std::endl;

//     result=multi(mat1,mat2);
//     result.to("cpu");
//     std::cout<<"cuDoubleComplex and double matrix multiply "<<std::endl;
//     std::cout<<result<<std::endl;

//     result=multi(mat2,mat1);
//     result.to("cpu");
//     std::cout<<"double and cuDoubleComplex matrix multiply "<<std::endl;
//     std::cout<<result<<std::endl;

//     //matrix-vector multiplication
//     result = multi(mat1, mat3);
//     result.to("cpu");
//     std::cout << "cuDoubleComplex and cuDoubleComplex matrix-vector multiply " << std::endl;
//     std::cout << result << std::endl;

//     result = multi(mat2, mat3);
//     result.to("cpu");
//     std::cout << "double and cuDoubleComplex matrix-vector multiply " << std::endl;
//     std::cout << result << std::endl;

//     result = multi(mat3, mat3);
//     result.to("cpu");
//     std::cout << "cuDoubleComplex dot multiply " << std::endl;
//     std::cout << result << std::endl;

//     //abs
//     Matrix<data_t2> result2 = real(mat1); result2.to("cpu");
//     std::cout<<"real"<<std::endl;
//     std::cout<<result2<<std::endl;

//     result2=imag(mat1); result2.to("cpu");
//     std::cout<<"image"<<std::endl;
//     std::cout<<result2<<std::endl;

//     result2=abs(mat1); result2.to("cpu");
    
//     std::cout<<"abs"<<std::endl;
//     std::cout<<result2<<std::endl;
// }

//测试version1的基本乘法
void test_version1()
{
const int N=2;
    //3*2 base
    float data3[3][2]={1,2,3,4,5,6};
    Base<float> base3((float*)data3,3,2,false);
    base3.to("gpu");
    
    //2*2 base
    float data2[N][N]={0,1,2,3};
    Base<float> base2((float*)data2,N,N,false);
    std::cout<<base2[3]<<std::endl;

    //2*1base
    float data1[N] = { 0,1 };
    Base<float> base1((float*)data1, N,false);
    base1 = 0;
    base1[1] = 1;
    std::cout << base1 << std::endl;

    //3*2矩阵
    Matrix<float,2> mat3((float*)data3, 3, 2, false);
    mat3.to("gpu");

    //2*2矩阵
    Matrix<float, 2> mat2((float*)data2, N, N, false);
    std::cout << mat2[3] << std::endl;
    mat2.to("gpu");

    //1*2向量
    Matrix<float, 1> mat1((float*)data1, N, false);
    mat1 = 0;
    mat1[1] = 1;
    mat1.to("gpu");

    //2*1向量
    Matrix<float, -1> mat0((float*)data1, N, false);
    mat0.to("gpu");

    //1d*2d
    Matrix<float,1> result1 = mat1^mat2;
    result1.to("cpu");
    std::cout << "1d*2d" << std::endl;
    std::cout << result1 << std::endl;

    //2d*2d
    Matrix<float,2> result2 = mat3^mat2;
    result2.to("cpu");
    std::cout << "2d*2d" << std::endl;
    std::cout << result2 << std::endl;

    //1d dot product
    Matrix<float,1> result3 = mat1^mat0;
    result3.to("cpu");
    std::cout << "1d*1d" << std::endl;
    std::cout << result3 << std::endl;

    //2d*1d
    Matrix<float,-1> result4 = mat2^mat0;
    result4.to("cpu");
    std::cout << "1d*2d" << std::endl;
    std::cout << result4 << std::endl;

    //1d out product
    Matrix<float,2> result5 = mat0^mat1;
    result5.to("cpu");
    std::cout << "1d out product" << std::endl;
    std::cout << result5 << std::endl;

    //multiple by item
    result3=mat1*mat1;
    result3.to("cpu");
    std::cout << "multiple by item" << std::endl;
    std::cout << result3 << std::endl;

    //matrix* scalar
    auto result6 = mat3*2;
    result6.to("cpu");
    std::cout << "matrix* scalar" << std::endl;
    std::cout << result6 << std::endl;

    //transpose
    float data5[24];//4*3*2
    for (int i = 0; i <24;i++) { 
        data5[i]= i; 
    }
    Matrix<float,2> mat4((float*)data5,4,6,false);
    mat4.to("gpu");
    Matrix<float,2> result7= transpose(mat4, { 1,0 });
    result7.to("cpu");
    std::cout << "permute/transpose" << std::endl;
    std::cout << result7 << std::endl;
    auto s = result7.size();
    std::cout << s[0] <<" "<<s[1]<< std::endl;
}

 //测试一维fft
 void test_1dfft()
 {
     std::cout << "test 1d float fft" << std::endl;
     const int LENGTH=10000;
     const float pi=3.14157;
     float Data[LENGTH];
     float fs = 1000000.000;//sampling frequency
     float f0 = 200000.00;// signal frequency

     for (int i = 0; i < LENGTH; i++)
     {
         Data[i] = cos(2 * pi * f0 * i / fs);//signal generate
     }
     //1e6的采样频率，采样间隔是1e-6；所以频域一格应该表示1/delta_t/N=100;所以在2000位置出现的峰就是f0
     //但显然结果也是对称的，只有前5000个采样有价值

     cufftComplex* CompData = (cufftComplex*)malloc(LENGTH * sizeof(cufftComplex));//allocate memory for the data in host
    
     //generate data
     #pragma omp parallel for
     for (int i = 0; i < LENGTH; i++)
     {
         CompData[i].x = Data[i];
         CompData[i].y = 0;
     }

     Matrix<cuComplex,1> data(CompData,LENGTH,false);
     data.to("gpu");

     Matrix<cuComplex,1> result=fft(data);
     Matrix<float,1> abs_result=abs(result);
     abs_result.to("cpu");
     //std::cout<<abs_result<<std::endl;
 }

 void test_1dfft2()
 {
     std::cout << "test 1d double fft" << std::endl;

     typedef double data_t;
     typedef cufftDoubleComplex complex_t;

     const int LENGTH = 10000;
     const data_t pi = 3.14157;
     data_t Data[LENGTH];
     data_t fs = 1000000.000;//sampling frequency
     data_t f0 = 200000.00;// signal frequency

     for (int i = 0; i < LENGTH; i++)
     {
         Data[i] = cos(2 * pi * f0 * i / fs);//signal generate
     }
     //1e6的采样频率，采样间隔是1e-6；所以频域一格应该表示1/delta_t/N=100;所以在2000位置出现的峰就是f0
     //但显然结果也是对称的，只有前5000个采样有价值

     complex_t* CompData = (complex_t*)malloc(LENGTH * sizeof(complex_t));//allocate memory for the data in host

     //gemerate data
 #pragma omp parallel for
     for (int i = 0; i < LENGTH; i++)
     {
         CompData[i].x = Data[i];
         CompData[i].y = 0;
     }

     Matrix<complex_t,1> data(CompData, LENGTH, false);
     data.to("gpu");

     Matrix<complex_t,1> result = fft(data);
     Matrix<data_t,1> abs_result = abs(result);
     abs_result.to("cpu");
     //std::cout<<abs_result<<std::endl;
 }

void test_slice()
{
    //用标量赋值
    double data1[2][2][2] = { 1,2,3,4,5,6,7,8 };
    Matrix<double,3> mat1((double*)data1, 2, 2, 2, false);
    mat1.to("gpu");
    mat1(0, span(0, 1), 0) = 1;
    mat1.to("cpu");
    std::cout << mat1 << std::endl;//1,2,1,4,5,6,7,8

    SubMatrix<double,1> submat1(mat1.base,1,span(0,1),0);
    std::cout<<submat1(0)<<" " << submat1[1] << std::endl;//访存,输出"5 7"
    submat1 = 0;//常数赋值
    std::cout << mat1 << std::endl;//1,2,1,4,0,6,0,8

    //直接用子矩阵赋值
    float data3[3][2] = { 1,2,3,4,5,6 };
    Matrix<float,2> mat3((float*)data3, 3, 2, false);
    mat3.to("gpu");
    mat3(span(0, 1), 1)=mat3(1, span(0, 1));
    mat3.to("cpu");
    std::cout << mat3 << std::endl;//1,3,3,4,5,6

    //Matrix生成submatrix，然后对submatrix赋值进而影响matrix的数值，这样很容易被自己误导，最好不要这样做
    float data4[3][2][2] = { 1,2,3,4,5,6,7,8,9,10,11,12 };
    Matrix<float,3> mat4((float*)data4, 3, 2, 2, false);
    SubMatrix<float,-1> submat2 = mat4(span(0, 1), 1, 0);
    std::cout << submat2 << std::endl;//3 7
    submat2 = mat4(1, 1, span(0, 1));
    std::cout << submat2 << std::endl;//7 8 
    std::cout << mat4 << std::endl;//1,2,7,4,5,6,8,8,9,10,11,12

    //submatrix对matrix赋值
    mat3.to("gpu");
    SubMatrix<float,1> temp = mat3(2, span(0, 1));
    Matrix<float,1> mat5 = temp;
    mat5.to("cpu");
    std::cout << mat5 << std::endl;//5,6

     /*逐项运算*/
     //子矩阵和子矩阵
     Matrix<float,1> result1=mat3(1, span(0, 1))+ mat3(2, span(0, 1));//mat is 3*2
     result1.to("cpu");
     std::cout << result1 << std::endl;//8,10
     //子矩阵和标量
     Matrix<float,1> result2 = mat3(1, span(0, 1))+1;
     result2.to("cpu");
     std::cout << result2 << std::endl;//4,5
     ////子矩阵和矩阵
     Matrix<float,2> result3 = mat3 * mat3(ALL,ALL);
     result3.to("cpu");
     std::cout << result3 << std::endl;//1,9,9,16,25,36

     //子矩阵和矩阵乘法
     Matrix<float,2> result4 = mat3 ^ (Matrix<float, 2>)mat3(span(0, 1), ALL);//此处发生类型转换，因而可以调用这个multi函数
     result4.to("cpu");
     std::cout << result4 << std::endl;//10,15,15,25,23,39
}

void test_util()
{
    //使用二维转置
    double data1[24];//4*3*2
    for (int i = 0; i < 24; i++) {
        data1[i] = i;
    }
    Matrix<double,2> mat1((double*)data1, 4, 6, false);
    mat1.to("gpu");
    Matrix<double,2> result1 = mat1.t();
    std::cout << "2d transpose" << std::endl;
    result1.to("cpu");
    std::cout << result1 << std::endl;//0,6,12,18,1,7,13,19,2,8,14,20,3,9,15,21,4,10,16,22,5,11,17,23

    //reshape
    Matrix<double,2> result2=(Matrix<double, 2>)reshape(mat1,{12,2});//这里必须使用强制类型转换将Base转成Matrix
    result2.to("cpu");
    std::cout << "reshape" << std::endl;
    std::cout << result2(5,1) << std::endl;//11

    //identity
    Matrix<double,2> I=identity<double>(3,false);
    std::cout <<I<< std::endl;

    //repmat
    double data2[8];//2*2*2
    for (int i = 0; i < 8; i++) {
        data2[i] = i;
    }
    Matrix<double,3> mat2((double*)data2,2,2,2,false);
    mat2.to("gpu");
    Matrix<double,3> result3=repmat(mat2,{2,2,2});
    result3.to("cpu");
    std::cout <<result3<< std::endl;

    double data3[8];//2*2
    for (int i = 0; i < 4; i++) {
        data3[i] = i+1;
    }
    Matrix<double, 2> mat3((double*)data3, 2, 2, false);
    mat3.to("gpu");
    Matrix<double, 2> result4 = repmat(mat3, { 2,2 });
    result4.to("cpu");
    std::cout << result4 << std::endl;//1,2,1,2,3,4,3,4,1,2,1,2,3,4,3,4

    //ndgrid
    double grid1[2] = { 0,1 }; double grid2[2] = {2,3}; double grid3[2] = {4,5};
    Matrix<double, 1> gridmat1(grid1, 2, false);
    Matrix<double, 1> gridmat2(grid2, 2, false);
    Matrix<double, 1> gridmat3(grid3, 2, false);
    gridmat1.to("gpu"); gridmat2.to("gpu"); gridmat3.to("gpu");
    auto [nx, ny, nz] = ndgrid(gridmat1, gridmat2, gridmat3);
    nx.to("cpu"); ny.to("cpu"); nz.to("cpu");
    std::cout << nx << std::endl;//0,0,0,0,1,1,1,1
    std::cout << ny << std::endl;//2,2,3,3,2,2,3,3
    std::cout << nz << std::endl;//4,5,4,5,4,5,4,5

    //sum and norm
    Matrix<double,1> mat4((double*)data2,8,false,true); //[0,1,2,3,4,5,6,7]
    mat4.to("gpu");
    double s=sum<double>(mat4);
    std::cout << "sum:"<<s << std::endl;//28
    s=norm(mat4);
    std::cout << "norm:"<<s << std::endl;//11.8322

    //max
    auto [s2,index1]=max(mat4,true);//return the maximum and its index
    std::cout << "max:"<<s2<<",index:"<<index1 << std::endl;  //7,7

    Matrix<double,2> result5=max(mat1,2);//2d-max, mat1 is 4*6
    result5.to("cpu");
    std::cout << "max:"<<result5<< std::endl;//5,11,17,23

    Matrix<double, 3> result6 = min(mat2, 2);//3d-min, mat2 is 2*2*2
    result6.to("cpu");
    std::cout << "max:" << result6 << std::endl;//0,1,4,5

    //circleshift
    double data4[6] = {0,1,2,3,4,5};
    Matrix<double, 2> mat5(data4, 2, 3, false);
    mat5.to("gpu");
    Matrix<double, 2> result7=circleshift(mat5, { 1,2 });
    result7.to("cpu");
    std::cout <<"circleshift: "<< result7 << std::endl;//4,5,3,1,2,0
}
