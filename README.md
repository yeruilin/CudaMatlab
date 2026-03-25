# 基于GPU的通用计算库CudaMatlab

叶瑞麟 2022.11.23

windows安装方法：xmake project -a x64 -k vsxmake ./build

linux安装方法：xmake

已测试版本：Visual Studio 2017,  Cuda 11.8,  C++17

## 读取mat文件

因为三维数组并不好存取，所以我们还是用matlab自带的mat文件，因而必须要有一个mat文件读写器。

可以参照：[C++读写Mat文件](https://zhuanlan.zhihu.com/p/23334508)

但是直接这么写依然找不到libmat.dll，还需要把D:\Program Files\MATLAB\R2019b\bin\win64添加到环境变量中

有一个地方**要特别小心**，对于3维mat数据，比如说rect_data(64,64,2048)的测量结果，用C语言的指针ptr[0-99]访问的是rect_data(:,:,1)。因此用C数组的角度来看，读取到的是(2048,64,64)的数组，时间维度本身就排在第一维。

## 基本架构

分析LCT需要用到的数据结构和可能要用的操作，然后便于后续的包装，以及如何传输数据可以达到最快的计算效果。

首先需要定义矩阵的类型，因为其中出现的所有数据都是三维和二维矩阵。要可以完成一下的任务：（version1）

* 输入指针和数据，并控制在CPU还有GPU中的位置，自动实现数据传输
* 支持泛型，包括double,float等
* 将一维、二维、三维统一起来，用维度D规定矩阵维度
* 打印数据内容，方便检查是否正确
* 可以返回指针直接操控里面的数据进行访存,也可以调用接口进行访存
* 能够实现矩阵逐元素相乘、矩阵和标量相乘这些基本矩阵操作
* 能够生成零矩阵、一矩阵、单位阵
* 能够实现矩阵切片和reshape来改变形状，permute调整轴的顺序

然后就需要解决复数和傅里叶变换的问题：（version1.1）

* 解决复数的支持，也就是支持cuComplex类型和cuDoubleComplex类型，并支持float矩阵和double矩阵类型转换到对应的复数
* 定义获取实部、虚部、振幅的接口
* 支持复数和其他基础类型数据类型逐项相乘（前后都支持）、逐项相除，但不需要加减法
* 支持cufft傅里叶变换

接下来就要解决子矩阵访问的问题了，也就是切片和赋值（version1.2）

* 返回子矩阵，并可以作为左值被引用、赋值，也就是引用相同的内存
* 接受不同类型的转化、也就是等于赋值的对象可能是初始化列表、其他列向量等等

### version1

version1在2022.11.27已经实现并通过了测试，下面是其中涉及到的一些困难部分。

（1）cublas矩阵乘法

因为cublas中按照列优先来解释数组，而我们在C语言中报错的是行优先。也就是我们输入的A和B会被当作$A^T,B^T$，更直观来说，就是$[0,1,2;3,4,5]$这样一个$2\times 3$的矩阵会被看做$[0,3;1,4;3,5]$这样一个$3\times2$的矩阵。如果直接调用API，形状会出现问题。比如下面的单精度浮点乘法接口：

```
CUBLASAPI cublasStatus_t CUBLASWINAPI cublasSgemm_v2//单精度浮点矩阵乘法
(
cublasHandle_t handle,
cublasOperation_t transa, cublasOperation_t transb,
int m, int n, int k,//m为第一个矩阵的行数，n为第二个矩阵的列数，k为第一个矩阵的列数，因此输入为m*k和k*n的矩阵，输出m*n的矩阵
const float *alpha,
const float *A, int lda,//第一个矩阵，第一个矩阵的行数
const float *B, int ldb,//第二个矩阵，第二个矩阵的行数
const float *beta,
float *C, int ldc//第三个矩阵，第三个矩阵的行数
);
```

为了解决这个问题，我们要实现$M*N和N*K$的A，B两个矩阵乘法，可以利用$AB=(B^T A^T)^T$，按照行的方式输入，再把cublasSgemm中的第一个矩阵设置为$B^T$，第二个设置为$A^T$，然后得到的结果按照行的方式解释，就是正确的结果。于是我的代码中这样写：

```
cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,K,M,N,&alpha, mat2.get_ptr(), K, mat1.get_ptr(),N,&beta,cuda_C,K);
```

参考材料：[有关CUBLAS中的矩阵乘法函数](https://copyfuture.com/blogs-details/20210527005530896x)

（2）模板类中的友元函数

重载运算符的时候会遇到两种情况，第一种就是模板和模板类的T一样，比如<<运算符；第二种是多个模板，比如乘法。

首先，不管哪种情况，都需要在模板类之前声明这些方法，也要声明模板类，否则会报错。

对于第一种情况，在模板类之前声明： `template<typename T> std::ostream& operator<<(std::ostream& out, Matrix<T>& mat);`在模板类中声明这样一个友元函数 `friend std::ostream& operator<< <>(std::ostream& out, Matrix<T>& mat);`一定不要忘记<<之后的<>，这说明它是模板函数。在这种情况下，也不需要使用 `template<typename T>`。

对于第二种情况，在模板类之前声明，`template<typename U,typename V> Matrix<U> operator* (Matrix<U>& mat1,V scalar);`然后在函数当中声明友元函数： `template<typename U,typename V> friend Matrix<U> operator* <>(Matrix<U>& mat1,V scalar);`或者直接声明 `template<typename U,typename V> Matrix<U> operator* (Matrix<U>& mat1,V scalar);`

这两种情况的区别是，第一种的函数模板T和类的模板是一样的；第二种的函数模板和类模板无关，U和V可以随便取值。

参考资料：[模板类的友元模板函数](https://blog.csdn.net/origin_lee/article/details/39210365)

（3）维度调整是一个不容易的事情，参考[Permute/Transpose性能优化之CUDA篇](https://zhuanlan.zhihu.com/p/582664676),代码在[SampleCode/transpose.h](https://github.com/462630221/SampleCode/blob/main/Cuda/Transpose/transpose.h)

虽然经过我的修改，v3版本可以跑了，但是运行结果有问题；这可能和__build_crz这个GCC特有的内建函数执行不对有关。因此我最后在代码中使用了v1的代码。

v1的思路是这样的：以三维张量为例，[4,3,2]的matrix排列着1-24这24个元素，总共有三个axis，每个索引加一在内存中变化的步长分别为[6,2,1]，这就是代码中的strides_in。如果换轴方式为perms=[2,0,1]，则矩阵形状变成了[2,4,3]，每个索引加一在内存中变化的步长分别为[12,3,1]，这就是代码中的strides_out。对于输出矩阵中的每个位置offset_out，找到原始矩阵中它的位置offset_in，进行赋值。比如这里17，它在转置前索引为[2,2,1]，因此换轴之后索引变成[1,2,2]，在新的矩阵中索引就是$1*12+2*3+2*1=20$。其他位置大致也是这样。

```C++
template <int UNROLL, int BLOCK_SIZE, typename T>
__global__ void transpose_kernel_v0(const T* data_in, T* data_out, uint32_t* perms, uint32_t* strides_in, uint32_t* strides_out,
        const int NUM_AXES, const size_t all_cnt) {
        #pragma unroll
        for (int idx = 0; idx < UNROLL; ++idx) {
            const uint32_t offset_out = blockIdx.x * BLOCK_SIZE + threadIdx.x +
                idx * gridDim.x * BLOCK_SIZE;
            if (offset_out >= all_cnt) return;

            uint32_t offset_tmp = offset_out;
            uint32_t offset_in = 0;
            #pragma unroll
            for (int i = 0; i < NUM_AXES; ++i) {
                offset_in += (offset_tmp / strides_out[i]) * strides_in[perms[i]];
                offset_tmp %= strides_out[i];
            }
            data_out[offset_out] = data_in[offset_in];
        }
    }
```

v3代码的逻辑是这样的：大量的整数除法占据了主要是时间，因此自己写了一个快速整数除法的结构体，用meta-programming的方法作为模板传输到GPU执行。此外，关于循环展开#pragma unroll,可以优化循环性能，参考：[CUDA——性能优化之循环展开](https://blog.csdn.net/weixin_44444450/article/details/104469278)

其实矩阵转置有性能更好的做法，就是用shared memory，version1并没有这么做，之后可以尝试。

（4）其他没有解决的问题：

* 如何确保用CPU的指针初始化CPU上的Matrix，用GPU初始化GPU上的，而不会搞错
* 目前拷贝数据都只考虑了单GPU，如果要多个GPU怎么办（cublasScopy可以尝试一下，但是只能用于float和double）
* 能够是否常量内存、纹理内存和流去优化

### version1.1

（1）cuda的复数类型

CUDA中的复数类型有两个，cuComplex和cuDoubleComplex，分别是单精度和双精度；在cufft中，也被叫做cufftComplex和cufftDoubleComplex，其实都是同样的类型。而cufftComplex本质上就是两个浮点数按照8个bytes对齐放置在一起 `__cuda_builtin_vector_align8(float2, float x; float y;)`第一个数是实部，第二个数是虚部。make_cuFloatComplex用两个浮点数产生一个cuComplex，.x返回实部，.y返回虚部。

（2）cufft的代码主要参考了：[CUDA学习笔记3：CUFFT案例](https://www.cnblogs.com/aiguona/p/9479881.html)，这一部分其实并没有特别困难。

（3）实现全GPU操作：也就是所有的运算和矩阵定义都默认在GPU上，包括Matrix的生成。这样就可以只传数据，然后在GPU完成所有计算。identity,zeros.ones三个已有的操作需要改成GPU上实现，之后所有的访问等都是在GPU上实现。

（4）增加初始化列表的构造函数：使用std::initializer_list，参照[C++中的std::initializer_list详解](https://blog.csdn.net/weixin_38339025/article/details/89138714)

（5）将接口修改成const的形参，并提供const的成员函数。这是过去一个很不好的陋习，不习惯声明成const的形参，必须要改掉

（6）**用可变参数实现ndgrid**：[C++可变参数详解](https://zhuanlan.zhihu.com/p/369181555)

（7）最近一批代码形状都错了

### version1.2

要实现切片和子矩阵访存，是一个比较困难的问题。这里的接口设计可以参考[Armadillo](https://arma.sourceforge.net/docs.html)这个库，和matlab的接口对照参照链接：[Armadillo与matlab矩阵运算对照](https://blog.csdn.net/qq_42968061/article/details/116712908)。我们在实现的时候也很大程度参考它的代码，但因为鲁棒性和封装性要求没有那么高，可以对其进行简化。

| Matlab/Octave                             | Armadillo                                                                          |
| ----------------------------------------- | ---------------------------------------------------------------------------------- |
| A(1, 1)                                   | A(0, 0)                                                                            |
| A(k, k)                                   | A(k-1, k-1)                                                                        |
| size(A,1)                                 | A.n_rows                                                                           |
| size(A,2)                                 | A.n_cols                                                                           |
| size(Q,3)                                 | Q.n_slices                                                                         |
| numel(A)                                  | A.n_elem                                                                           |
| A(:, k)                                   | A.col(k)                                                                           |
| A(k, :)                                   | A.row(k)                                                                           |
| A(:, p:q)                                 | A.cols(p, q)                                                                       |
| A(p:q, :)                                 | A.rows(p, q)                                                                       |
| A(p:q, r:s)                               | A( span(p,q), span(r,s) )                                                          |
| Q(:, :, k)                                | Q.slice(k)                                                                         |
| Q(:, :, t:u)                              | Q.slices(t, u)                                                                     |
| Q(p:q, r:s, t:u)                          | Q( span(p,q), span(r,s), span(t,u) )                                               |
| A'                                        | A.t() or trans(A)                                                                  |
| A = zeros(size(A))                        | A.zeros()                                                                          |
| A = ones(size(A))                         | A.ones()                                                                           |
| A = zeros(k)                              | A = zeros `<mat>`(k,k)                                                           |
| A = ones(k)                               | A = ones `<mat>`(k,k)                                                            |
| C = complex(A,B)                          | cx_mat C = cx_mat(A,B)                                                             |
| A .* B                                    | A % B                                                                              |
| A ./ B                                    | A / B                                                                              |
| A \ B                                     | solve(A,B)                                                                         |
| A = A + 1;                                | A++                                                                                |
| A = A - 1;                                | A--                                                                                |
| A = [ 1 2; 3 4; ]                         | A = { { 1, 2 }, { 3, 4 } };                                                        |
| X = A(:)                                  | X = vectorise(A)                                                                   |
| X = [ A B ]                               | X = join_horiz(A,B)                                                                |
| X = [ A; B ]                              | X = join_vert(A,B)                                                                 |
| A                                         | cout << A << endl; or A.print("A =");                                              |
| save ‑ascii 'A.txt' A                    | A.save("A.txt", raw_ascii);                                                        |
| load ‑ascii 'A.txt'                      | A.load("A.txt", raw_ascii);                                                        |
| A = randn(2,3);B = randn(4,5);F = { A; B} | mat A = randn(2,3);mat B = randn(4,5);field `<mat>` F(2,1);F(0,0) =A;F(1,0) = B; |

Armadillo的源代码中，将二维矩阵和三维矩阵分开，对于二维矩阵设计了一个Subview `<T>`类，对于三维矩阵设计了一个Subview_Cube `<T>`类。这些类都只能引用已有的指针，不能产生或者释放这些指针；同时需要定义iterator来访问子矩阵的元素；同时需要重载大量的赋值构造函数。对于二维矩阵，用.col和.row访问行和列，也可以用于切片。而三维矩阵用slices进行切片。span就是个简单的双整数struct。

具体分析二维情况的subview这个类，首先它有两个子类，subview_col和subview_row分别处理一行和一列的情况。两个内部类，iterator和const iterator，可以用subview::iterator进行访问（subview_bones.hpp）。**内部保存一个矩阵对象的引用，而不是保存一个指针**。对于三维情况，如果是单参数的切片则返回matrix（因为可以连续访存）、其他情况则返回subview_cube这个类的对象。它的结构和subview几乎是一样的。

在调研了Armadillo的基础上，我们很容易定义自己的SubMatrix类。

* 和Matrix不同，它没有自己的指针，只能寄生在一个已有的matrix上，因此内部需要包括一个对寄生Matrix的引用，这样才能操作它的内存（**并定义为友元类**）。
* 和Matrix一样，同时兼容一维二维和三维，这样操作起来比较方便。定义ALL(span(-1,-1))这个宏和span一起进行()的切片。而不是定义cols,rows等接口。这样最可以和matlab语法保持一致，而且编写起来也比较方便。比如mat(ALL,span(1,2));mat(3,ALL,ALL);这样需要我们定义很多的接口，但是实现起来还是一样，最后都用operator()(span,span)这样的接口来统一处理，写起来会方便很多。
* Submatrix必须和Matrix实现一样的接口，加减乘除（和matrix还有submatrix）、矩阵乘法。但实际上，这只需要**为Matrix增加隐式类型转换**，即 ` Matrix(Submatrix&)`的构造函数，这样Submatrix可以调用为Matrix设计的加减乘除、切片、transpose等函数并返回新的Matrix了。SubMatrix只需要实现切片、赋值构造函数（给matrix或者submatrix）就行了。不过，除了submatrix的矩阵乘法拷贝到连续内存上效率更高，submatrix的逐项运算本身每项都只拷贝一次，因此用核函数实现速度更快。

有几个地方可能是需要补充的接口：

1.matrix中复数只有乘法，没有加减除，这是因为我们暂时用不到，就没有实现。submatrix也没有实现复数运算，我们可能想用重载OP的方式来实现，可以节省很多代码量。

2.**矩阵乘法是有问题的**，因为没有考虑向量乘矩阵和向量乘向量成为矩阵的情况，只考虑了矩阵乘向量，矩阵乘矩阵、向量点积少数几种情况而已。

3.N维的matrix切片后只能是N维的submatrix，虽然处理起来方便，但是切出来的二维矩阵一列没法和一维向量乘法...所以有必要将切出来的维度和之前的维度分开。

## version2.0

2022.12.5开始开发

version2对架构进行了很大的调整。将原来

要解决这个问题，可以通过将三个维度解耦合来得到更清晰的结构。因此我想到有两种方法：

（1）定义Vec,Mat,Cube三个类作为Matrix的子类，但通过实验发现，子类无法作为父类的引用使用Matrix定义的加减乘除等友元函数，因此需要重新定义大量的接口，效果不好。

（2）将Matrix变成双重模板Matrix `<typename T,int NUM>`这样标记维度。但这样每个特化类不能得到泛化类的方法，比如Matrix `<T,2>`无法像类继承一样得到Matrix `<T,NUM>`中的其他成员函数。

每个方法都有问题，于是不难想到，把两个结合起来。内存管理交给一个Base `<T>`类和SubBase `<T>`类，来取代过去的Matrix `<T>`和SubMatrix `<T>`，然后Matrix `<T,NUM>`类定义不同大小的类，然后对Matrix `<T,NUM>`运算符。而行向量和列向量可以定义成两个类，NUM=1和-1，而不是强行表示成二维矩阵，这样效率会下降。然后将Matrix `<T,1>,`Matrix `<T,-1>,`Matrix `<T,2>`,Matrix `<T,3>`分别typedef成Row,Col,Mat,Cube,这样就可以很好地解决开发混乱的问题。

关于矩阵乘法multi，就必须要我们重载不同的情况了，比如Mat multi(Col&,Row&)是用向量生成矩阵。其他运算也是类似的。

### 子类的内存管理

因为父类做了内存管理，但不代表子类不需要做内存管理。**一旦父类Base处理好了复制构造、赋值构造、析构函数等，那么子类的构造函数、复制构造函数、赋值构造函数和析构函数都不需要去管理动态指针**。原因很简单，子类的默认复制构造函数首先必须调用父类的复制构造函数，赋值构造也是一样。因而动态指针的内存问题已经被解决了。如果我们还需要重载复制构造和赋值构造函数，首先最好自己显式调用父类的复制构造和赋值构造函数，否则容易出错。

下面说明本项目中用到的单继承、无虚基类的情况：

1.构造函数（不包括复制构造函数）。

    顺序：①直接父类；②自己
    注意：若**直接父类**还有父类，那么“直接父类的父类”会在“直接父类” 之前 构造。 可以理解为这是一个**递归**的过程，知道出现一个没有父类的类才停止。

    2.1 如果**没有显式定义**构造函数，则“合成的默认构造函数”会自动调用**直接父类**的“默认构造函数”，然后调用编译器为**自己**自动生成的“合成的默认构造函数”。
    2.2 如果**显式定义**了自己的构造函数
        2.2.1 如果**没有显式调用直接父类**的任意一个构造函数，那么和“合成的默认构造函数”一样，会先自动调用**直接父类**的 默认构造函数，然后调用**自己**的构造函数。
    2.2.2 如果**显式调用**了**直接父类**的任意一个构造函数，那么会先调用**直接父类**相应的构造函数，然后调用**自己**的构造函数。

2. 复制构造函数

   顺序：①直接父类；②自己
   注意：和构造函数一样，若直接父类还有父类，那么“直接父类的父类”会在“直接父类” 之前 构造。 可以理解为这是一个**递归**的过程，知道出现一个没有父类的类才停止。

   2.1 如果 **没有显式定义**复制构造函数，则“合成的复制构造函数”会自动调用**直接父类**的“复制构造函数”，然后调用编译器为自己自动生成的“合成的复制构造函数”（注意：不是默认构造函数）
   2.2 如果**显式定义**了自己的复制构造函数 （和构造函数类似）
   2.2.1 如果**没有显式调用**父类的任意一个构造函数，那么会先调用**直接父类**的 默认构造函数（注意：不是 复制构造函数）。
   2.2.2 如果**显式调用**了**直接父类**的任意一个构造函数，那么会先调用**直接父类**相应的构造函数。

3.赋值操作符重载

    3.1 如果**没有显式定义** ，会自动调用**直接父类**的**赋值操作符** 。（注意：不是默认构造函数）
    3.2 如果**显式定义**了，就只执行自己定义的版本，**不再**自动调用**直接父类**的赋值操作符，只执行**自己**的赋值操作符。
            注意：如有需要对父类子部分进行赋值，应该在自己编写的代码中，**显式调用**父类的赋值操作符。
4. 析构函数
    与构造函数顺序相反。首先调用子类的析构函数，再调用父类的析构函数。

相关的验证代码在test/test_template.cpp中。

## version2.1

12.5开始开发,12.6结束

很快我发现前面的思路并不行，主要原因是子矩阵的处理。这是因为SubMatrix依附于固有的内存，而固有的内存在Matrix内，以前我们的代码，三维的Matrix只能产生三维的SubMatrix，如果内存所在的Base是和Matrix绑定到一起，SubMatrix `<T,int subdim,int matdim>`需要三个量定义它的维度和内部包含矩阵的维度，但计算的时候只和subdim有关，这样是不行的。于是我们可以把Matrix和Base分开，将Base作为组件，而SubMatrix引用一个Base而不释放内存，并用strides给定每个方向的步长，使得Submatrix和内存的大小解耦合。**这是面向组件的编程**！

### 统一矩阵乘法

为了将所有类型的矩阵乘法统一起来，而不是像cuda给出的cublasDgemm等四种类型分别重载float,double,cuComplex,cuDoubleComplex，我们自然而然地想到用meta-programming的方法分析类型。std::is_same `<T,type>`可以判断类别，但是下面的语句是会报错的，

```
if (std::is_same<data_t, double>::value)
{
    cublasDgemv(handle, CUBLAS_OP_T, N, M, &alpha, mat1.get_ptr(), N, mat2.get_ptr(), 1, &beta, cuda_C, 1);
}
```

最初我很纳闷，但后面会看了C++高级编程中的泛型处理，想到即便类别不对，编译器在优化的时候会在if处同时执行两条路径，这样就有一条一定会出bug，必须加上constexpr，让编译器在编译阶段确定好这个常量数值，所以正确写法如下：

```
if constexpr(std::is_same<data_t, double>::value)
{
    cublasDgemv(handle, CUBLAS_OP_T, N, M, &alpha, mat1.get_ptr(), N, mat2.get_ptr(), 1, &beta, cuda_C, 1);
}
```

### reshape的统一实现

因为reshape不知道返回的是多少维度的结果，因此我想了很久，发现可以返回一个Base `<T>`，然后通过强制类型转换转化为Matrix。因为Base本质上和Matrix是一个东西，只不过Matrix在Base的基础上定义了一个访存方法，用一个显示构造函数可以将它们联系在一起。

其实这种情况还有很多，比如ones等，都采用这样的方法。

### 解决隐式类型转换的问题

今天下午因为给Matrix和SubMatrix `<NUM>`之间产生了构造函数，直接导致了程序大量出错。有了构造函数，很容易调用隐式构造函数来匹配泛型编程。这实际上是很危险的。尤其是我们居然写出了这样的代码：

```
template<typename T,int NUM> Matrix<T,1>::Matrix(const SubMatrix<T,NUM>& other):base(other){};
template<typename T,int NUM> Matrix<T,2>::Matrix(const SubMatrix<T,NUM>& other):base(other){};
```

之所以我这么写，是因为我觉得可以直接既然可以把任意大小的SubMatrix赋值给Matrix，那么这么构造也没有什么不行。

但实际上，这个代码可以写成赋值函数operator=，但是一定不可以是构造函数。否则我们在矩阵乘法的时候，任何一个SubMatrix都可以生成不同大小的Matrix，编译器将不知道选择哪个来使用了。因此构造函数一定不要随便重载其他类型。

尽量多使用const lvalue引用的原因，因为除了本身的类型T，这样的函数还可以通过隐式类型转换接受其他能转换成T的数据做参数，并且相比创建一个对象并复制初始化成参数，应用的开销更小。

参考：[彻底理解c++的隐式类型转换](https://www.cnblogs.com/apocelipes/p/14415033.html)

### 缺省参数带来的问题

对于缺省参数，我遇到了下面两个问题：

1.redefinition of default parameter：默认参数的取值只需要在头文件写出来就行，在对应的源文件不需要再写

2.缺省参数和重载的问题：我定义了两个这样的构造函数，但bool和int是可以进行隐式类型转换的，我最初特别担心是否会出现无法识别重载的情况，但实际上并不会，因为C++一定是找到最贴切的重载函数调用。

```
Base(T* start, const int NX,bool in_gpu=true,bool need_copy=true);
Base(T* start, const int NX, const int NY,bool in_gpu=true,bool need_copy=true);
```

### CPU到GPU如何传递数组

C中的定长数组，或者std::vector,std::array都是无法在GPU中使用的；因此理论上，要拷贝CPU数组到GPU非常麻烦，需要cudaMemcpy等一系列创建GPU内存，拷贝数据的问题，非常繁琐，如果用于传参非常不方便。因此我们想到定义一个新的数组类型，可以作为参数在CPU在__host__函数定义，作为参数传递到__global__函数，并可以在GPU上的__device__函数调用。这样虽然面临多次拷贝的问题，但代码简洁很多。

首先定义定长数组 `Array<T,NUM>`，一定要声明每个函数维 `__device__ __host__`，这样才能在CPU上定义，也可以在GPU上被调用。另外还需要判断执行环境 `#ifndef __CUDA_ARCH__`是否是GPU，如果是最好先分配内存，会安全一点。

```
#define CUDA_HOST_DEVICE __forceinline__ __device__ __host__
// host & device array with fixed length
template <typename T, int NUM>
struct Array {
    CUDA_HOST_DEVICE T& operator[](unsigned int index) { return data[index]; }
    CUDA_HOST_DEVICE const T& operator[](unsigned int index) const {
        return data[index];
    }
    CUDA_HOST_DEVICE constexpr int size() const { return NUM; }

    CUDA_HOST_DEVICE Array() {
    #ifndef __CUDA_ARCH__
        for (int i = 0; i < NUM; i++) {
            data[i] = T();//如果在GPU上最好通过这种方法先分配内存，会安全一点
        }
    #endif
    }

    CUDA_HOST_DEVICE Array(std::initializer_list<T> list) // Here we cannot add & reference
    {
        #ifndef __CUDA_ARCH__
        for (int i = 0; i < NUM; i++)
            data[i] = T();
        #endif
        int i = 0;
        for (auto it = list.begin(); it != list.end(); ++it)
        {
            data[i++] = *it;
            if (i > NUM) { break; }
        }
    };

    T data[NUM];
};
```

此外我们还定义了 变长数组 `Vector<T>`，这样可以统一1,2,3种维度的接口，实现方法跟Array差不多。

我们限制这两个数据结构只在代码内部使用，所以对外的数组接口依然是std::vector，比如Matrix返回的strides和size都是std::vector，这样不容易出现安全问题，兼容性也更好。而内部转化为Vector的时候可以直接用Vector(std::vector)构造函数就行。

**提醒：有一个我找了一天的bug，就是这类横跨CPU和GPU的数组，传参的时候一定不可以用引用**，原因也很简单，引用本质上还是地址，如果传递引用，那GPU上访问Vector其实调用的就是CPU上的地址，肯定找不到，然后就会出错。不过如果传递值，则CUDA会对值传参打包送到GPU上去，问题就解决了。

## version2.2

version2.2从12.6晚上开始开发，主要解决下面几个问题：

* cuda运行状态没有检查，会不安全
* linspace，repmat, ndgrid等util.h包函数的开发

（1）repmat：对于矩阵复制的repmat函数，可以用二维矩阵为例说明。

<center>
<img src=image/说明文档/1670544743424.png width=60% ></center>
<center>矩阵复制的原理</center>

对于三维数组也是类似的，首先沿着Z轴逐段复制NZ次（一共$nx*ny$段），然后对完成Z向复制的数组沿Y轴复制NY次（一共nx段），最后完成了Z向和Y向复制的数组沿着X轴复制NX次（只有一段）。这样$nx*ny*nz$大小的矩阵复制了$NX*NY*NZ$。

这里留一个改进的点：拷贝数据的时候可以用异步拷贝的方法，2.3版本再修改。

（2）circleshift：我首先想到的实现的思路和transpose差不多，根据strides计算每个结点在移动之后的位置，然后赋值。后来很快就发现，实际上这一点没有必要，因为所有节点移动的步长都是一样的，然后取模就好了。示意图如下所示：

<center>
<img src=image/说明文档/1670596205636.png width=60% ></center>
<center>矩阵复制的原理</center>

（3）max/min/norm/sum：这类函数要实现某个方向上的最大/最小/范数/求和，本质上就是访问一行或者一列，不同之处只是运算指针不太一样而已，所以不需要反复重载核函数，可以通过device函数指针来同时解决这几类函数，只需要做二维、三维、一维的kernel访存分类就好了。参考[device函数指针的使用](https://blog.csdn.net/qq_39148922/article/details/118584059)。不过实际上还需要再改进一下才可以用于模板的情况和头文件的情况。

```C++
template <typename T>
struct reduction_pointer {
    using fPtrType = T(*)(T,T);
};

//定义了一个device模板函数
template<typename T>
__device__ T _maxFunc(T x, T y)
{
    return x > y ? x : y;
}

// device模板函数分配空间，这通过声明对象实现，device对象不能在__host__函数中声明，因而需要写在外面
// 用`static`保证没有头文件变量重复定义
// 用metaprogramming `reduction_pointer<T>::fPtrType`声明函数类别
template<typename T>
static __device__ reduction_pointer<T>::fPtrType _static_maxFunc = _maxFunc<T>;

//头文件中的函数
template<typename T> Matrix<T,2> max(const Matrix<T,2>& mat,const int axis_)
{
...
//声明函数指针类别
typedef T(*funcFormat)(T,T);
  
funcFormat hostFunc;
//必须要把_static_maxFunc从定义好的device中拿回到host（也就是hostFunc），否则主机无法调用, `_static_maxFunc`比如加上模板<T>
CheckCudaStatus(cudaMemcpyFromSymbol(&hostFunc, _static_maxFunc<T>, sizeof(funcFormat)));

const T FLOAT_MIN = 1e-38;
d2_reduction_kernel<<<GRID_NUM, BIG_BLOCK_NUM>>> (ptr, mat.get_ptr(), length, result_length, N,axis_, FLOAT_MIN, hostFunc);
CheckCudaStatus(cudaGetLastError());
...
}
```

(4)downsample：进行降采样

## version2.3

开始实现LCT算法(参考Confocal non-line-of-sight imaging based on the light-cone transform这篇论文)

首先文章指出，重建的过程是这样一个数学表达式，即空间反射率$(x,y,z)$空间到墙上的点$\tau(x',y',t)$飞行时间的映射。

$$
\begin{array}{l}
\tau\left(x^{\prime}, y^{\prime}, t\right)= 
\iiint_{\Omega} \frac{1}{r^{4}} \rho(x, y, z) \delta\left(2 \sqrt{\left(x^{\prime}-x\right)^{2}+\left(y^{\prime}-y\right)^{2}+z^{2}}-t c\right) \mathrm{d} x \mathrm{~d} y \mathrm{~d} z
\end{array}
$$

这个形式非常类似于卷积，可惜t和z没有关联在一起，因此还需要进一步变换才能变成卷积的形式，也就是依赖于LCT变换。

LCT的核心是变换一个域进行求解，通过令$u=z^2, v=(ct/2)^2$，将映射变成$(x,y,u)$到$(x',y',v)$这个域上的映射，然后再进行维纳滤波，效果更好。从代码上看，就是从$N\times N\times M$的信号$\tau (x,y,t)$得到这里$N\times N\times M^2$的$R_t(x,y,v)$。不过因为输入的时间只有M个，因此虽然Rt的维度是$M^2$，本质上依然只有M个有效信息。

右边的delta函数从根号差到平方差直接导致r的衰减次数从四次变成三次（参考原文附录）。而在傍轴近似下，认为r不考虑x,y的影响，只考虑z方向，可以直接拿到积分号左侧，$u,v,r^2$,在离散化之后都是z方向的最小值到最大值[0,z_max]的平方。由此又可以写成下面的形式（左侧量纲是$r^3$）：

$$
\begin{array}{l}
\underbrace{v^{3/2}\tau\left(x^{\prime}, y^{\prime}, 2 \sqrt{v} / c\right)}_{\mathcal{R}_{t}\{\tau\}\left(x^{\prime}, y^{\prime}, v\right)}= 
\iiint_{\Omega} \underbrace{\frac{1}{2\sqrt{u}} \rho(x, y, \sqrt{u})}_{\mathcal{R}_{z}\{\rho\}\{x,y,u\}} \underbrace{\delta\left(\left(x^{\prime}-x\right)^{2}+\left(y^{\prime}-y\right)^{2}+u-v\right)}_{h\left(x^{\prime}-x, y^{\prime}-y, v-u\right)} \mathrm{d} x \mathrm{~d} y \mathrm{~d} u \\
\end{array}
$$

（好处是Rt和Rz两个采样矩阵其实是一样的）

$$
\begin{array}{l}
\underbrace{\frac{r^4}{\sqrt v} \tau\left(x^{\prime}, y^{\prime}, 2 \sqrt{v} / c\right)}_{\mathcal{R}_{t}\{\tau\}\left(x^{\prime}, y^{\prime}, v\right)}= K
\iiint_{\Omega} \underbrace{\frac{1}{2\sqrt{u}} \rho(x, y, \sqrt{u})}_{\mathcal{R}_{z}\{\rho\}\{x,y,u\}} \underbrace{\delta\left(\left(x^{\prime}-x\right)^{2}+\left(y^{\prime}-y\right)^{2}+u-v\right)}_{h\left(x^{\prime}-x, y^{\prime}-y, v-u\right)} \mathrm{d} x \mathrm{~d} y \mathrm{~d} u \\
\end{array}
$$

这是因为左侧量纲一直都是r的三次方(算上右边的$\frac{1}{\sqrt u}$)。

如果是平方衰减也是一样的。在这种情况下，左侧量纲一直是$r^2$，上面两个式子分别变成，

$$
\begin{array}{l}
\underbrace{v^{1/2}\tau\left(x^{\prime}, y^{\prime}, 2 \sqrt{v} / c\right)}_{\mathcal{R}_{t}\{\tau\}\left(x^{\prime}, y^{\prime}, v\right)}= 
\iiint_{\Omega} \underbrace{\frac{1}{2\sqrt{u}} \rho(x, y, \sqrt{u})}_{\mathcal{R}_{z}\{\rho\}\{x,y,u\}} \underbrace{\delta\left(\left(x^{\prime}-x\right)^{2}+\left(y^{\prime}-y\right)^{2}+u-v\right)}_{h\left(x^{\prime}-x, y^{\prime}-y, v-u\right)} \mathrm{d} x \mathrm{~d} y \mathrm{~d} u \\
\end{array}
$$

$$
\begin{array}{l}
\underbrace{\frac{r^2}{\sqrt v} \tau\left(x^{\prime}, y^{\prime}, 2 \sqrt{v} / c\right)}_{\mathcal{R}_{t}\{\tau\}\left(x^{\prime}, y^{\prime}, v\right)}= K
\iiint_{\Omega} \underbrace{\frac{1}{2\sqrt{u}} \rho(x, y, \sqrt{u})}_{\mathcal{R}_{z}\{\rho\}\{x,y,u\}} \underbrace{\delta\left(\left(x^{\prime}-x\right)^{2}+\left(y^{\prime}-y\right)^{2}+u-v\right)}_{h\left(x^{\prime}-x, y^{\prime}-y, v-u\right)} \mathrm{d} x \mathrm{~d} y \mathrm{~d} u \\
\end{array}
$$

但是不管怎么样，右侧Rz的重采样算子Rz求逆在等距采样下会比较复杂，**原文用了一个取巧的方法，把转置当作逆算符**（原文中的resamplingOperator函数得到的mtx和mtxi就是转置关系）。虽然有误差，但好处是计算快。

举一个简单的例子，如果M=4,则最初采样的时间就是$[1,2,3,4]*timebin$，对应的Rt的v分别是$[1,4,9,16]$，单纯按公式理解，采样可以写成下面两个矩阵相乘：

![1678633492612](image/说明文档/1678633492612.png)

具体写成公式就是这样（a1-a4是列向量），这是因为V的$M^2$维度当中，绝大多数位置都是空的，只有整数平方位置才有结果，因此依然可以用M而不是$M^2$的矩阵表示。

$$
R_t\tau=\left[\begin{array}{cccc}
1 &  & & &\\
& \frac{1}{2} & & & \\
&  & & \frac{1}{3} & \\
&  & & & \frac{1}{4}
\end{array}\right]^T
\left[\begin{array}{cccc}
a1 & a2 & a3 & a4
\end{array}\right]^T=\left[\begin{array}{c}
a1 & \frac{a2}{2} & \frac{a3}{3} & \frac{a4}{4}
\end{array}\right]^T
$$

但是上述方法有一个问题，变换到新的域之后应该是等距采样，也就是u,v的步长应该是一样的，而上面1,4,9,16这样的步长并不等距，应该是[0-4,5-8,9-12,13-16]四段，同样可以用$N\times N\times M$的矩阵存储。因而需要一个重采样算子，写成展开成$M^2$的形式就是

$$
R_t\tau=\left[\begin{array}{cccccccccccccccc}
1 &  & & & &  & & & &  & & & &  & & & \\
 & \frac{1}{\sqrt 2} & \frac{1}{\sqrt 3} & \frac{1}{2} & &  & & & &  & & & &  & & & \\
 &  & & & \frac{1}{\sqrt 5}& \frac{1}{\sqrt 6} & \frac{1}{\sqrt 7} & \frac{1}{\sqrt 8} &\frac{1}{3} &  & & & &  & & & \\
 &  & & & &  & & & &  \frac{1}{\sqrt 10}& \frac{1}{\sqrt 11} & \frac{1}{\sqrt 12} & \frac{1}{\sqrt 13} & \frac{1}{\sqrt 14} & \frac{1}{\sqrt 15} & \frac{1}{4}
\end{array}\right]^T
\left[\begin{array}{cccc}
a1 & a2 & a3 & a4
\end{array}\right]^T=\left[\begin{array}{c}
a1 & \frac{a2}{\sqrt 2} & \frac{a2}{\sqrt 3} & \frac{a2}{2} & \frac{a3}{\sqrt 5} &...& \frac{a4}{\sqrt 15} &\frac{a4}{4}
\end{array}\right]^T
$$

随后需要写成归并成M的形式（原因是接收到的本身就是M个信号，当然也方便计算）,也就是每M行求和平均归并到一行

$$
R_t\tau=\frac{1}{4}\left[\begin{array}{cccc}
1 &  & & \\
\frac{1}{\sqrt 2}+\frac{1}{\sqrt 3}+\frac{1}{2} & & & \\
 &  \frac{1}{\sqrt 5}+\frac{1}{\sqrt 6}+\frac{1}{\sqrt 7}+\frac{1}{\sqrt 8} &\frac{1}{3} & \\
 &  & \frac{1}{\sqrt 10}+\frac{1}{\sqrt 11}+\frac{1}{\sqrt 12} & \frac{1}{\sqrt 13}+\frac{1}{\sqrt 14}+\frac{1}{\sqrt 15}+\frac{1}{4}
\end{array}\right]^T
\left[\begin{array}{cccc}
a1 & a2 & a3 & a4
\end{array}\right]^T \\
=\frac{1}{4}\left[\begin{array}{c}
a1+\frac{a2}{\sqrt 2}+\frac{a2}{\sqrt 3}+\frac{a2}{2}, & ...& \frac{a4}{\sqrt 13}+\frac{a4}{\sqrt 14}+\frac{a4}{\sqrt 15}+\frac{a4}{4}
\end{array}\right]^T
$$

这从某种意义上也实现了平滑，也就是把多个时间平均算在一起，比如$v=(4c/2)^2$，只对应于4一个时刻，但现在则是把2,3,4平滑起来。它之所以有效，原因也就在这里。**如果没有这个平滑，它的变换和原先是一样的，变换之后相当于增加到$M^2$时间的采样，时间分辨率提高了，这就是它成功的关键**。

而反解的时候，使用

$$
R_z^{-1}\rho=\frac{1}{4}\left[\begin{array}{cccc}
1 &  & & \\
\frac{1}{\sqrt 2}+\frac{1}{\sqrt 3}+\frac{1}{2} & & & \\
 &  \frac{1}{\sqrt 5}+\frac{1}{\sqrt 6}+\frac{1}{\sqrt 7}+\frac{1}{\sqrt 8} &\frac{1}{3} & \\
 &  & \frac{1}{\sqrt 10}+\frac{1}{\sqrt 11}+\frac{1}{\sqrt 12} & \frac{1}{\sqrt 13}+\frac{1}{\sqrt 14}+\frac{1}{\sqrt 15}+\frac{1}{4}
\end{array}\right]
\left[\begin{array}{cccc}
b1 & b2 & b3 & b4
\end{array}\right]^T \\
=\frac{1}{4}\left[\begin{array}{c}
b1, \frac{b1}{\sqrt 2}+\frac{b1}{\sqrt 3}+\frac{b1}{2}, & \frac{b2}{\sqrt 5}+\frac{b2}{\sqrt 6}+\frac{b2}{\sqrt 7}+\frac{b2}{\sqrt 8}+\frac{b3}{3},& \frac{b3}{\sqrt 10}+\frac{b3}{\sqrt 11}+\frac{b3}{\sqrt 12}+\frac{b4}{\sqrt 13}+\frac{b4}{\sqrt 14}+\frac{b4}{\sqrt 15}+\frac{b4}{4}
\end{array}\right]^T
$$

这个反解的意思是，b1,b2,b3,b4是1-4,5-8,9-12,13-16的平均，如果要恢复t=2的结果，因为它平均到b1去了，如果没有$\sqrt{u}$的加权，那就是直接$\frac{1}{4}b1$，但因为不同时刻贡献不一样，比如1和后面三个时刻即便是$\rho$一样，它们对b1的贡献有所不同（**强行解释了**）

总而言之，LCT进行了三次平滑：

* 将2048维的短时准平稳信号平均到512大小，完成初次滤波
* 重采样先增扩到$M^2$的时间分辨率，然后进行平均，完成第二次平滑滤波
* 频域的维纳滤波是第三次平滑

而后续的phasor field，同样也是三次平滑，不过把频域的维纳滤波换成了对$R_t(x',y',v)$的采样信号的高斯窗函数卷积平滑$e^{iwt}e^{(t-t0)^2/\sigma^2}$，原文窗口大小为80，$\sigma=0.3$，虚拟波波长w=4.444，跟原始波长毫无关系。

## version2.4

为了迁移到linux系统，我们进行了两个关键改进：

1.改写编译系统：因为之前的cmake不方便迁移，所以我把整个编译系统从cmake换成了xmake，方便到linux系统上调用。但是出现了一个很大的问题，“C++编译错误 C1071 在注释中遇到意外的文件结束”，这主要是中文注释/**/在xmake编译系统中会有问题，所以尽量都改成//注释，否则就会各种奇怪的错误。

2.把mat数据格式改成npy，然后用cnpy这个库来读取数据。cnpy读取的数组，排列顺序是和mat中一样的，$1\times2\times3$的矩阵用C的角度来看就是$3\times2\times1$的数组，因此不需要像LCT代码中一样做一个permute。

3.为了方便将C++版本的结果和matlab对比，我们在supplementary文件夹当中，LCT.m和我们的test_fft_LCT.cu是完全对应的，可以逐步调试对比。

## version3.0

1.使用profile的方法来同时管理多个事件

2.一个超好用的代码分析器：[开源免费的源码阅读神器 Sourcetrail](https://zhuanlan.zhihu.com/p/96685579)

但是使用的时候还需要我们在VS中安装插件，并且用插件产生配置index的文件，用起来比较麻烦。
