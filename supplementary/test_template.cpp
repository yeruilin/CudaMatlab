/**
* 这是一个论证性的小程序，说明模板怎么和类继承一起使用来实现更好的效果
* 1.内存管理交给基类Base之后，子类完全不需要进行动态指针管理，比如复制构造、赋值构造、析构函数等
* 2.父类定义的接口可以完全被子类继承
* 3.子类负责完成运算：通过模板template<int NUM>，可以把不同大小的子类逐项运算用函数重载运算符统一实现
*/
#include<iostream>

template<typename T>
class Base//进行内存管理
{
public:
    Base(const int size) :size(size)
    {
        ptr = (T*)malloc(sizeof(T) * size);
        memset(ptr, 0, sizeof(T) * size);
    }
    Base(const Base& other)
    {
        size = other.size;
        ptr = (T*)malloc(sizeof(T) * size);
        memcpy(ptr, other.ptr, sizeof(T) * size);
    };
    Base& operator=(const Base& other)
    {
        if (this == &other) {
            return *this;
        }
        size = other.size;
        if (ptr != NULL)
        {
            //释放过去的指针
            free(ptr);
        }
        ptr = (T*)malloc(sizeof(T) * size);
        memcpy(ptr, other.ptr, sizeof(T) * size);
        return *this;
    };
    ~Base()
    {
        free(ptr);
    }

    T& operator[](int index) {
        return ptr[index];
    };

    T* ptr = NULL;
    int size;
};

template<typename T, int NUM>
class Vector :public Base<T>
{
public:
    Vector(const int size) :Base<T>(size) {};
    //Vector(const Vector<T, NUM>& other) :Base(other);
    int n = NUM * NUM;
    void print() {
        for (int i = 0; i < size; i++)
        {
            std::cout << ptr[i] << " ";
        }
        std::cout << std::endl;
    }
};

template<typename T>
class Vector<T, 2> :public Base<T>
{
public:
    Vector<T, 2>(int size) :Base<T>(size) {};
    Vector<T, 2>(Vector<T, 2>& other):Base<T>(other)//复制构造，一定要先调用父类的复制构造
    {
        n = other.n;
    };

    Vector<T, 2>& operator=(Vector<T, 2>& other) //赋值构造，要先调用父类的赋值构造函数
    {
        if (this == &other) { return *this; }
        Base::operator=(other);//显式调用父类的赋值构造函数

        n = other.n;
        return *this;
    };

    //这里不需要析构函数去释放指针，这是因为子类在析构的时候一定会调用父类的析构函数，父类已经管理好了析构
    int n = 2 * 2;
    void visit(int a) {
        std::cout << ptr[a] << std::endl;
    };
};

template<typename T, int NUM>
Vector<T, NUM> operator + (Vector<T, NUM>& a, Vector<T, NUM>& b)
{
    Vector<T, NUM> c(a.size);
    for (int i = 0; i < a.size; i++)
    {
        c[i] = a[i] + b[i];
    }
    return c;
};


void main(void)
{
    Vector<int, 1> t1(4);//没有被特化，调用通用函数模板
    t1[0] = 2; 
    t1.print();
    Vector<int, 2> t2(4);
    t2[2] = 1;

    Vector<int, 2 >  temp2 = t2 + t2;//复制构造
    temp2 = temp2 + temp2;//赋值

    Vector<int, 1 >temp1 = t1 + t1;
    //下面语句会报错，因为模板的特化类跟通用模板类会被实例化成两个无关类
    //t2.print();
    temp2.visit(2);

    temp1.print();
}