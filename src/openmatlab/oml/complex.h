/**
 * @file config.h
 * @author Ruilin Ye
 * @brief Configure constants in the program
 * @version 1.1
 * @date 2023-07-20
 * 
 * @copyright Copyright (c) 2023
 * 
 */
#pragma once

//// define complex types
//struct cuComplex {
//public:
//    float x, y;
//    cuComplex() { x = 0; y = 0; };
//    cuComplex(float xx, float yy) { x = xx; y = yy; };
//    //cuComplex(cuComplex const other) {
//    //    x = other.x; y = other.y;
//    //};
//    //cuComplex operator=(cuComplex const other) {
//    //    cuComplex result;
//    //    result.x = other.x; result.y = other.y;
//    //    return result;
//    //}
//
//    cuComplex conj() const {
//        cuComplex result;
//        result.x = x; result.y = -y;
//        return result;
//    };
//    float abs() const {
//        return sqrt(x * x + y * y);
//    };
//
//    float* ptr() { return &x; }
//};
//
//struct cuDoubleComplex {
//public:
//    double x, y;
//    cuDoubleComplex() { x = 0; y = 0; };
//    cuDoubleComplex(double xx, double yy) { x = xx; y = yy; };
//    
//    // basic data type does not need assignment constructor, otherwise many falses can occur
//    /*cuDoubleComplex(cuDoubleComplex const other) {
//        x = other.x; y = other.y;
//    };
//    cuDoubleComplex operator=(cuDoubleComplex const other) {
//        cuDoubleComplex result;
//        result.x = other.x; result.y = other.y;
//        return result;
//    }*/
//
//    cuDoubleComplex conj() const {
//        cuDoubleComplex result;
//        result.x = x; result.y = -y;
//        return result;
//    };
//    double abs() const {
//        return sqrt(x * x + y * y);
//    };
//    double* ptr() { return &x; }
//};

//inline cuComplex make_cuComplex(float x, float y) {
//    cuComplex result;
//    result.x = x; result.y = y;
//    return result;
//};
//
//inline cuDoubleComplex make_cuDoubleComplex(double x, double y) {
//    cuDoubleComplex result;
//    result.x = x; result.y = y;
//    return result;
//};

/// add
inline cuComplex operator+(const cuComplex val1, const cuComplex val2) {
    return make_cuComplex(val1.x + val2.x, val1.y + val2.y);
};

inline cuDoubleComplex operator+(const cuDoubleComplex val1, const cuDoubleComplex val2) {
    return make_cuDoubleComplex(val1.x + val2.x, val1.y + val2.y);
};

inline cuComplex operator+(const float val1, const cuComplex val2) {
    return make_cuComplex(val1+val2.x, val1+ val2.y);
};

inline cuDoubleComplex operator+(const double val1, const cuDoubleComplex val2) {
    return make_cuDoubleComplex(val1 + val2.x, val1 + val2.y);
};

inline cuComplex operator+(const cuComplex val1, const float val2) {
    return make_cuComplex(val2 + val1.x, val2 + val1.y);
};

inline cuDoubleComplex operator+(const cuDoubleComplex val1, const double val2) {
    return make_cuDoubleComplex(val2 + val1.x, val2 + val1.y);
};

/// subtract
inline cuComplex operator-(const cuComplex val1, const cuComplex val2) {
    return make_cuComplex(val1.x - val2.x, val1.y - val2.y);
};

inline cuDoubleComplex operator-(const cuDoubleComplex val1, const cuDoubleComplex val2) {
    return make_cuDoubleComplex(val1.x - val2.x, val1.y - val2.y);
};

inline cuComplex operator-(const cuComplex val1, const float val2) {
    return make_cuComplex(val1.x - val2, val1.y - val2);
};

inline cuDoubleComplex operator-(const cuDoubleComplex val1, const double val2) {
    return make_cuDoubleComplex(val1.x - val2, val1.y - val2);
};

inline cuComplex operator-(const float val1, const cuComplex val2) {
    return make_cuComplex(val1 - val2.x, val1 - val2.y);
};

inline cuDoubleComplex operator-(const double val1, const cuDoubleComplex val2) {
    return make_cuDoubleComplex(val1 - val2.x, val1 - val2.y);
};

/// multiply
inline cuComplex operator*(const cuComplex val1, const float val2) {
    return make_cuComplex(val1.x *val2, val1.y*val2);
};

inline cuDoubleComplex operator*(const cuDoubleComplex val1, const double val2) {
    return make_cuDoubleComplex(val1.x*val2, val1.y*val2);
};

inline cuComplex operator*(const float val2, const cuComplex val1) {
    return make_cuComplex(val1.x * val2, val1.y * val2);
};

inline cuDoubleComplex operator*(const double val2, const cuDoubleComplex val1) {
    return make_cuDoubleComplex(val1.x * val2, val1.y * val2);
};

inline cuComplex operator*(const cuComplex val1, const cuComplex val2) {
    return make_cuComplex(val1.x* val2.x - val1.y* val2.y, val2.x*val1.y + val1.x * val2.y);
};

inline cuDoubleComplex operator*(const cuDoubleComplex val1, const cuDoubleComplex val2) {
    return make_cuDoubleComplex(val1.x * val2.x - val1.y * val2.y, val2.x * val1.y + val1.x * val2.y);
};

/// divide
inline cuComplex operator/(const cuComplex val1, const float val2) {
    return make_cuComplex(val1.x/val2,val1.y/val2);
};

inline cuDoubleComplex operator/(const cuDoubleComplex val1, const double val2) {
    return make_cuDoubleComplex(val1.x / val2, val1.y / val2);
};

inline cuComplex operator/(const cuComplex val1, const cuComplex val2) {
    float val = sqrt(val2.x * val2.x + val2.y * val2.y);
    cuComplex c; c.x = val2.x; c.y = -val2.y;
    return val1 * c/ (val * val);
};

inline cuDoubleComplex operator/(const cuDoubleComplex val1, const cuDoubleComplex val2) {
    double val = sqrt(val2.x * val2.x + val2.y * val2.y);
    cuDoubleComplex c; c.x = val2.x; c.y = -val2.y;
    return val1 * c/ (val* val);
};
