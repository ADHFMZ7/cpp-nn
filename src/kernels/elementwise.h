#pragma once

// Elementwise op definitions, one small type per op. Kept separate from the loops so the same
// definitions can be reused by other backends (for CUDA, mark them __host__ __device__).
// Templated on T so each op covers every dtype; operator() is non-static because nvcc stops at C++20.

#include <algorithm>
#include <cmath>

namespace ew {

// Unary
struct Neg     { template <class T> T operator()(T x) const { return -x; } };
struct Abs     { template <class T> T operator()(T x) const { return std::abs(x); } };
struct Exp     { template <class T> T operator()(T x) const { return std::exp(x); } };
struct Log     { template <class T> T operator()(T x) const { return std::log(x); } };
struct Sqrt    { template <class T> T operator()(T x) const { return std::sqrt(x); } };
struct Recip   { template <class T> T operator()(T x) const { return T(1) / x; } };
struct Sin     { template <class T> T operator()(T x) const { return std::sin(x); } };
struct Cos     { template <class T> T operator()(T x) const { return std::cos(x); } };
struct Tanh    { template <class T> T operator()(T x) const { return std::tanh(x); } };
struct Sigmoid { template <class T> T operator()(T x) const { return T(1) / (T(1) + std::exp(-x)); } };
struct Relu    { template <class T> T operator()(T x) const { return x > T(0) ? x : T(0); } };

// Binary
struct Add     { template <class T> T operator()(T a, T b) const { return a + b; } };
struct Sub     { template <class T> T operator()(T a, T b) const { return a - b; } };
struct Mul     { template <class T> T operator()(T a, T b) const { return a * b; } };
struct Div     { template <class T> T operator()(T a, T b) const { return a / b; } };
struct Pow     { template <class T> T operator()(T a, T b) const { return std::pow(a, b); } };
struct Max     { template <class T> T operator()(T a, T b) const { return std::max(a, b); } };
struct Min     { template <class T> T operator()(T a, T b) const { return std::min(a, b); } };
struct CmpEq   { template <class T> T operator()(T a, T b) const { return a == b ? T(1) : T(0); } };
struct CmpLt   { template <class T> T operator()(T a, T b) const { return a <  b ? T(1) : T(0); } };

} // namespace ew
