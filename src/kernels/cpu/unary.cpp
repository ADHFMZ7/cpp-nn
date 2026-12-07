#include "kernels/kernels.h"
#include "kernels/elementwise.h"
#include "kernels/cpu/loops.h"

#include <stdexcept>
#include <string>

namespace {

template <class Op, class T>
void unary_loop(const TensorArg& out, const TensorArg& in) {

    T* __restrict dst = reinterpret_cast<T*>(out.data);
    const T* __restrict src = reinterpret_cast<const T*>(in.data);

    // Fast path: a flat loop with the op inlined, which the compiler can vectorize
    if (in.is_contiguous()) {
        const size_t n = out.numel();
        for (size_t i = 0; i < n; ++i) {
            dst[i] = Op {}(src[i]);
        }
        return;
    }

    // Views (transposes, slices) are read through their strides, no copy needed
    cpu::strided_loop<1>(out, {&in}, [&](size_t i, const auto& off) {
        dst[i] = Op {}(src[off[0]]);
    });
}

// Runtime op -> compile-time Op, for a known T
template <class T>
void unary_typed(UnaryOp op, const TensorArg& out, const TensorArg& in) {
    switch (op) {
        case UnaryOp::NEG:     return unary_loop<ew::Neg, T>(out, in);
        case UnaryOp::ABS:     return unary_loop<ew::Abs, T>(out, in);
        case UnaryOp::EXP:     return unary_loop<ew::Exp, T>(out, in);
        case UnaryOp::LOG:     return unary_loop<ew::Log, T>(out, in);
        case UnaryOp::SQRT:    return unary_loop<ew::Sqrt, T>(out, in);
        case UnaryOp::RECIP:   return unary_loop<ew::Recip, T>(out, in);
        case UnaryOp::SIN:     return unary_loop<ew::Sin, T>(out, in);
        case UnaryOp::COS:     return unary_loop<ew::Cos, T>(out, in);
        case UnaryOp::TANH:    return unary_loop<ew::Tanh, T>(out, in);
        case UnaryOp::SIGMOID: return unary_loop<ew::Sigmoid, T>(out, in);
        case UnaryOp::RELU:    return unary_loop<ew::Relu, T>(out, in);
    }
    throw std::invalid_argument("Unsupported unary op");
}

} // namespace

// Runtime dtype -> compile-time T
void cpu_unary(UnaryOp op, const TensorArg& out, const TensorArg& in) {
    switch (in.dtype) {
        case DType::F32: return unary_typed<float>(op, out, in);
    }
    throw std::invalid_argument("Unsupported dtype for unary op: " + std::string(dtype_name(in.dtype)));
}
