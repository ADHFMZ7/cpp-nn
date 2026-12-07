#include "kernels/kernels.h"
#include "kernels/elementwise.h"
#include "kernels/cpu/loops.h"

#include <stdexcept>
#include <string>

namespace {

template <class Op, class T>
void binary_loop(const TensorArg& out, const TensorArg& lhs, const TensorArg& rhs) {

    T* __restrict dst = reinterpret_cast<T*>(out.data);
    const T* __restrict a = reinterpret_cast<const T*>(lhs.data);
    const T* __restrict b = reinterpret_cast<const T*>(rhs.data);

    // Fast path: same-shape contiguous inputs, no broadcasting
    if (lhs.is_contiguous() && rhs.is_contiguous()) {
        const size_t n = out.numel();
        for (size_t i = 0; i < n; ++i) {
            dst[i] = Op {}(a[i], b[i]);
        }
        return;
    }

    // Broadcast dims have stride 0, so the same input element is reused along them
    cpu::strided_loop<2>(out, {&lhs, &rhs}, [&](size_t i, const auto& off) {
        dst[i] = Op {}(a[off[0]], b[off[1]]);
    });
}

// Runtime op -> compile-time Op, for a known T
template <class T>
void binary_typed(BinaryOp op, const TensorArg& out, const TensorArg& lhs, const TensorArg& rhs) {
    switch (op) {
        case BinaryOp::ADD:    return binary_loop<ew::Add, T>(out, lhs, rhs);
        case BinaryOp::SUB:    return binary_loop<ew::Sub, T>(out, lhs, rhs);
        case BinaryOp::MUL:    return binary_loop<ew::Mul, T>(out, lhs, rhs);
        case BinaryOp::DIV:    return binary_loop<ew::Div, T>(out, lhs, rhs);
        case BinaryOp::POW:    return binary_loop<ew::Pow, T>(out, lhs, rhs);
        case BinaryOp::MAX:    return binary_loop<ew::Max, T>(out, lhs, rhs);
        case BinaryOp::MIN:    return binary_loop<ew::Min, T>(out, lhs, rhs);
        case BinaryOp::CMP_EQ: return binary_loop<ew::CmpEq, T>(out, lhs, rhs);
        case BinaryOp::CMP_LT: return binary_loop<ew::CmpLt, T>(out, lhs, rhs);
    }
    throw std::invalid_argument("Unsupported binary op");
}

} // namespace

// Runtime dtype -> compile-time T
void cpu_binary(BinaryOp op, const TensorArg& out, const TensorArg& lhs, const TensorArg& rhs) {
    switch (out.dtype) {
        case DType::F32: return binary_typed<float>(op, out, lhs, rhs);
    }
    throw std::invalid_argument("Unsupported dtype for binary op: " + std::string(dtype_name(out.dtype)));
}
