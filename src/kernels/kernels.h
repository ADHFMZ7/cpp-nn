#pragma once

// The boundary between the Tensor layer (ops.cpp) and the backends. Plain C++ only: no Tensor,
// no templates, no std containers, so CUDA (.cu) files can include it too.

#include "dtype.h"
#include "op_types.h"

#include <cstddef>

inline constexpr size_t MAX_DIMS = 8;

// Everything a kernel needs to address one tensor's elements. Fixed-size arrays (not vectors) keep
// it plain data, so it can later be passed by value straight into a CUDA kernel launch.
struct TensorArg {
    std::byte* data = nullptr;      // first element, already offset
    DType dtype = DType::F32;
    size_t ndim = 0;
    size_t shape[MAX_DIMS] = {};
    size_t strides[MAX_DIMS] = {};  // in elements; 0 for broadcast dims

    size_t numel() const {
        size_t n = 1;
        for (size_t d = 0; d < ndim; ++d) {
            n *= shape[d];
        }
        return n;
    }

    // Row-major with no gaps. Size-1 dims are skipped since their stride is never used
    bool is_contiguous() const {
        size_t expected = 1;
        for (size_t d = ndim; d-- > 0;) {
            if (shape[d] != 1 && strides[d] != expected) {
                return false;
            }
            expected *= shape[d];
        }
        return true;
    }
};

// Elementwise kernels. Contract (enforced by ops.cpp):
//   - out is freshly allocated and contiguous
//   - every input has out's shape (broadcasting is done beforehand via expand(), so broadcast dims have stride 0)
//   - every argument has the same dtype
void cpu_unary(UnaryOp op, const TensorArg& out, const TensorArg& in);
void cpu_binary(BinaryOp op, const TensorArg& out, const TensorArg& lhs, const TensorArg& rhs);
