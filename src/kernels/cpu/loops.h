#pragma once

// Loop helpers shared by the CPU kernels (internal to the CPU backend)

#include "kernels/kernels.h"

#include <array>

namespace cpu {

// Visits every element of the contiguous `out` in row-major order, calling f(i, offsets), where i is
// the flat index into out and offsets[k] is the element offset into input k under its own strides.
// Offsets are updated incrementally (odometer style), so there's no per-element div/mod.
template <size_t N, class F>
void strided_loop(const TensorArg& out, const std::array<const TensorArg*, N>& in, F&& f) {

    const size_t n = out.numel();
    size_t ix[MAX_DIMS] = {};
    std::array<size_t, N> offsets {};

    for (size_t i = 0; i < n; ++i) {
        f(i, offsets);

        // Step the innermost dim; on wrap, rewind it and carry into the next dim out
        for (size_t d = out.ndim; d-- > 0;) {
            for (size_t k = 0; k < N; ++k) {
                offsets[k] += in[k]->strides[d];
            }
            if (++ix[d] < out.shape[d]) {
                break;
            }
            for (size_t k = 0; k < N; ++k) {
                offsets[k] -= in[k]->strides[d] * out.shape[d];
            }
            ix[d] = 0;
        }
    }
}

} // namespace cpu
