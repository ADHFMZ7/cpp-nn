#include "ops.h"
#include "util.h"
#include "kernels/kernels.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

// Describes a tensor to a kernel. Inputs come in as const Tensor&, but TensorArg has a single
// mutable pointer for simplicity: kernels only ever write through `out`.
TensorArg to_arg(const Tensor& tensor) {

    if (tensor.ndim() > MAX_DIMS) {
        throw std::invalid_argument("Tensors with more than " + std::to_string(MAX_DIMS) + " dims are not supported");
    }

    TensorArg arg;
    arg.data = const_cast<std::byte*>(tensor.raw_data());
    arg.dtype = tensor.dtype();
    arg.ndim = tensor.ndim();
    std::copy(tensor.shape().begin(), tensor.shape().end(), arg.shape);
    std::copy(tensor.strides().begin(), tensor.strides().end(), arg.strides);

    return arg;
}

[[noreturn]] void unsupported_device(Device device) {
    switch (device) {
        case Device::CUDA: throw std::runtime_error("CUDA support not implemented yet");
        case Device::MPS:  throw std::runtime_error("MPS support not implemented yet");
        default:           throw std::runtime_error("Unknown device");
    }
}

} // namespace


Tensor unary_op(UnaryOp op, const Tensor& src) {

    // TODO: Allocate on src.device() once Storage supports other devices
    Tensor out {src.shape(), 0.0, src.dtype()};

    // src may be a non-contiguous view; the kernel reads it through its strides
    switch (src.device()) {
        case Device::CPU:
            cpu_unary(op, to_arg(out), to_arg(src));
            return out;
        default:
            unsupported_device(src.device());
    }
}


Tensor binary_op(BinaryOp op, const Tensor& lhs, const Tensor& rhs) {

    if (lhs.device() != rhs.device()) {
        throw std::invalid_argument("Cannot perform binary op on tensors with different devices");
    }

    if (lhs.dtype() != rhs.dtype()) {
        // TODO: Relax this restriction later (type promotion, mixed precision, etc.)
        throw std::invalid_argument("Cannot perform binary op on tensors with different dtypes");
    }

    // Broadcast both inputs to the output shape as stride-0 views (no copies)
    const Tensor::Shape shape = broadcast_shape(lhs.shape(), rhs.shape());
    const Tensor a = lhs.expand(shape);
    const Tensor b = rhs.expand(shape);

    Tensor out {shape, 0.0, lhs.dtype()};

    switch (lhs.device()) {
        case Device::CPU:
            cpu_binary(op, to_arg(out), to_arg(a), to_arg(b));
            return out;
        default:
            unsupported_device(lhs.device());
    }
}
