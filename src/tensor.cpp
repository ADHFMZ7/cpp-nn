#include "tensor.h"
#include "util.h"
#include "ops.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <iostream>
#include <sstream>
#include <utility>


Tensor::Tensor()
    : Tensor {Shape {0}, 0.0}
{}

Tensor::Tensor(const Shape& shape, double value, DType dtype)
    : Tensor {shape, std::make_shared<Storage>(numel(shape) * itemsize(dtype), Device::CPU), dtype}
{
    std::fill_n(data(), size(), static_cast<float>(value));
}

Tensor::Tensor(const Shape& shape, const std::vector<double>& values, DType dtype)
    : Tensor {shape, std::make_shared<Storage>(numel(shape) * itemsize(dtype), Device::CPU), dtype}
{
    if (values.size() != size()) {
        throw std::invalid_argument("Data size does not match shape");
    }

    std::transform(values.begin(), values.end(), data(), [](double v) { return static_cast<float>(v); });
}

Tensor::Tensor(const Shape& shape, std::shared_ptr<Storage> storage, DType dtype, size_t offset)
    : Tensor {shape, contiguous_strides(shape), std::move(storage), dtype, offset}
{}

Tensor::Tensor(const Shape& shape, const Shape& stride, std::shared_ptr<Storage> storage, DType dtype, size_t offset)
    : offset_ {offset}
    , shape_ {shape}
    , stride_ {stride}
    , dtype_ {dtype}
    , storage_ {std::move(storage)}
{
    if (stride_.size() != shape_.size()) {
        throw std::invalid_argument("Stride rank does not match shape rank");
    }

    // Empty tensors never touch storage
    if (size() == 0) {
        return;
    }

    // The furthest element is the one with every index at its maximum
    size_t last = offset_;
    for (size_t d = 0; d < ndim(); ++d) {
        last += (shape_[d] - 1) * stride_[d];
    }

    if (last >= storage_->nbytes() / itemsize(dtype_)) {
        throw std::out_of_range("Strided view exceeds storage");
    }
}

Tensor Tensor::zeros(const Tensor::Shape& shape, DType dtype) {
    return Tensor(shape, 0.0, dtype);
}

Tensor Tensor::ones(const Tensor::Shape& shape, DType dtype) {
    return Tensor(shape, 1.0, dtype);
}

Tensor Tensor::randn(const Tensor::Shape& shape, DType dtype) {

    Tensor tensor{shape, 0.0, dtype};

    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<double> d(0.0, 1.0);

    for (size_t ix = 0; ix < tensor.size(); ix++) {
        tensor.data()[ix] = d(gen);
    }

    return tensor;

}


const Tensor::Shape& Tensor::shape() const { return shape_; }

const Tensor::Shape& Tensor::strides() const { return stride_; }

size_t Tensor::ndim() const { return shape_.size(); }

size_t Tensor::size() const { return numel(shape_); }

bool Tensor::is_contiguous() const { return stride_ == contiguous_strides(shape_); }

Device Tensor::device() const { return storage_->device(); }

DType Tensor::dtype() const { return dtype_; }

// bool requires_grad() const;
// void set_requires_grad(bool enabled);



// offset_ counts elements, so scale it to bytes
std::byte* Tensor::raw_data() { return storage_->data() + offset_ * itemsize(dtype_); }
const std::byte* Tensor::raw_data() const { return storage_->data() + offset_ * itemsize(dtype_); }

float* Tensor::data() { return reinterpret_cast<float*>(raw_data()); }
const float* Tensor::data() const { return reinterpret_cast<const float*>(raw_data()); }

size_t Tensor::offset_of(std::span<const size_t> ix) const {

    if (ix.size() != shape_.size()) {
        throw std::invalid_argument("Index size does not match tensor dimensions");
    }

    return std::inner_product(ix.begin(), ix.end(), stride_.begin(), size_t {0});
}

double Tensor::item() const {

    if (size() != 1) {
        throw std::invalid_argument("Tensor does not contain a single element");
    }

    return data()[0];
}


// Copies
Tensor Tensor::clone() const {

    Tensor tensor {shape_, 0.0, dtype_};
    const Shape strides = contiguous_strides(shape_);

    for (size_t flat_ix = 0; flat_ix < size(); ++flat_ix) {
        tensor.data()[flat_ix] = (*this)[flat_to_idx(flat_ix, strides)];
    }

    return tensor;
}

Tensor Tensor::contiguous() const {
    return is_contiguous() ? *this : clone();
}

// Tensor ops
Tensor Tensor::reshape(const Shape& new_shape) const {

    if (numel(shape_) != numel(new_shape)) {
        throw std::invalid_argument("Incompatible tensor shapes: cannot reshape " + shape_to_string(shape_) + " into " + shape_to_string(new_shape));
    }

    // Only a contiguous layout can be reinterpreted in place
    const Tensor src = contiguous();

    return Tensor {new_shape, src.storage_, dtype_, src.offset_};
}

Tensor Tensor::expand(const Shape& new_shape) const {

    if (new_shape.size() < ndim()) {
        throw std::invalid_argument("Cannot expand " + shape_to_string(shape_) + " to " + shape_to_string(new_shape));
    }

    const size_t lead = new_shape.size() - ndim();

    Tensor tensor {*this};
    tensor.shape_ = new_shape;
    tensor.stride_.assign(new_shape.size(), 0);     // new leading dims are broadcast

    for (size_t d = 0; d < ndim(); ++d) {
        if (shape_[d] == new_shape[lead + d]) {
            tensor.stride_[lead + d] = stride_[d];
        } else if (shape_[d] != 1) {
            throw std::invalid_argument("Cannot expand " + shape_to_string(shape_) + " to " + shape_to_string(new_shape));
        }
    }

    return tensor;
}

Tensor Tensor::transpose(size_t dim1, size_t dim2) const {

    Tensor tensor {*this};

    std::swap(tensor.shape_[dim1], tensor.shape_[dim2]);
    std::swap(tensor.stride_[dim1], tensor.stride_[dim2]);

    return tensor;
}

Tensor Tensor::slice(size_t dim, size_t start, size_t end, size_t step) {

    if (dim >= ndim() || step == 0 || start > end || end > shape_[dim]) {
        throw std::invalid_argument("Invalid slice of " + shape_to_string(shape_));
    }

    auto new_stride = stride_;
    new_stride[dim] *= step;
    
    Shape new_shape = shape_;
    new_shape[dim] = (end - start + step - 1) / step;
    
    size_t new_offset = offset_ + start * stride_[dim];

    return Tensor {new_shape, new_stride, storage_, dtype_, new_offset};
}

Tensor Tensor::sum(int axis) const {

    const size_t ax = axis < 0 ? axis + ndim() : axis;

    Tensor::Shape new_shape {shape_};
    new_shape[ax] = 1;

    Tensor tensor {new_shape, 0.0, dtype_};
    const Shape strides = contiguous_strides(shape_);

    for (size_t flat_ix = 0; flat_ix < size(); ++flat_ix) {
        Tensor::Shape ix = flat_to_idx(flat_ix, strides);
        const double x = (*this)[ix];

        // Squash axis into shape 1
        ix[ax] = 0;
        tensor[ix] += x;
    }

    return tensor;
}

Tensor Tensor::mean(int axis) const {
    // TODO: Implement keepdims for these operations

    const size_t ax = axis < 0 ? axis + ndim() : axis;

    return sum(axis) * (1.0 / shape_[ax]);
}

Tensor Tensor::relu() const {
    return unary_op(UnaryOp::RELU, *this);
}


// Arithmetic
Tensor Tensor::operator+(const Tensor& other) const {
    return binary_op(BinaryOp::ADD, *this, other);
}

Tensor Tensor::operator-(const Tensor& other) const {
    return binary_op(BinaryOp::SUB, *this, other);
}

Tensor Tensor::operator*(const Tensor& other) const {
    return binary_op(BinaryOp::MUL, *this, other);
}

Tensor Tensor::operator/(const Tensor& other) const {
    // TODO: Check for div by zero
    return binary_op(BinaryOp::DIV, *this, other);
}

// Scalar ops: the scalar becomes a 0-d tensor of the same dtype, which broadcasts against the
// other operand (stride 0, nothing copied), so they reuse the binary kernels instead of needing their own
namespace {

Tensor scalar_tensor(double scalar, DType dtype) {
    return Tensor {Tensor::Shape {}, scalar, dtype};
}

} // namespace

Tensor Tensor::operator+(double scalar) const {
    return binary_op(BinaryOp::ADD, *this, scalar_tensor(scalar, dtype_));
}

Tensor Tensor::operator-(double scalar) const {
    return binary_op(BinaryOp::SUB, *this, scalar_tensor(scalar, dtype_));
}

Tensor Tensor::operator*(double scalar) const {
    return binary_op(BinaryOp::MUL, *this, scalar_tensor(scalar, dtype_));
}

Tensor Tensor::operator/(double scalar) const {
    return binary_op(BinaryOp::DIV, *this, scalar_tensor(scalar, dtype_));
}

Tensor operator+(double scalar, const Tensor& tensor) {
    return binary_op(BinaryOp::ADD, scalar_tensor(scalar, tensor.dtype()), tensor);
}

Tensor operator-(double scalar, const Tensor& tensor) {
    return binary_op(BinaryOp::SUB, scalar_tensor(scalar, tensor.dtype()), tensor);
}

Tensor operator*(double scalar, const Tensor& tensor) {
    return binary_op(BinaryOp::MUL, scalar_tensor(scalar, tensor.dtype()), tensor);
}

Tensor operator/(double scalar, const Tensor& tensor) {
    return binary_op(BinaryOp::DIV, scalar_tensor(scalar, tensor.dtype()), tensor);
}

Tensor Tensor::matmul(const Tensor& other) const {

    // Batched (ND) matrix multiplication is not implemented yet
    if (ndim() < 1 || ndim() > 2 || other.ndim() < 1 || other.ndim() > 2) {
        throw std::invalid_argument("matmul: Incompatible tensor shapes: cannot multiply " + shape_to_string(shape_) + " with " + shape_to_string(other.shape()));
    }

    // Promote 1D operands to 2D: a row vector on the left, a column vector on the right
    const Tensor lhs = ndim() == 1 ? reshape({1, shape_[0]}) : *this;
    const Tensor rhs = other.ndim() == 1 ? other.reshape({other.shape_[0], 1}) : other;

    const size_t n = lhs.shape_[0];
    const size_t k = lhs.shape_[1];
    const size_t m = rhs.shape_[1];

    if (k != rhs.shape_[0]) {
        throw std::invalid_argument("Incompatible tensor shapes: cannot multiply " + shape_to_string(shape_) + " with " + shape_to_string(other.shape()));
    }

    Tensor result {{n, m}, 0.0, dtype_};
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < m; ++j) {
            for (size_t p = 0; p < k; ++p) {
                result[i, j] += lhs[i, p] * rhs[p, j];
            }
        }
    }

    // Drop the dimensions that were added for 1D operands
    Shape out_shape;
    if (ndim() == 2) {
        out_shape.push_back(n);
    }
    if (other.ndim() == 2) {
        out_shape.push_back(m);
    }

    return result.reshape(out_shape.empty() ? Shape {1} : out_shape);
}

namespace {

// Prints a contiguous buffer as nested brackets, advancing `values` as elements are consumed
void print_nested(std::ostream& out, const float*& values, const Tensor::Shape& shape, size_t dim, size_t indent) {

    const std::string pad(indent, ' ');

    if (dim + 1 == shape.size()) {
        out << pad << '[';
        for (size_t i = 0; i < shape[dim]; ++i) {
            if (i != 0) {
                out << ", ";
            }
            out << *values++;
        }
        out << ']';
        return;
    }

    out << pad << "[\n";
    for (size_t i = 0; i < shape[dim]; ++i) {
        print_nested(out, values, shape, dim + 1, indent + 2);
        if (i + 1 != shape[dim]) {
            out << ',';
        }
        out << '\n';
    }
    out << pad << ']';
}

} // namespace

void Tensor::print() const {

    const Tensor src = contiguous();
    const float* values = src.data();

    // 0-d tensor: a single scalar
    if (shape_.empty()) {
        std::cout << values[0] << std::endl;
        return;
    }

    print_nested(std::cout, values, shape_, 0, 0);
    std::cout << std::endl;
}


// Autograd
// void Tensor::backward() {
//
// }
//
// void Tensor::zero_grad() {
//
// }
//
// Tensor Tensor::grad() const {
//
// }



std::ostream& operator<<(std::ostream& out, const Tensor::Shape& shape) {
    out << '[';
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << shape[i];
    }
    return out << ']';
}

Tensor::Shape flat_to_idx(size_t flat_idx, const Tensor::Shape& strides) {
    Tensor::Shape idx(strides.size());

    for (size_t d = 0; d < strides.size(); ++d) {

        idx[d] = flat_idx / strides[d];
        flat_idx %= strides[d];
    }

    return idx;
}



size_t numel(const Tensor::Shape& shape) {
    return std::accumulate(shape.begin(), shape.end(), size_t {1}, std::multiplies<size_t>());
}

