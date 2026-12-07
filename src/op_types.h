#pragma once

// Op enums only, with no project includes, so kernels (including future .cu files) can use them
// without pulling in tensor.h

// Elementwise, one input: out[i] = f(x[i])
enum class UnaryOp {
    NEG,      // -x
    ABS,      // |x|
    EXP,      // e^x
    LOG,      // ln(x)
    SQRT,     // sqrt(x)
    RECIP,    // 1 / x
    SIN,
    COS,
    TANH,
    SIGMOID,  // 1 / (1 + e^-x)
    RELU,     // max(x, 0)
};

// Elementwise, two inputs (broadcast to a common shape): out[i] = f(a[i], b[i])
enum class BinaryOp {
    ADD,
    SUB,
    MUL,
    DIV,
    POW,
    MAX,
    MIN,
    CMP_EQ,    // 1.0 if a == b else 0.0
    CMP_LT,   // 1.0 if a <  b else 0.0
};

// Change shape/strides/offset. Most are views over the same storage (no data copied)
enum class MovementOp {
    RESHAPE,  // same elements, new shape (view if contiguous, else copies)
    PERMUTE,  // reorder axes (transpose is a special case)
    EXPAND,   // broadcast size-1 dims to a larger size (stride 0)
    SHRINK,   // take a sub-range along each axis (slicing)
    PAD,      // add elements around each axis (allocates)
    FLIP,     // reverse along axes (negative stride or copy)
};
