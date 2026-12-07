#pragma once

#include "tensor.h"
#include "op_types.h"


Tensor unary_op(UnaryOp op, const Tensor& tensor);
Tensor binary_op(BinaryOp op, const Tensor& lhs, const Tensor& rhs);

// TODO: Movement ops will be separated later. Requires args as well
Tensor movement_op(MovementOp op, const Tensor& tensor);