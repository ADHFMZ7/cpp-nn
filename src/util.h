#pragma once

#include "tensor.h"
#include <map>
#include <fstream>
#include <iostream>

std::map<std::string, Tensor> load_safetensors(const std::string& filename);

std::string shape_to_string(const Tensor::Shape& shape);

Tensor::Shape contiguous_strides(const Tensor::Shape& shape);

Tensor::Shape broadcast_shape(const Tensor::Shape& lhs, const Tensor::Shape& rhs);

void next_index(Tensor::Shape& ix, const Tensor::Shape& shape);
