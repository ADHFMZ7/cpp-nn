#include "util.h"
#include "tensor.h"
#include <nlohmann/json.hpp>

#include <map>
#include <sstream>
#include <fstream>


std::map<std::string, Tensor> load_safetensors(const std::string& filename) {

    std::map<std::string, Tensor> tensors;

    // load 8 byte header
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open file: " + filename);
    }

    char header[8];
    file.read(header, 8);

    uint64_t json_length = *reinterpret_cast<uint64_t*>(header);

    file.seekg(8, std::ios::beg);

    std::string json_header(json_length, '\0');
    file.read(&json_header[0], json_length);

    nlohmann::json j = nlohmann::json::parse(json_header);

    size_t offset = 8 + json_length;
    size_t file_size = std::filesystem::file_size(filename);

    auto storage = Storage::from_file(filename, offset, file_size - offset, Device::CPU);
    std::cout << "Allocating storage with size " << file_size - offset << std::endl;

    for (auto& [key, value] : j.items()) {

        if (!value.contains("shape")) {
            continue;
        }

        size_t data_offset = value["data_offsets"][0].get<size_t>();

        // Only F32 is supported for now; refuse anything else rather than misread the bytes
        const std::string dtype_str = value["dtype"].get<std::string>();
        if (dtype_str != dtype_name(DType::F32)) {
            throw std::runtime_error("Unsupported dtype " + dtype_str + " for tensor " + key);
        }

        std::cout << "Creating tensor of shape " << shape_to_string(value["shape"]) << "at offset " << data_offset << std::endl;
        Tensor tensor {value["shape"].get<Tensor::Shape>(), storage, DType::F32, data_offset / itemsize(DType::F32)};

        tensors[key] = tensor;
    }

    // cleanup
    file.close();
    
    return tensors;
}


std::string shape_to_string(const Tensor::Shape& shape) {
    std::ostringstream oss;
    oss << shape;
    return oss.str();
}

Tensor::Shape contiguous_strides(const Tensor::Shape& shape) {

    // Build from the innermost dim outward; avoids dividing by a zero-sized dim
    Tensor::Shape strides(shape.size());
    size_t stride = 1;

    for (size_t d = shape.size(); d-- > 0;) {
        strides[d] = stride;
        stride *= shape[d];
    }

    return strides;
}

Tensor::Shape broadcast_shape(const Tensor::Shape& lhs, const Tensor::Shape& rhs) {

    Tensor::Shape out (std::max(lhs.size(), rhs.size()), 1);

    for (size_t i = 0; i < out.size(); ++i) {
        const size_t da = i < lhs.size() ? lhs[lhs.size() - 1 - i] : 1;
        const size_t db = i < rhs.size() ? rhs[rhs.size() - 1 - i] : 1;

        if (da != db && da != 1 && db != 1) {
            throw std::invalid_argument("Cannot broadcast " + shape_to_string(lhs) + " with " + shape_to_string(rhs));
        }

        out[out.size() - 1 - i] = std::max(da, db);
    }

    return out;
}

void next_index(Tensor::Shape& ix, const Tensor::Shape& shape) {
    for (size_t d = shape.size(); d-- > 0;) { 
        if (++ix[d] < shape[d]) {
            return;
        }
        ix[d] = 0;
    }
}

