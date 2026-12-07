#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

// For now we only support single precision floats
enum class DType : std::uint8_t {
    // F64,
    F32,
    // F16,
    // BF16,
    // I64,
    // I32,
    // I8,
    // U8,
    // Bool,
};

// Bytes per element
constexpr size_t itemsize(DType dtype) {
    switch (dtype) {
        // case DType::F64:  return 8;
        case DType::F32:  return 4;
        // case DType::F16:  return 2;
        // case DType::BF16: return 2;
        // case DType::I64:  return 8;
        // case DType::I32:  return 4;
        // case DType::I8:   return 1;
        // case DType::U8:   return 1;
        // case DType::Bool: return 1;
    }
    throw std::invalid_argument("Unknown dtype");
}

constexpr bool is_floating(DType dtype) {
    // return dtype == DType::F64 || dtype == DType::F32 || dtype == DType::F16 || dtype == DType::BF16;
    return dtype == DType::F32;
}

// Names match the dtype strings used in .safetensors headers
constexpr std::string_view dtype_name(DType dtype) {
    switch (dtype) {
        // case DType::F64:  return "F64";
        case DType::F32:  return "F32";
        // case DType::F16:  return "F16";
        // case DType::BF16: return "BF16";
        // case DType::I64:  return "I64";
        // case DType::I32:  return "I32";
        // case DType::I8:   return "I8";
        // case DType::U8:   return "U8";
        // case DType::Bool: return "BOOL";
    }
    throw std::invalid_argument("Unknown dtype");
}

// Inverse of dtype_name, e.g. for the "dtype" field of a .safetensors header
// inline DType dtype_from_name(std::string_view name) {
//     for (DType dtype : {DType::F64, DType::F32, DType::F16, DType::BF16, DType::I64,
//                         DType::I32, DType::I8, DType::U8, DType::Bool}) {
//         if (dtype_name(dtype) == name) {
//             return dtype;
//         }
//     }
//     throw std::invalid_argument("Unsupported dtype: " + std::string(name));
// }
