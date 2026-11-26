// Licensed under the MIT License <http://opensource.org/licenses/MIT>.
// SPDX-License-Identifier: MIT
// Copyright (c) 2018 - 2026 Daniil Goncharov <neargye@gmail.com>.
//
// Permission is hereby  granted, free of charge, to any  person obtaining a copy
// of this software and associated  documentation files (the "Software"), to deal
// in the Software  without restriction, including without  limitation the rights
// to  use, copy,  modify, merge,  publish, distribute,  sublicense, and/or  sell
// copies  of  the Software,  and  to  permit persons  to  whom  the Software  is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE  IS PROVIDED "AS  IS", WITHOUT WARRANTY  OF ANY KIND,  EXPRESS OR
// IMPLIED,  INCLUDING BUT  NOT  LIMITED TO  THE  WARRANTIES OF  MERCHANTABILITY,
// FITNESS FOR  A PARTICULAR PURPOSE AND  NONINFRINGEMENT. IN NO EVENT  SHALL THE
// AUTHORS  OR COPYRIGHT  HOLDERS  BE  LIABLE FOR  ANY  CLAIM,  DAMAGES OR  OTHER
// LIABILITY, WHETHER IN AN ACTION OF  CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE  OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#if defined(_MSC_VER) && !defined(COMPILER_MSVC)
#  define COMPILER_MSVC // Set MSVC visibility of exported symbols in the shared library.
#endif

#if defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 4996)
#  pragma warning(disable : 4190)
#endif

#include <tensorflow/c/c_api.h> // TensorFlow C API header.
#include <scope_guard.hpp>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

int main() {
  const std::vector<std::int64_t> dims = {2, 2};
  const std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  const auto data_size = data.size() * sizeof(float);

  auto tensor = TF_AllocateTensor(TF_FLOAT, dims.data(), static_cast<int>(dims.size()), data_size);
  SCOPE_EXIT{ TF_DeleteTensor(tensor); };

  if (tensor == nullptr) {
    std::cout << "Failed to create tensor" << std::endl;
    return 1;
  }

  if (TF_TensorType(tensor) != TF_FLOAT) {
    std::cout << "Unexpected tensor type" << std::endl;
    return 2;
  }

  if (TF_NumDims(tensor) != static_cast<int>(dims.size())) {
    std::cout << "Unexpected number of dimensions" << std::endl;
    return 3;
  }

  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (TF_Dim(tensor, static_cast<int>(i)) != dims[i]) {
      std::cout << "Unexpected dimension size for dim: " << i << std::endl;
      return 4;
    }
  }

  if (TF_TensorElementCount(tensor) != static_cast<std::int64_t>(data.size()) || TF_TensorByteSize(tensor) != data_size) {
    std::cout << "Tensor shape and data size do not match" << std::endl;
    return 5;
  }

  auto tensor_data = static_cast<float*>(TF_TensorData(tensor));

  if (tensor_data == nullptr) {
    std::cout << "Tensor data is null" << std::endl;
    return 6;
  }

  std::memcpy(tensor_data, data.data(), data_size);
  for (std::size_t i = 0; i < data.size(); ++i) {
    if (tensor_data[i] != data[i]) {
      std::cout << "Element: " << i << " does not match" << std::endl;
      return 7;
    }
  }

  std::cout << "Allocated tensor successfully" << std::endl;

  return 0;
}

#if defined(_MSC_VER)
#  pragma warning(pop)
#endif
