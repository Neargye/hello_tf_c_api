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

#if defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 4190) // c_api.h declares TF_NewWhile with C linkage and a C++ return type.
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
  if (tensor == nullptr) {
    std::cout << "Failed to allocate tensor" << std::endl;
    return 1;
  }
  SCOPE_EXIT{ TF_DeleteTensor(tensor); };

  if (TF_TensorType(tensor) != TF_FLOAT) {
    std::cout << "Expected tensor type " << TF_FLOAT << " (TF_FLOAT), got " << TF_TensorType(tensor) << std::endl;
    return 2;
  }

  if (TF_NumDims(tensor) != static_cast<int>(dims.size())) {
    std::cout << "Expected " << dims.size() << " dimensions, got " << TF_NumDims(tensor) << std::endl;
    return 3;
  }

  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (TF_Dim(tensor, static_cast<int>(i)) != dims[i]) {
      std::cout << "Expected dimension " << i << " to be " << dims[i] << ", got " << TF_Dim(tensor, static_cast<int>(i)) << std::endl;
      return 4;
    }
  }

  if (TF_TensorElementCount(tensor) != static_cast<std::int64_t>(data.size()) || TF_TensorByteSize(tensor) != data_size) {
    std::cout << "Expected " << data.size() << " elements in " << data_size << " bytes, got "
              << TF_TensorElementCount(tensor) << " elements in " << TF_TensorByteSize(tensor) << " bytes" << std::endl;
    return 5;
  }

  auto tensor_data = static_cast<float*>(TF_TensorData(tensor));
  if (tensor_data == nullptr) {
    std::cout << "Expected tensor storage, got null data" << std::endl;
    return 6;
  }

  // TF_AllocateTensor leaves the contents uninitialized; fill them before running a graph.
  std::memcpy(tensor_data, data.data(), data_size);

  std::cout << "Tensor values: " << tensor_data[0] << ", " << tensor_data[1] << ", " << tensor_data[2] << ", " << tensor_data[3] << std::endl;
  std::cout << "Allocated tensor successfully" << std::endl;

  return 0;
}

#if defined(_MSC_VER)
#  pragma warning(pop)
#endif
