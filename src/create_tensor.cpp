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
#  pragma warning(disable : 4324) // Matrix is padded to its alignment on purpose.
#endif

#include <tensorflow/c/c_api.h> // TensorFlow C API header.
#include <scope_guard.hpp>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

namespace {

// TF_NewTensor uses a buffer in place only when it meets TF_TensorDefaultAlignment() (64 bytes on x86-64).
// With weaker alignment, it copies the data and calls the deallocator immediately.
struct alignas(64) Matrix {
  float values[4];
};

// TensorFlow passes deallocator_arg back unchanged; here it points to a flag in main.
void DeallocateTensor(void* data, std::size_t, void* deallocator_arg) {
  delete static_cast<Matrix*>(data);
  *static_cast<bool*>(deallocator_arg) = true;
  std::cout << "Deallocated tensor" << std::endl;
}

} // namespace

int main() {
  const std::vector<std::int64_t> dims = {2, 2};
  const std::vector<float> vals = {1.0f, 2.0f, 3.0f, 4.0f};
  const auto data_size = vals.size() * sizeof(float);

  auto data = std::make_unique<Matrix>();
  std::copy(vals.begin(), vals.end(), data->values);

  auto* buffer = data->values;
  bool deallocated = false; // Outlives the tensor, which is deleted by the SCOPE_EXIT below.
  auto tensor = TF_NewTensor(TF_FLOAT,
                             dims.data(), static_cast<int>(dims.size()),
                             data.release(), data_size, // TensorFlow owns the buffer even on failure.
                             DeallocateTensor, &deallocated);

  if (tensor == nullptr) {
    std::cout << "Failed to create tensor" << std::endl;
    return 1;
  }
  SCOPE_EXIT{ TF_DeleteTensor(tensor); };

  if (TF_TensorData(tensor) != buffer || deallocated) {
    std::cout << "Expected TensorFlow to use the buffer in place, got a copy" << std::endl;
    return 2;
  }

  if (TF_TensorType(tensor) != TF_FLOAT) {
    std::cout << "Expected tensor type " << TF_FLOAT << " (TF_FLOAT), got " << TF_TensorType(tensor) << std::endl;
    return 3;
  }

  if (TF_NumDims(tensor) != static_cast<int>(dims.size())) {
    std::cout << "Expected " << dims.size() << " dimensions, got " << TF_NumDims(tensor) << std::endl;
    return 4;
  }

  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (TF_Dim(tensor, static_cast<int>(i)) != dims[i]) {
      std::cout << "Expected dimension " << i << " to be " << dims[i] << ", got " << TF_Dim(tensor, static_cast<int>(i)) << std::endl;
      return 5;
    }
  }

  if (TF_TensorElementCount(tensor) != static_cast<std::int64_t>(vals.size()) || TF_TensorByteSize(tensor) != data_size) {
    std::cout << "Expected " << vals.size() << " elements in " << data_size << " bytes, got "
              << TF_TensorElementCount(tensor) << " elements in " << TF_TensorByteSize(tensor) << " bytes" << std::endl;
    return 6;
  }

  // The tensor data is the buffer checked above, so it is not null.
  const auto tensor_data = static_cast<const float*>(TF_TensorData(tensor));
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (tensor_data[i] != vals[i]) {
      std::cout << "Expected element " << i << " to be " << vals[i] << ", got " << tensor_data[i] << std::endl;
      return 7;
    }
  }

  std::cout << "Created tensor successfully" << std::endl;

  return 0;
}

#if defined(_MSC_VER)
#  pragma warning(pop)
#endif
