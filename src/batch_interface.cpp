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

#include "tf_utils.hpp"
#include <scope_guard.hpp>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };
  auto graph = tf_utils::LoadGraph("graph.pb", status);
  SCOPE_EXIT{ tf_utils::DeleteGraph(graph); };
  if (graph == nullptr) {
    std::cout << "Failed to load graph.pb: " << TF_Message(status) << std::endl;
    return 1;
  }

  const std::vector<std::int64_t> input_dims = {2, 5, 12}; // batch 2

  const std::vector<float> input_vals_1 = {
    -0.4809832f, -0.3770838f, 0.1743573f, 0.7720509f, -0.4064746f, 0.0116595f, 0.0051413f, 0.9135732f, 0.7197526f, -0.0400658f, 0.1180671f, -0.6829428f,
    -0.4810135f, -0.3772099f, 0.1745346f, 0.7719303f, -0.4066443f, 0.0114614f, 0.0051195f, 0.9135003f, 0.7196983f, -0.0400035f, 0.1178188f, -0.6830465f,
    -0.4809143f, -0.3773398f, 0.1746384f, 0.7719052f, -0.4067171f, 0.0111654f, 0.0054433f, 0.9134697f, 0.7192584f, -0.0399981f, 0.1177435f, -0.6835230f,
    -0.4808300f, -0.3774327f, 0.1748246f, 0.7718700f, -0.4070232f, 0.0109549f, 0.0059128f, 0.9133330f, 0.7188759f, -0.0398740f, 0.1181437f, -0.6838635f,
    -0.4807833f, -0.3775733f, 0.1748378f, 0.7718275f, -0.4073670f, 0.0107582f, 0.0062978f, 0.9131795f, 0.7187147f, -0.0394935f, 0.1184392f, -0.6840039f,
  };
  const std::vector<float> input_vals_2 = {
    -0.5807833f, -0.3775733f, 0.1748378f, 0.7718275f, -0.4073670f, 0.0107582f, 0.0062978f, 0.9131795f, 0.7187147f, -0.0394935f, 0.1184392f, -0.6840039f,
    -0.5809832f, -0.3770838f, 0.1743573f, 0.7720509f, -0.4064746f, 0.0116595f, 0.0051413f, 0.9135732f, 0.7197526f, -0.0400658f, 0.1180671f, -0.6829428f,
    -0.5810135f, -0.3772099f, 0.1745346f, 0.7719303f, -0.4066443f, 0.0114614f, 0.0051195f, 0.9135003f, 0.7196983f, -0.0400035f, 0.1178188f, -0.6830465f,
    -0.5809143f, -0.3773398f, 0.1746384f, 0.7719052f, -0.4067171f, 0.0111654f, 0.0054433f, 0.9134697f, 0.7192584f, -0.0399981f, 0.1177435f, -0.6835230f,
    -0.5808300f, -0.3774327f, 0.1748246f, 0.7718700f, -0.4070232f, 0.0109549f, 0.0059128f, 0.9133330f, 0.7188759f, -0.0398740f, 0.1181437f, -0.6838635f,
  };

  std::vector<float> input_vals_batch;
  input_vals_batch.reserve(input_vals_1.size() + input_vals_2.size());
  input_vals_batch.insert(input_vals_batch.end(), input_vals_1.begin(), input_vals_1.end());
  input_vals_batch.insert(input_vals_batch.end(), input_vals_2.begin(), input_vals_2.end());

  const std::vector<TF_Output> input_ops = {{TF_GraphOperationByName(graph, "input_4"), 0}};
  if (input_ops[0].oper == nullptr) {
    std::cout << "Failed to find input operation" << std::endl;
    return 3;
  }

  const std::vector<TF_Tensor*> input_tensors = {tf_utils::CreateTensor(TF_FLOAT, input_dims, input_vals_batch)};
  SCOPE_EXIT{ tf_utils::DeleteTensors(input_tensors); };
  if (input_tensors[0] == nullptr) {
    std::cout << "Failed to create input tensor" << std::endl;
    return 4;
  }

  const std::vector<TF_Output> out_ops = {{TF_GraphOperationByName(graph, "output_node0"), 0}};
  if (out_ops[0].oper == nullptr) {
    std::cout << "Failed to find output operation" << std::endl;
    return 5;
  }

  std::vector<TF_Tensor*> output_tensors = {nullptr};
  SCOPE_EXIT{ tf_utils::DeleteTensors(output_tensors); };

  auto session = tf_utils::CreateSession(graph, status);
  SCOPE_EXIT{ tf_utils::DeleteSession(session); };
  if (session == nullptr) {
    std::cout << "Failed to create session: " << TF_Message(status) << std::endl;
    return 2;
  }

  const auto code = tf_utils::RunSession(session, input_ops, input_tensors, out_ops, output_tensors, status);
  if (code != TF_OK) {
    std::cout << "Failed to run session: " << TF_Message(status) << std::endl;
    return code;
  }

  auto* output_tensor = output_tensors[0];
  const auto rank = TF_NumDims(output_tensor);
  if (rank != 2 || TF_Dim(output_tensor, 0) != input_dims[0] || TF_Dim(output_tensor, 1) != 4) {
    std::cout << "Expected output shape [" << input_dims[0] << ", 4], got [";
    for (int i = 0; i < rank; ++i) {
      std::cout << (i == 0 ? "" : ", ") << TF_Dim(output_tensor, i);
    }
    std::cout << "]" << std::endl;
    return 6;
  }

  std::vector<float> result;
  if (tf_utils::GetTensorData(output_tensor, result, status) != TF_OK) {
    std::cout << "Failed to read output tensor: " << TF_Message(status) << std::endl;
    return 6;
  }
  std::cout << "Batch size: " << TF_Dim(output_tensor, 0) << std::endl;
  std::cout << "Output values 1: " << result[0] << ", " << result[1] << ", " << result[2] << ", " << result[3] << std::endl;
  std::cout << "Output values 2: " << result[4] << ", " << result[5] << ", " << result[6] << ", " << result[7] << std::endl;

  return 0;
}
