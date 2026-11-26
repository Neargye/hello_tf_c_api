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
// AUTHORS  OR COPYRIGHT  HOLDERS  BE  LIABLE FOR  ANY  CLAIM, DAMAGES OR OTHER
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

  const auto input = TF_Output{TF_GraphOperationByName(graph, "input_4"), 0};
  if (input.oper == nullptr) {
    std::cout << "Failed to find input operation: input_4" << std::endl;
    return 2;
  }

  const auto output = TF_Output{TF_GraphOperationByName(graph, "output_node0"), 0};
  if (output.oper == nullptr) {
    std::cout << "Failed to find output operation: output_node0" << std::endl;
    return 3;
  }

  auto session = tf_utils::CreateSession(graph, status);
  SCOPE_EXIT{ tf_utils::DeleteSession(session); };
  if (session == nullptr) {
    std::cout << "Failed to create session: " << TF_Message(status) << std::endl;
    return 4;
  }

  constexpr int iterations = 10;
  const std::vector<std::int64_t> input_dims = {1, 5, 12};
  std::vector<float> input_values(1 * 5 * 12); // One value per element of input_dims.
  auto input_tensor = tf_utils::AllocateTensor(TF_FLOAT, input_dims);
  SCOPE_EXIT{ tf_utils::DeleteTensor(input_tensor); };
  if (input_tensor == nullptr) {
    std::cout << "Failed to create input tensor" << std::endl;
    return 5;
  }

  const std::vector<TF_Output> inputs = {input};
  const std::vector<TF_Tensor*> input_tensors = {input_tensor};
  const std::vector<TF_Output> outputs = {output};

  std::vector<TF_Tensor*> output_tensors(1, nullptr);
  std::vector<float> last_result;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    for (std::size_t i = 0; i < input_values.size(); ++i) {
      input_values[i] = static_cast<float>(iteration) + static_cast<float>(i) / 100.0f;
    }

    if (!tf_utils::SetTensorData(input_tensor, input_values)) {
      std::cout << "Failed to update input tensor" << std::endl;
      return 6;
    }

    SCOPE_EXIT{ tf_utils::DeleteTensors(output_tensors); };

    const auto code = tf_utils::RunSession(session, inputs, input_tensors, outputs, output_tensors, status);
    if (code != TF_OK) {
      std::cout << "Failed to run session: " << TF_Message(status) << std::endl;
      return 7;
    }

    if (tf_utils::GetTensorData(output_tensors[0], last_result, status) != TF_OK) {
      std::cout << "Failed to read output tensor: " << TF_Message(status) << std::endl;
      return 8;
    }
    if (last_result.size() != 4) {
      std::cout << "Expected 4 output values, got " << last_result.size() << std::endl;
      return 9;
    }
  }

  std::cout << "Ran repeated inference " << iterations << " times" << std::endl;
  std::cout << "Last output values: " << last_result[0] << ", " << last_result[1] << ", " << last_result[2] << ", " << last_result[3] << std::endl;

  return 0;
}
