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
// THE SOFTWARE  IS PROVIDED "AS  IS", WITHOUT WARRANTY  OF  ANY KIND, EXPRESS OR
// IMPLIED,  INCLUDING BUT  NOT  LIMITED TO  THE  WARRANTIES OF  MERCHANTABILITY,
// FITNESS FOR  A PARTICULAR PURPOSE AND  NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS  OR COPYRIGHT  HOLDERS  BE  LIABLE FOR  ANY  CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF  CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE  OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "tf_utils.hpp"
#include <scope_guard.hpp>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
  // Two rows of three strings, stored as TF_TString elements in row-major order.
  const std::vector<std::int64_t> dims = {2, 3};
  const std::vector<std::string> tokens = {
    "hello", "tensorflow", "c-api",
    "string", "tensor", "example",
  };

  auto tensor = tf_utils::CreateStringTensor(dims, tokens);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };
  if (tensor == nullptr) {
    std::cout << "Failed to create string tensor" << std::endl;
    return 1;
  }

  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    std::string value;
    if (tf_utils::GetStringTensorElement(tensor, i, value, status) != TF_OK) {
      std::cout << "Failed to read string element " << i << ": " << TF_Message(status) << std::endl;
      return 2;
    }
    if (value != tokens[i]) {
      std::cout << "Expected element " << i << " to be \"" << tokens[i] << "\", got \"" << value << "\"" << std::endl;
      return 3;
    }

    std::cout << "Element " << i << ": " << value << " (len = " << value.size() << ")" << std::endl;
  }

  std::cout << "Created string tensor successfully" << std::endl;

  return 0;
}
