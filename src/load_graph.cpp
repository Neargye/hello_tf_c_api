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
#  pragma warning(disable : 4190)
#endif

#include <tensorflow/c/c_api.h> // TensorFlow C API header.
#include <scope_guard.hpp>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <system_error>

int main() {
  std::error_code error;
  if (!std::filesystem::is_regular_file("graph.pb", error)) {
    std::cout << "Cannot open graph.pb as a regular file" << std::endl;
    return 1;
  }
  std::ifstream file("graph.pb", std::ios::binary | std::ios::ate);
  const std::streamoff length = file.tellg();
  if (length <= 0 || static_cast<std::uintmax_t>(length) > (std::numeric_limits<std::size_t>::max)() ||
      length > (std::numeric_limits<std::streamsize>::max)()) {
    std::cout << "Cannot read graph.pb or its size is invalid" << std::endl;
    return 1;
  }
  const auto size = static_cast<std::size_t>(length);
  std::unique_ptr<char[]> bytes(new (std::nothrow) char[size]);
  if (!bytes || !file.seekg(0) || !file.read(bytes.get(), static_cast<std::streamsize>(size))) {
    std::cout << "Failed to read graph.pb" << std::endl;
    return 1;
  }

  // Import borrows the bytes for the duration of the call.
  const TF_Buffer buffer{bytes.get(), size, nullptr};
  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };
  auto graph = TF_NewGraph();
  SCOPE_EXIT{ TF_DeleteGraph(graph); };
  auto opts = TF_NewImportGraphDefOptions();

  TF_GraphImportGraphDef(graph, &buffer, opts, status);
  TF_DeleteImportGraphDefOptions(opts);

  if (TF_GetCode(status) != TF_OK) {
    std::cout << "Failed to import GraphDef: " << TF_Message(status) << std::endl;
    return 2;
  }

  std::cout << "Loaded graph successfully" << std::endl;

  return 0;
}

#if defined(_MSC_VER)
#  pragma warning(pop)
#endif
