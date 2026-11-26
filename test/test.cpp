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

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#if defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 4190)
#endif

#include <tensorflow/c/c_api.h> // TensorFlow C API header.

#if defined(_MSC_VER)
#  pragma warning(pop)
#endif

#include "tf_utils.hpp"
#include <scope_guard.hpp>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

template <typename T>
void CheckTensorValues(const TF_Tensor* tensor, const std::vector<T>& expected) {
  std::vector<T> actual;
  REQUIRE(tf_utils::GetTensorData(tensor, actual) == TF_OK);
  CHECK(actual == expected);
}

bool MessageContains(const TF_Status* status, std::string_view text) {
  return std::string_view(TF_Message(status)).find(text) != std::string_view::npos;
}

// Overwrites any earlier result so that a following status check observes only the call under test.
// Use Reset(status) before a call expected to fail and Reset(status, TF_INVALID_ARGUMENT) before one expected to succeed.
TF_Status* Reset(TF_Status* status, TF_Code code = TF_OK) {
  TF_SetStatus(status, code, code == TF_OK ? "" : "previous error");
  return status;
}

// Owns the status, graph and optional session of a test that builds its own graph.
struct GraphFixture {
  TF_Status* status = TF_NewStatus();
  TF_Graph* graph = TF_NewGraph();
  TF_Session* session = nullptr;

  GraphFixture() = default;
  GraphFixture(const GraphFixture&) = delete;
  GraphFixture& operator=(const GraphFixture&) = delete;

  ~GraphFixture() {
    tf_utils::DeleteSession(session);
    TF_DeleteGraph(graph);
    TF_DeleteStatus(status);
  }

  void StartSession() {
    session = tf_utils::CreateSession(graph, status);
    INFO(TF_Message(status));
    REQUIRE(session != nullptr);
  }
};

TF_Operation* FinishOperation(TF_OperationDescription* desc, TF_Status* status) {
  auto oper = TF_FinishOperation(desc, status);
  INFO(TF_Message(status));
  REQUIRE(TF_GetCode(status) == TF_OK);
  REQUIRE(oper != nullptr);
  return oper;
}

TF_Operation* AddPlaceholder(TF_Graph* graph, const char* name, TF_DataType data_type, TF_Status* status) {
  auto desc = TF_NewOperation(graph, "Placeholder", name);
  TF_SetAttrType(desc, "dtype", data_type);

  return FinishOperation(desc, status);
}

TF_Operation* AddIdentity(TF_Graph* graph, const char* name, TF_Output input, TF_DataType data_type, TF_Status* status) {
  auto desc = TF_NewOperation(graph, "Identity", name);
  TF_SetAttrType(desc, "T", data_type);
  TF_AddInput(desc, input);

  return FinishOperation(desc, status);
}

TF_Operation* AddFloatConst(TF_Graph* graph, const char* name, float value, TF_Status* status) {
  auto tensor = tf_utils::CreateTensor({}, std::vector<float>{value});
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };
  REQUIRE(tensor != nullptr);

  auto desc = TF_NewOperation(graph, "Const", name);
  TF_SetAttrType(desc, "dtype", TF_FLOAT);
  TF_SetAttrTensor(desc, "value", tensor, status);
  if (TF_GetCode(status) != TF_OK) {
    // The description must still be finished; keep the TF_SetAttrTensor error in status.
    auto cleanup_status = TF_NewStatus();
    TF_FinishOperation(desc, cleanup_status);
    TF_DeleteStatus(cleanup_status);
    FAIL("TF_SetAttrTensor failed: " << TF_Message(status));
  }

  return FinishOperation(desc, status);
}

TF_Operation* AddNoOp(TF_Graph* graph, const char* name, TF_Status* status) {
  auto desc = TF_NewOperation(graph, "NoOp", name);

  return FinishOperation(desc, status);
}

TF_Operation* AddStringVariable(TF_Graph* graph, const char* name, TF_Status* status) {
  auto desc = TF_NewOperation(graph, "VarHandleOp", name);
  TF_SetAttrType(desc, "dtype", TF_STRING);
  TF_SetAttrShape(desc, "shape", nullptr, 0);

  return FinishOperation(desc, status);
}

TF_Operation* AddStringAssign(TF_Graph* graph, const char* name, TF_Output variable, TF_Output value, TF_Status* status) {
  auto desc = TF_NewOperation(graph, "AssignVariableOp", name);
  TF_AddInput(desc, variable);
  TF_AddInput(desc, value);
  TF_SetAttrType(desc, "dtype", TF_STRING);

  return FinishOperation(desc, status);
}

TF_Operation* AddReadStringVariable(TF_Graph* graph, const char* name, TF_Output variable, TF_Status* status) {
  auto desc = TF_NewOperation(graph, "ReadVariableOp", name);
  TF_AddInput(desc, variable);
  TF_SetAttrType(desc, "dtype", TF_STRING);

  return FinishOperation(desc, status);
}

} // namespace

TEST_CASE("Hello TF C API") {
  CHECK(std::string(TF_Version()) == HELLO_TF_EXPECTED_VERSION);
}

TEST_CASE("Repeated inference with reused input and output slots matches fresh sessions") {
  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };
  INFO(TF_Message(status));
  auto graph = tf_utils::LoadGraph("graph.pb", status);
  SCOPE_EXIT{ tf_utils::DeleteGraph(graph); };
  REQUIRE(graph != nullptr);
  const TF_Output input{TF_GraphOperationByName(graph, "input_4"), 0};
  const TF_Output output{TF_GraphOperationByName(graph, "output_node0"), 0};
  REQUIRE(input.oper != nullptr);
  REQUIRE(output.oper != nullptr);
  auto session = tf_utils::CreateSession(graph, status);
  SCOPE_EXIT{ tf_utils::DeleteSession(session); };
  REQUIRE(session != nullptr);

  const std::vector<std::int64_t> dims{1, 5, 12};
  std::vector<float> values(60);
  auto tensor = tf_utils::AllocateTensor(TF_FLOAT, dims);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };
  REQUIRE(tensor != nullptr);
  std::vector<TF_Tensor*> outputs(1, nullptr);
  for (int iteration = 0; iteration < 10; ++iteration) {
    CAPTURE(iteration);
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = static_cast<float>(iteration) + static_cast<float>(i) / 100.0f;
    }
    REQUIRE(tf_utils::SetTensorData(tensor, values));
    REQUIRE(outputs[0] == nullptr);
    SCOPE_EXIT{ tf_utils::DeleteTensors(outputs); };
    REQUIRE(tf_utils::RunSession(session, &input, &tensor, 1, &output, outputs.data(), 1, status) == TF_OK);

    auto fresh_session = tf_utils::CreateSession(graph, status);
    SCOPE_EXIT{ tf_utils::DeleteSession(fresh_session); };
    REQUIRE(fresh_session != nullptr);
    auto fresh_tensor = tf_utils::CreateTensor(dims, values);
    SCOPE_EXIT{ tf_utils::DeleteTensor(fresh_tensor); };
    REQUIRE(fresh_tensor != nullptr);
    TF_Tensor* fresh_output = nullptr;
    SCOPE_EXIT{ tf_utils::DeleteTensor(fresh_output); };
    REQUIRE(tf_utils::RunSession(fresh_session, &input, &fresh_tensor, 1, &output, &fresh_output, 1, status) == TF_OK);
    std::vector<float> actual;
    std::vector<float> expected;
    REQUIRE(tf_utils::GetTensorData(outputs[0], actual, status) == TF_OK);
    REQUIRE(tf_utils::GetTensorData(fresh_output, expected, status) == TF_OK);
    REQUIRE(actual.size() == 4);
    REQUIRE(expected.size() == actual.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
      CAPTURE(i);
      CHECK(actual[i] == doctest::Approx(expected[i]).epsilon(1.0e-5));
    }
  }
}

TEST_CASE("DataTypeToString recognizes current low-precision C API types") {
  const struct {
    TF_DataType type;
    const char* name;
  } types[] = {
    {TF_FLOAT8_E5M2, "TF_FLOAT8_E5M2"},
    {TF_FLOAT8_E4M3FN, "TF_FLOAT8_E4M3FN"},
    {TF_FLOAT8_E4M3FNUZ, "TF_FLOAT8_E4M3FNUZ"},
    {TF_FLOAT8_E4M3B11FNUZ, "TF_FLOAT8_E4M3B11FNUZ"},
    {TF_FLOAT8_E5M2FNUZ, "TF_FLOAT8_E5M2FNUZ"},
    {TF_INT4, "TF_INT4"},
    {TF_UINT4, "TF_UINT4"},
    {TF_INT2, "TF_INT2"},
    {TF_UINT2, "TF_UINT2"},
    {TF_FLOAT4_E2M1FN, "TF_FLOAT4_E2M1FN"},
  };
  for (const auto& type : types) {
    CHECK(std::string(tf_utils::DataTypeToString(type.type)) == type.name);
  }
  CHECK(std::string(tf_utils::DataTypeToString(static_cast<TF_DataType>(0))) == "Unknown");
  CHECK(std::string(tf_utils::DataTypeToString(TF_COMPLEX)) == "TF_COMPLEX64");
}

TEST_CASE("CreateTensor copies numeric data") {
  const std::vector<std::int64_t> dims = {2, 2};
  const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};

  auto tensor = tf_utils::CreateTensor(dims, values);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };

  REQUIRE(tensor != nullptr);
  CHECK(TF_TensorType(tensor) == TF_FLOAT);
  REQUIRE(TF_NumDims(tensor) == static_cast<int>(dims.size()));
  CHECK(TF_Dim(tensor, 0) == dims[0]);
  CHECK(TF_Dim(tensor, 1) == dims[1]);
  CHECK(TF_TensorByteSize(tensor) == values.size() * sizeof(float));
  CheckTensorValues(tensor, values);
}

TEST_CASE("CreateTensor infers numeric types and rejects invalid byte sizes") {
  const std::vector<std::int64_t> dims = {2};
  const std::vector<std::int32_t> int_values = {1, 2};
  const std::vector<float> short_values = {1.0f};
  const std::vector<float> long_values = {1.0f, 2.0f, 3.0f};

  CHECK(tf_utils::CreateTensor(TF_FLOAT, dims.data(), dims.size(), short_values.data(), short_values.size() * sizeof(float)) == nullptr);
  CHECK(tf_utils::CreateTensor(TF_FLOAT, dims.data(), dims.size(), long_values.data(), long_values.size() * sizeof(float)) == nullptr);
  CHECK(tf_utils::CreateTensor(TF_STRING, dims.data(), dims.size(), nullptr, 0) == nullptr);
  CHECK(tf_utils::AllocateTensor(TF_STRING, dims) == nullptr);

  auto inferred = tf_utils::CreateTensor(dims, int_values);
  SCOPE_EXIT{ tf_utils::DeleteTensor(inferred); };
  REQUIRE(inferred != nullptr);
  CHECK(TF_TensorType(inferred) == TF_INT32);
  CheckTensorValues(inferred, int_values);
  CHECK(tf_utils::CreateTensor(dims, short_values) == nullptr);
}

TEST_CASE("CreateTensor accepts null source data only for empty tensors") {
  const std::int64_t dim = 1;
  auto invalid = tf_utils::CreateTensor(TF_FLOAT, &dim, 1, nullptr, sizeof(float));
  SCOPE_EXIT{ tf_utils::DeleteTensor(invalid); };
  CHECK(invalid == nullptr);

  const std::int64_t empty_dim = 0;
  auto empty = tf_utils::CreateTensor(TF_FLOAT, &empty_dim, 1, nullptr, 0);
  SCOPE_EXIT{ tf_utils::DeleteTensor(empty); };
  REQUIRE(empty != nullptr);
  CHECK(TF_TensorElementCount(empty) == 0);
  CHECK(TF_TensorByteSize(empty) == 0);
}

TEST_CASE("SetTensorData validates null tensors and updates tensor data") {
  const std::vector<std::int64_t> dims = {3};
  const std::vector<std::int32_t> values = {7, 8, 9};
  const std::vector<std::int32_t> short_values = {1, 2};
  const std::vector<float> wrong_type_values = {1.0f, 2.0f, 3.0f};

  CHECK_FALSE(tf_utils::SetTensorData(nullptr, values.data(), values.size() * sizeof(std::int32_t)));

  auto tensor = tf_utils::AllocateTensor(TF_INT32, dims);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };

  REQUIRE(tensor != nullptr);
  CHECK(tf_utils::SetTensorData(tensor, values.data(), values.size() * sizeof(std::int32_t)));
  CheckTensorValues(tensor, values);
  CHECK(tf_utils::SetTensorData(tensor, TF_TensorData(tensor), TF_TensorByteSize(tensor)));
  CheckTensorValues(tensor, values);
  CHECK_FALSE(tf_utils::SetTensorData(tensor, short_values));
  CHECK_FALSE(tf_utils::SetTensorData(tensor, wrong_type_values));
  CheckTensorValues(tensor, values);
}

TEST_CASE("SetTensorData writes logical elements without overwriting padding") {
  const std::int64_t dim = 2;
  const std::vector<float> values = {7.0f, 8.0f};
  const auto logical_bytes = values.size() * sizeof(float);
  const auto buffer_bytes = logical_bytes + 1;
  auto tensor = TF_AllocateTensor(TF_FLOAT, &dim, 1, buffer_bytes);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };
  REQUIRE(tensor != nullptr);
  auto* buffer = static_cast<unsigned char*>(TF_TensorData(tensor));
  REQUIRE(buffer != nullptr);
  std::memset(buffer, 0x5a, buffer_bytes);

  CHECK(tf_utils::SetTensorData(tensor, values));
  CheckTensorValues(tensor, values);
  CHECK(buffer[logical_bytes] == 0x5a);
  CHECK_FALSE(tf_utils::SetTensorData(tensor, buffer, buffer_bytes));
  CHECK_FALSE(tf_utils::SetTensorData(tensor, nullptr, logical_bytes));

  // TF_SetShape can change the logical size without resizing the data buffer.
  const std::int64_t larger_dim = 3;
  TF_SetShape(tensor, &larger_dim, 1);
  CHECK_FALSE(tf_utils::SetTensorData(tensor, buffer, buffer_bytes));
  CHECK(buffer[logical_bytes] == 0x5a);

  const std::int64_t empty_dim = 0;
  TF_SetShape(tensor, &empty_dim, 1);
  CHECK(tf_utils::SetTensorData(tensor, std::vector<float>{}));
  CHECK(tf_utils::SetTensorData(tensor, nullptr, 0));
  CHECK(buffer[logical_bytes] == 0x5a);
}

TEST_CASE("GetTensorData rejects mismatched tensor value types") {
  const std::vector<std::int64_t> dims = {2};
  const std::vector<float> values = {1.0f, 2.0f};

  auto tensor = tf_utils::CreateTensor(dims, values);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };

  REQUIRE(tensor != nullptr);
  CheckTensorValues(tensor, values);

  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };
  std::vector<std::int32_t> wrong_type = {99};
  CHECK(tf_utils::GetTensorData(tensor, wrong_type, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
  CHECK(std::string(TF_Message(status)).size() > 0);
  CHECK(wrong_type == std::vector<std::int32_t>{99});
  std::vector<float> result = {99.0f};
  CHECK(tf_utils::GetTensorData(nullptr, result) == TF_INVALID_ARGUMENT);
  CHECK(result == std::vector<float>{99.0f});
  CHECK(tf_utils::GetTensorData(tensor, result, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  CHECK(result == values);
}

TEST_CASE("Numeric readers use the tensor shape instead of padded buffer size") {
  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };
  const float value = 42.0f;
  for (const std::size_t byte_size : {sizeof(float) + 1, 2 * sizeof(float)}) {
    for (const std::int64_t dim : {0, 1}) {
      CAPTURE(byte_size);
      CAPTURE(dim);
      auto tensor = TF_AllocateTensor(TF_FLOAT, &dim, 1, byte_size);
      SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };
      REQUIRE(tensor != nullptr);
      REQUIRE(TF_TensorData(tensor) != nullptr);
      std::memset(TF_TensorData(tensor), 0, byte_size);
      std::memcpy(TF_TensorData(tensor), &value, sizeof(value));
      const auto expected = dim == 0 ? std::vector<float>{} : std::vector<float>{value};
      std::vector<float> result = {99.0f};
      CHECK(tf_utils::GetTensorData(tensor, result, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
      CHECK(TF_GetCode(status) == TF_OK);
      CHECK(result == expected);
    }
  }

  auto scalar = TF_AllocateTensor(TF_FLOAT, nullptr, 0, 2 * sizeof(float));
  SCOPE_EXIT{ tf_utils::DeleteTensor(scalar); };
  REQUIRE(scalar != nullptr);
  REQUIRE(TF_TensorData(scalar) != nullptr);
  std::memset(TF_TensorData(scalar), 0, 2 * sizeof(float));
  std::memcpy(TF_TensorData(scalar), &value, sizeof(value));
  CheckTensorValues(scalar, std::vector<float>{value});
}

TEST_CASE("String readers validate logical element counts and buffer capacity") {
  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };
  // Two initialized strings in storage; vary the logical shape independently.
  for (const std::int64_t dim : {0, 1, 3}) {
    CAPTURE(dim);
    TF_TString storage[2];
    TF_StringInit(&storage[0]);
    TF_StringInit(&storage[1]);
    SCOPE_EXIT{
      TF_StringDealloc(&storage[0]);
      TF_StringDealloc(&storage[1]);
    };
    TF_StringCopy(&storage[0], "value", 5);
    TF_StringCopy(&storage[1], "padding", 7);
    auto tensor = TF_NewTensor(TF_STRING, &dim, 1, storage, sizeof(storage),
                               [](void*, std::size_t, void*) {}, nullptr);
    SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };
    REQUIRE(tensor != nullptr);

    std::vector<std::string> result = {"unchanged"};
    std::string element = "unchanged";
    if (dim == 3) {
      CHECK(tf_utils::GetStringTensorData(tensor, result, Reset(status)) == TF_INVALID_ARGUMENT);
      CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
      CHECK(result == std::vector<std::string>{"unchanged"});
      CHECK(tf_utils::GetStringTensorElement(tensor, 0, element, Reset(status)) == TF_INVALID_ARGUMENT);
      CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
      CHECK(element == "unchanged");
      continue;
    }

    const auto expected = dim == 0 ? std::vector<std::string>{} : std::vector<std::string>{"value"};
    CHECK(tf_utils::GetStringTensorData(tensor, result, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
    CHECK(TF_GetCode(status) == TF_OK);
    CHECK(result == expected);
    CHECK(tf_utils::GetStringTensorElement(tensor, static_cast<std::size_t>(dim), element, Reset(status)) == TF_INVALID_ARGUMENT);
    CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
    CHECK(element == "unchanged");
    if (dim == 1) {
      CHECK(tf_utils::GetStringTensorElement(tensor, 0, element, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
      CHECK(TF_GetCode(status) == TF_OK);
      CHECK(element == "value");
    }
  }
}

TEST_CASE("Public helpers reject invalid arguments") {
  CHECK(tf_utils::CreateSession(nullptr, nullptr) == nullptr);

  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };

  CHECK(tf_utils::LoadGraph(nullptr, Reset(status)) == nullptr);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);

  CHECK(tf_utils::LoadGraph("missing_graph.pb", Reset(status)) == nullptr);
  CHECK(TF_GetCode(status) == TF_NOT_FOUND);
  CHECK(MessageContains(status, "missing_graph.pb"));

  CHECK(tf_utils::CreateSession(nullptr, Reset(status)) == nullptr);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);

  // Like the other Delete helpers, a null session is a no-op so cleanup guards can run unconditionally.
  CHECK(tf_utils::DeleteSession(nullptr, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  CHECK(tf_utils::DeleteSession(nullptr) == TF_OK);

  CHECK(tf_utils::RunSession(nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
}

TEST_CASE("LoadGraph distinguishes file errors and can reuse the status for a valid graph") {
  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };

  CHECK(tf_utils::LoadGraph("empty_graph.pb", status) == nullptr);
  CHECK(TF_GetCode(status) == TF_DATA_LOSS);
  CHECK(tf_utils::LoadGraph(".", status) == nullptr);
  CHECK(TF_GetCode(status) == TF_FAILED_PRECONDITION);

  auto graph = tf_utils::LoadGraph("graph.pb", status);
  SCOPE_EXIT{ tf_utils::DeleteGraph(graph); };
  REQUIRE(graph != nullptr);
  CHECK(TF_GetCode(status) == TF_OK);
  CHECK(TF_GraphOperationByName(graph, "input_4") != nullptr);
}

TEST_CASE_FIXTURE(GraphFixture, "RestoreCheckpoint validates session, graph and operation names") {
  AddPlaceholder(graph, "checkpoint_path", TF_STRING, status);
  StartSession();

  const struct {
    TF_Session* session;
    TF_Graph* graph;
    const char* prefix;
    const char* input;
    const char* restore;
    TF_Code code;
    const char* message;
  } cases[] = {
    {nullptr, graph, "checkpoint", "checkpoint_path", "restore", TF_INVALID_ARGUMENT, "Session must not be null"},
    {session, nullptr, "checkpoint", "checkpoint_path", "restore", TF_INVALID_ARGUMENT, "Graph must not be null"},
    {session, graph, nullptr, "checkpoint_path", "restore", TF_INVALID_ARGUMENT, "prefix must not be null"},
    {session, graph, "checkpoint", nullptr, "restore", TF_INVALID_ARGUMENT, "names must not be null"},
    {session, graph, "checkpoint", "checkpoint_path", nullptr, TF_INVALID_ARGUMENT, "names must not be null"},
    {session, graph, "checkpoint", "missing_input", "missing_restore", TF_NOT_FOUND, "missing_input"},
    {session, graph, "checkpoint", "checkpoint_path", "missing_restore", TF_NOT_FOUND, "missing_restore"},
    {session, graph, "checkpoint", "checkpoint_path", "", TF_NOT_FOUND, "restore operation not found"},
  };
  for (const auto& invalid : cases) {
    CAPTURE(invalid.message);
    CHECK(tf_utils::RestoreCheckpoint(invalid.session, invalid.graph, invalid.prefix, invalid.input, invalid.restore, Reset(status)) == invalid.code);
    CHECK(TF_GetCode(status) == invalid.code);
    CHECK(MessageContains(status, invalid.message));
  }

  // The short overload must name the default operation it looked for.
  CHECK(tf_utils::RestoreCheckpoint(session, graph, "checkpoint", Reset(status)) == TF_NOT_FOUND);
  CHECK(MessageContains(status, "save/Const"));
}

TEST_CASE_FIXTURE(GraphFixture, "RestoreCheckpoint runs restore target in caller-owned session") {
  auto checkpoint_input = AddPlaceholder(graph, "checkpoint_path", TF_STRING, status);
  auto variable = AddStringVariable(graph, "restored_path", status);
  AddStringAssign(graph, "custom_restore", TF_Output{variable, 0}, TF_Output{checkpoint_input, 0}, status);
  auto read = AddReadStringVariable(graph, "read_path", TF_Output{variable, 0}, status);
  StartSession();

  INFO(TF_Message(status));
  constexpr char prefix[] = "checkpoints/model-42";
  REQUIRE(tf_utils::RestoreCheckpoint(session, graph, prefix, "checkpoint_path", "custom_restore", Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);

  const std::vector<TF_Output> outputs = {TF_Output{read, 0}};
  std::vector<TF_Tensor*> output_tensors = {nullptr};
  SCOPE_EXIT{ tf_utils::DeleteTensors(output_tensors); };

  REQUIRE(tf_utils::RunSession(session, {}, {}, outputs, output_tensors, status) == TF_OK);
  REQUIRE(output_tensors[0] != nullptr);
  std::vector<std::string> strings_read;
  REQUIRE(tf_utils::GetStringTensorData(output_tensors[0], strings_read) == TF_OK);
  CHECK(strings_read == std::vector<std::string>{prefix});
}

TEST_CASE_FIXTURE(GraphFixture, "RestoreCheckpoint preserves TensorFlow status on restore failure") {
  auto checkpoint_input = AddPlaceholder(graph, "checkpoint_path", TF_FLOAT, status);
  AddIdentity(graph, "custom_restore", TF_Output{checkpoint_input, 0}, TF_FLOAT, status);
  StartSession();

  // The string prefix reaches TF_SessionRun, which rejects it for the float placeholder.
  const auto code = tf_utils::RestoreCheckpoint(session, graph, "checkpoint-prefix", "checkpoint_path", "custom_restore", Reset(status));
  INFO(TF_Message(status));
  CHECK(code == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == code);
  CHECK(MessageContains(status, "float"));
}

TEST_CASE_FIXTURE(GraphFixture, "CreateSessionOptions helpers create usable TensorFlow session options") {
  // Each case starts from a stale error: TF_SetConfig leaves status untouched on success, so the helper must clear it.
  const auto check_usable = [&](const char* name, TF_SessionOptions* options) {
    SCOPE_EXIT{ tf_utils::DeleteSessionOptions(options); };
    CAPTURE(name);
    INFO(TF_Message(status));
    REQUIRE(options != nullptr);
    CHECK(TF_GetCode(status) == TF_OK);
    auto options_session = tf_utils::CreateSession(graph, status, options);
    SCOPE_EXIT{ tf_utils::DeleteSession(options_session); };
    CHECK(options_session != nullptr);
  };
  check_usable("gpu fraction 0.25", tf_utils::CreateSessionOptions(0.25, Reset(status, TF_INVALID_ARGUMENT)));
  check_usable("gpu fraction 0.5", tf_utils::CreateSessionOptions(0.5, Reset(status, TF_INVALID_ARGUMENT)));
  check_usable("threads 1, 2", tf_utils::CreateSessionOptions(1, 2, Reset(status, TF_INVALID_ARGUMENT)));
  check_usable("threads 2, 2", tf_utils::CreateSessionOptions(2, 2, Reset(status, TF_INVALID_ARGUMENT)));
  check_usable("threads 1024, 128", tf_utils::CreateSessionOptions(1024, 128, Reset(status, TF_INVALID_ARGUMENT)));

  auto owned_status_options = tf_utils::CreateSessionOptions(0, 0);
  SCOPE_EXIT{ tf_utils::DeleteSessionOptions(owned_status_options); };
  CHECK(owned_status_options != nullptr);
}

TEST_CASE("Session option helpers serialize the expected ConfigProto fields") {
  // Reference bytes come from tensorflow.core.protobuf.config_pb2 in the configured wheel.
  // GPUOptions{per_process_gpu_memory_fraction: 0.25, allow_growth: true}, allow_soft_placement: true.
  const std::vector<std::uint8_t> gpu_config = {0x32, 0x0b, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xd0, 0x3f, 0x20, 0x01, 0x38, 0x01};
  CHECK(tf_utils::detail::SerializeGpuMemoryConfig(0.25) == gpu_config);

  // intra_op_parallelism_threads: 3, inter_op_parallelism_threads: 7.
  const std::vector<std::uint8_t> thread_config = {0x10, 0x03, 0x28, 0x07};
  CHECK(tf_utils::detail::SerializeThreadConfig(3, 7) == thread_config);

  // Multi-byte varints: intra_op_parallelism_threads: 1024, inter_op_parallelism_threads: 128.
  const std::vector<std::uint8_t> large_thread_config = {0x10, 0x80, 0x08, 0x28, 0x80, 0x01};
  CHECK(tf_utils::detail::SerializeThreadConfig(1024, 128) == large_thread_config);
}

TEST_CASE("CreateSessionOptions rejects invalid gpu memory fractions") {
  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };

  for (const double fraction : {-0.01, 1.01, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    CAPTURE(fraction);
    CHECK(tf_utils::CreateSessionOptions(fraction, Reset(status)) == nullptr);
    CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
  }
}

TEST_CASE("CreateSessionOptions rejects negative thread counts") {
  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };

  const struct {
    std::int32_t intra;
    std::int32_t inter;
  } counts[] = {{-1, 1}, {1, -1}};
  for (const auto& count : counts) {
    CAPTURE(count.intra);
    CAPTURE(count.inter);
    CHECK(tf_utils::CreateSessionOptions(count.intra, count.inter, Reset(status)) == nullptr);
    CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
  }
}

TEST_CASE("AllocateTensor supports scalar tensors") {
  const float value = 3.5f;

  auto tensor = tf_utils::AllocateTensor(TF_FLOAT, nullptr, 0);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };

  REQUIRE(tensor != nullptr);
  CHECK(TF_NumDims(tensor) == 0);
  CHECK(TF_TensorByteSize(tensor) == sizeof(float));
  CHECK(tf_utils::SetTensorData(tensor, &value, sizeof(value)));
  CheckTensorValues(tensor, std::vector<float>{value});
}

TEST_CASE("AllocateTensor derives the byte size from type and shape") {
  const std::vector<std::int64_t> dims = {2, 2};

  auto tensor = tf_utils::AllocateTensor(TF_FLOAT, dims);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };

  REQUIRE(tensor != nullptr);
  CHECK(TF_TensorByteSize(tensor) == 4 * sizeof(float));
}

TEST_CASE_FIXTURE(GraphFixture, "RunSession rejects counts that do not fit TensorFlow C API int parameters") {
  StartSession();

  // Element 0 of each one-element array is also invalid. Without the count check, RunSession would report
  // that element instead, so the message identifies which check rejected the call.
  const auto too_many = static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
  const TF_Output invalid{nullptr, 0};
  TF_Tensor* input_tensor = nullptr;
  TF_Tensor* output_tensor = nullptr;
  const TF_Operation* target = nullptr;

  CHECK(tf_utils::RunSession(session, &invalid, &input_tensor, too_many, nullptr, nullptr, 0, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(MessageContains(status, "fit TensorFlow C API int"));
  CHECK(tf_utils::RunSession(session, nullptr, nullptr, 0, &invalid, &output_tensor, too_many, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(MessageContains(status, "fit TensorFlow C API int"));
  CHECK(tf_utils::RunSession(session, nullptr, nullptr, 0, nullptr, nullptr, 0, &target, too_many, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(MessageContains(status, "fit TensorFlow C API int"));
}

TEST_CASE_FIXTURE(GraphFixture, "GetTensorShape distinguishes unknown rank, partial shapes and scalars") {
  auto input = AddPlaceholder(graph, "unknown_rank_input", TF_FLOAT, status);

  std::optional<std::vector<std::int64_t>> shape = std::vector<std::int64_t>{99};
  CHECK(tf_utils::GetTensorShape(graph, TF_Output{input, 0}, shape, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  CHECK_FALSE(shape.has_value());

  const std::int64_t partial_dims[] = {-1, 3};
  TF_GraphSetTensorShape(graph, TF_Output{input, 0}, partial_dims, 2, status);
  REQUIRE(TF_GetCode(status) == TF_OK);
  CHECK(tf_utils::GetTensorShape(graph, TF_Output{input, 0}, shape) == TF_OK);
  REQUIRE(shape.has_value());
  CHECK(*shape == std::vector<std::int64_t>{-1, 3});

  auto scalar = AddFloatConst(graph, "scalar", 1.0f, status);
  CHECK(tf_utils::GetTensorShape(graph, TF_Output{scalar, 0}, shape, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  REQUIRE(shape.has_value());
  CHECK(shape->empty());
}

TEST_CASE("Tensor creation rejects unsupported ranks and overflowing shapes") {
  const std::vector<std::int64_t> excessive_rank(255, 1);
  CHECK(tf_utils::AllocateTensor(TF_FLOAT, excessive_rank) == nullptr);
  CHECK(tf_utils::CreateTensor(excessive_rank, std::vector<float>{1.0f}) == nullptr);
  CHECK(tf_utils::CreateStringTensor(excessive_rank, std::vector<std::string>{"value"}) == nullptr);

  // Raw overloads must reject a rank beyond TensorFlow's limit (here also beyond int) before reading dims.
  const auto too_many = static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
  const std::int64_t dim = 1;
  const std::string_view string_value = "value";
  CHECK(tf_utils::AllocateTensor(TF_FLOAT, &dim, too_many) == nullptr);
  CHECK(tf_utils::CreateTensor(TF_FLOAT, &dim, too_many, nullptr, 0) == nullptr);
  CHECK(tf_utils::CreateStringTensor(&dim, too_many, &string_value, 1) == nullptr);

  // The intermediate product fits size_t on 64-bit hosts, but not TensorFlow's int64_t.
  const auto max_dim = std::numeric_limits<std::int64_t>::max();
  const std::vector<std::int64_t> overflow = {max_dim, 2, 0};
  CHECK(tf_utils::AllocateTensor(TF_UINT8, overflow) == nullptr);
  CHECK(tf_utils::CreateTensor(overflow, std::vector<std::uint8_t>{}) == nullptr);
  CHECK(tf_utils::CreateStringTensor(overflow, std::vector<std::string>{}) == nullptr);

  CHECK(tf_utils::AllocateTensor(TF_FLOAT, {0, -1}) == nullptr);
  CHECK(tf_utils::CreateStringTensor({0, -1}, std::vector<std::string>{}) == nullptr);
}

TEST_CASE("Tensor creation accepts maximum rank and zero-sized tensors") {
  const std::vector<std::int64_t> dims(254, 1);
  auto tensor = tf_utils::CreateTensor(dims, std::vector<float>{3.0f});
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };
  REQUIRE(tensor != nullptr);
  CHECK(TF_NumDims(tensor) == 254);
  CheckTensorValues(tensor, std::vector<float>{3.0f});

  auto strings = tf_utils::CreateStringTensor(dims, std::vector<std::string>{std::string(100, 'x')});
  SCOPE_EXIT{ tf_utils::DeleteTensor(strings); };
  REQUIRE(strings != nullptr);
  CHECK(TF_NumDims(strings) == 254);
  std::string element;
  REQUIRE(tf_utils::GetStringTensorElement(strings, 0, element) == TF_OK);
  CHECK(element == std::string(100, 'x'));

  const std::vector<std::int64_t> empty_dims = {2, 0, 3};
  auto empty = tf_utils::CreateTensor(empty_dims, std::vector<float>{});
  SCOPE_EXIT{ tf_utils::DeleteTensor(empty); };
  REQUIRE(empty != nullptr);
  CHECK(TF_TensorByteSize(empty) == 0);
  CHECK(tf_utils::SetTensorData(empty, nullptr, 0));
  CheckTensorValues(empty, std::vector<float>{});

  auto empty_strings = tf_utils::CreateStringTensor(empty_dims, std::vector<std::string>{});
  SCOPE_EXIT{ tf_utils::DeleteTensor(empty_strings); };
  REQUIRE(empty_strings != nullptr);
  CHECK(TF_TensorByteSize(empty_strings) == 0);
  std::vector<std::string> strings_read;
  REQUIRE(tf_utils::GetStringTensorData(empty_strings, strings_read) == TF_OK);
  CHECK(strings_read.empty());
}

TEST_CASE_FIXTURE(GraphFixture, "GetTensorShape rejects invalid graphs and outputs without changing the result") {
  auto value = AddFloatConst(graph, "value", 1.0f, status);
  auto target = AddNoOp(graph, "target", status);

  const struct {
    const char* name;
    TF_Graph* graph;
    TF_Output output;
  } cases[] = {
    {"null graph", nullptr, {value, 0}},
    {"null operation", graph, {nullptr, 0}},
    {"negative index", graph, {value, -1}},
    {"index past the outputs", graph, {value, 1}},
    {"operation without outputs", graph, {target, 0}},
  };
  for (const auto& invalid : cases) {
    CAPTURE(invalid.name);
    std::optional<std::vector<std::int64_t>> shape = std::vector<std::int64_t>{7};
    CHECK(tf_utils::GetTensorShape(invalid.graph, invalid.output, shape, Reset(status)) == TF_INVALID_ARGUMENT);
    CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
    REQUIRE(shape.has_value());
    CHECK(*shape == std::vector<std::int64_t>{7});
    CHECK(tf_utils::GetTensorShape(invalid.graph, invalid.output, shape) == TF_INVALID_ARGUMENT);
  }
}

TEST_CASE_FIXTURE(GraphFixture, "RunSession rejects invalid array elements and output indices") {
  auto input = AddPlaceholder(graph, "input", TF_FLOAT, status);
  auto identity = AddIdentity(graph, "output", TF_Output{input, 0}, TF_FLOAT, status);
  auto target = AddNoOp(graph, "target", status);
  StartSession();
  auto tensor = tf_utils::CreateTensor({}, std::vector<float>{42.0f});
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };
  REQUIRE(tensor != nullptr);

  const std::vector<TF_Output> invalid_outputs = {{nullptr, 0}, {input, -1}, {input, 1}, {target, 0}};
  for (std::size_t i = 0; i < invalid_outputs.size(); ++i) {
    CAPTURE(i);
    const auto& invalid = invalid_outputs[i];
    CHECK(tf_utils::RunSession(session, &invalid, &tensor, 1, nullptr, nullptr, 0, Reset(status)) == TF_INVALID_ARGUMENT);
    CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
    TF_Tensor* output = nullptr;
    SCOPE_EXIT{ tf_utils::DeleteTensor(output); };
    CHECK(tf_utils::RunSession(session, nullptr, nullptr, 0, &invalid, &output, 1) == TF_INVALID_ARGUMENT);
    CHECK(output == nullptr);
  }

  const TF_Output valid = {input, 0};
  TF_Tensor* missing_tensor = nullptr;
  CHECK(tf_utils::RunSession(session, &valid, &missing_tensor, 1, nullptr, nullptr, 0, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
  const std::vector<const TF_Operation*> missing_target = {nullptr};
  std::vector<TF_Tensor*> no_outputs;
  CHECK(tf_utils::RunSession(session, {}, {}, {}, no_outputs, missing_target, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);

  // The same session remains usable, and a successful call clears the error status.
  TF_Tensor* output = nullptr;
  SCOPE_EXIT{ tf_utils::DeleteTensor(output); };
  const TF_Output fetch = {identity, 0};
  INFO(TF_Message(status));
  REQUIRE(tf_utils::RunSession(session, &valid, &tensor, 1, &fetch, &output, 1, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  CheckTensorValues(output, std::vector<float>{42.0f});

  auto previous_output = output;
  CHECK(tf_utils::RunSession(session, &valid, &tensor, 1, &fetch, &output, 1, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
  CHECK(output == previous_output);
  CheckTensorValues(output, std::vector<float>{42.0f});
  std::vector<TF_Tensor*> occupied_outputs = {nullptr, output};
  CHECK(tf_utils::RunSession(session, {valid}, {tensor}, {fetch, fetch}, occupied_outputs) == TF_INVALID_ARGUMENT);
  CHECK(occupied_outputs[0] == nullptr);
  CHECK(occupied_outputs[1] == previous_output);

  tf_utils::DeleteTensor(output);
  output = nullptr;
  REQUIRE(tf_utils::RunSession(session, &valid, &tensor, 1, &fetch, &output, 1, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  CheckTensorValues(output, std::vector<float>{42.0f});
}

TEST_CASE_FIXTURE(GraphFixture, "RunSession rejects mismatched vector sizes before calling TensorFlow") {
  auto input = AddPlaceholder(graph, "input", TF_FLOAT, status);
  auto output = AddIdentity(graph, "output", TF_Output{input, 0}, TF_FLOAT, status);
  StartSession();

  auto input_tensor = tf_utils::CreateTensor({1}, std::vector<float>{42.0f});
  SCOPE_EXIT{ tf_utils::DeleteTensor(input_tensor); };
  REQUIRE(input_tensor != nullptr);

  const std::vector<TF_Output> inputs = {TF_Output{input, 0}};
  const std::vector<TF_Output> outputs = {TF_Output{output, 0}};
  const std::vector<TF_Tensor*> input_tensors = {input_tensor};
  std::vector<TF_Tensor*> output_tensors = {nullptr};
  SCOPE_EXIT{ tf_utils::DeleteTensors(output_tensors); };

  CHECK(tf_utils::RunSession(session, {}, input_tensors, outputs, output_tensors, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);

  std::vector<TF_Tensor*> empty_outputs;
  CHECK(tf_utils::RunSession(session, inputs, input_tensors, outputs, empty_outputs, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
}

TEST_CASE_FIXTURE(GraphFixture, "RunSession raw overload accepts zero input count with null input arrays") {
  auto value = AddFloatConst(graph, "value", 42.0f, status);
  session = tf_utils::CreateSession(graph, nullptr);
  REQUIRE(session != nullptr);

  const auto output = TF_Output{value, 0};
  TF_Tensor* output_tensor = nullptr;
  SCOPE_EXIT{ tf_utils::DeleteTensor(output_tensor); };

  INFO(TF_Message(status));
  REQUIRE(tf_utils::RunSession(session, nullptr, nullptr, 0, &output, &output_tensor, 1, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  REQUIRE(output_tensor != nullptr);
  CheckTensorValues(output_tensor, std::vector<float>{42.0f});
}

TEST_CASE_FIXTURE(GraphFixture, "RunSession runs target operations through vector overload") {
  auto target = AddNoOp(graph, "target_noop", status);
  StartSession();

  std::vector<TF_Tensor*> output_tensors;
  const std::vector<const TF_Operation*> targets = {target};

  INFO(TF_Message(status));
  CHECK(tf_utils::RunSession(session, {}, {}, {}, output_tensors, targets, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
}

TEST_CASE_FIXTURE(GraphFixture, "RunSession target overload rejects missing target array") {
  StartSession();

  CHECK(tf_utils::RunSession(session, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, 1, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
}

TEST_CASE("CreateStringTensor validates shape and round-trips embedded nulls") {
  const std::vector<std::int64_t> dims = {2};
  const std::vector<std::string> strings = {"owned string", std::string("a\0b", 3)};

  CHECK(tf_utils::CreateStringTensor({3}, strings) == nullptr);
  CHECK(tf_utils::CreateStringTensor(dims.data(), dims.size(), nullptr, strings.size()) == nullptr);

  auto tensor = tf_utils::CreateStringTensor(dims, strings);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };

  REQUIRE(tensor != nullptr);
  CHECK(TF_TensorType(tensor) == TF_STRING);

  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };
  std::string element = "unchanged";
  CHECK(tf_utils::GetStringTensorElement(tensor, strings.size(), element, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
  CHECK(element == "unchanged");
  CHECK(tf_utils::GetStringTensorElement(nullptr, 0, element) == TF_INVALID_ARGUMENT);
  CHECK(element == "unchanged");
  CHECK(tf_utils::GetStringTensorElement(tensor, 1, element, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  CHECK(element == strings[1]);

  std::vector<std::string> result = {"unchanged"};
  CHECK(tf_utils::GetStringTensorData(nullptr, result, Reset(status)) == TF_INVALID_ARGUMENT);
  CHECK(TF_GetCode(status) == TF_INVALID_ARGUMENT);
  CHECK(result == std::vector<std::string>{"unchanged"});
  auto numeric = tf_utils::CreateTensor({}, std::vector<float>{1.0f});
  SCOPE_EXIT{ tf_utils::DeleteTensor(numeric); };
  REQUIRE(numeric != nullptr);
  CHECK(tf_utils::GetStringTensorData(numeric, result) == TF_INVALID_ARGUMENT);
  CHECK(result == std::vector<std::string>{"unchanged"});
  CHECK(tf_utils::GetStringTensorElement(numeric, 0, element) == TF_INVALID_ARGUMENT);
  CHECK(element == strings[1]);
  CHECK(tf_utils::GetStringTensorData(tensor, result, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  CHECK(result == strings);
}

TEST_CASE("Raw byte tensor helpers reject string tensor storage") {
  const std::vector<std::int64_t> dims = {1};
  const std::vector<std::string> strings = {"value"};

  auto tensor = tf_utils::CreateStringTensor(dims, strings);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };

  REQUIRE(tensor != nullptr);
  // Size the source like the tensor buffer so a regression fails this check instead of reading past the source.
  const std::vector<unsigned char> raw_bytes(TF_TensorByteSize(tensor));
  CHECK_FALSE(tf_utils::SetTensorData(tensor, raw_bytes.data(), raw_bytes.size()));
  std::vector<std::string> strings_read;
  REQUIRE(tf_utils::GetStringTensorData(tensor, strings_read) == TF_OK);
  CHECK(strings_read == strings);
}

TEST_CASE("CreateStringTensor supports scalar and empty strings") {
  const std::vector<std::int64_t> scalar_dims = {};
  const std::vector<std::string> scalar_string = {""};

  auto scalar_tensor = tf_utils::CreateStringTensor(scalar_dims, scalar_string);
  SCOPE_EXIT{ tf_utils::DeleteTensor(scalar_tensor); };

  REQUIRE(scalar_tensor != nullptr);
  CHECK(TF_TensorType(scalar_tensor) == TF_STRING);
  CHECK(TF_NumDims(scalar_tensor) == 0);
  std::vector<std::string> strings_read;
  REQUIRE(tf_utils::GetStringTensorData(scalar_tensor, strings_read) == TF_OK);
  CHECK(strings_read == scalar_string);

  auto status = TF_NewStatus();
  SCOPE_EXIT{ TF_DeleteStatus(status); };
  std::string element = "previous value";
  CHECK(tf_utils::GetStringTensorElement(scalar_tensor, 0, element, Reset(status, TF_INVALID_ARGUMENT)) == TF_OK);
  CHECK(TF_GetCode(status) == TF_OK);
  CHECK(element.empty());

  const std::vector<std::int64_t> dims = {3};
  const std::vector<std::string> strings = {"", "middle", ""};

  auto tensor = tf_utils::CreateStringTensor(dims, strings);
  SCOPE_EXIT{ tf_utils::DeleteTensor(tensor); };

  REQUIRE(tensor != nullptr);
  CHECK(TF_TensorType(tensor) == TF_STRING);
  REQUIRE(tf_utils::GetStringTensorData(tensor, strings_read) == TF_OK);
  CHECK(strings_read == strings);
}

TEST_CASE_FIXTURE(GraphFixture, "TF_STRING tensor round-trips through TensorFlow SessionRun") {
  auto input = AddPlaceholder(graph, "input", TF_STRING, status);
  auto output = AddIdentity(graph, "output", TF_Output{input, 0}, TF_STRING, status);
  StartSession();

  const std::vector<std::int64_t> dims = {2, 2};
  const std::vector<std::string> strings = {"hello", std::string(100, 'x'), "", std::string("a\0b", 3)};

  std::vector<TF_Tensor*> input_tensors = {tf_utils::CreateStringTensor(dims, strings)};
  SCOPE_EXIT{ tf_utils::DeleteTensors(input_tensors); };
  REQUIRE(input_tensors[0] != nullptr);

  const std::vector<TF_Output> inputs = {TF_Output{input, 0}};
  const std::vector<TF_Output> outputs = {TF_Output{output, 0}};
  std::vector<TF_Tensor*> output_tensors = {nullptr};
  SCOPE_EXIT{ tf_utils::DeleteTensors(output_tensors); };

  INFO(TF_Message(status));
  REQUIRE(tf_utils::RunSession(session, inputs, input_tensors, outputs, output_tensors, status) == TF_OK);
  REQUIRE(output_tensors[0] != nullptr);
  CHECK(TF_TensorType(output_tensors[0]) == TF_STRING);
  // SessionRun outputs must remain usable after the caller releases the inputs.
  tf_utils::DeleteTensors(input_tensors);
  CHECK(TF_NumDims(output_tensors[0]) == static_cast<int>(dims.size()));
  CHECK(TF_Dim(output_tensors[0], 0) == dims[0]);
  CHECK(TF_Dim(output_tensors[0], 1) == dims[1]);

  for (std::size_t i = 0; i < strings.size(); ++i) {
    CAPTURE(i);
    std::string element;
    REQUIRE(tf_utils::GetStringTensorElement(output_tensors[0], i, element, status) == TF_OK);
    CHECK(element == strings[i]);
  }
}
