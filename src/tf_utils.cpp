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
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace tf_utils {

namespace {

using StatusPtr = std::unique_ptr<TF_Status, decltype(&TF_DeleteStatus)>;

// Points status at a temporary when the caller passed nullptr. The temporary lives as long as the returned owner.
StatusPtr UseOrCreateStatus(TF_Status*& status) {
  StatusPtr owned(status == nullptr ? TF_NewStatus() : nullptr, &TF_DeleteStatus);
  if (owned != nullptr) {
    status = owned.get();
  }
  return owned;
}

void SetStatus(TF_Status* status, TF_Code code, const char* message) {
  if (status != nullptr) {
    TF_SetStatus(status, code, message);
  }
}

TF_Code Fail(TF_Status* status, TF_Code code, const char* message) {
  SetStatus(status, code, message);
  return code;
}

TF_Code InvalidArgument(TF_Status* status, const char* message) {
  return Fail(status, TF_INVALID_ARGUMENT, message);
}

bool ShapeElementCount(const std::int64_t* dims, std::size_t num_dims, std::size_t& count) {
  // TensorShape uses an 8-bit rank (255 is reserved) and an int64_t element count.
  // The count must also fit size_t so that it can size a host buffer.
  constexpr std::size_t max_rank = 254;
  constexpr std::uint64_t max_elements = (std::min)(static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)()),
                                                    static_cast<std::uint64_t>((std::numeric_limits<std::size_t>::max)()));
  if (num_dims > max_rank || (dims == nullptr && num_dims != 0)) {
    return false;
  }

  count = 1;
  for (std::size_t i = 0; i < num_dims; ++i) {
    if (dims[i] < 0) {
      return false;
    }
    const auto dim = static_cast<std::uint64_t>(dims[i]);
    if (dim != 0 && count > max_elements / dim) {
      return false;
    }
    count *= static_cast<std::size_t>(dim);
  }

  return true;
}

bool ExpectedTensorByteSize(TF_DataType data_type, const std::int64_t* dims, std::size_t num_dims, std::size_t& byte_size) {
  std::size_t element_count = 0;
  if (!ShapeElementCount(dims, num_dims, element_count)) {
    return false;
  }

  const auto element_size = TF_DataTypeSize(data_type);
  if (element_size == 0) {
    return false;
  }
  if (element_count != 0 && element_size > std::numeric_limits<std::size_t>::max() / element_count) {
    return false;
  }

  byte_size = element_count * element_size;
  return true;
}

bool FitsTensorFlowIntParameter(std::size_t value) {
  return value <= static_cast<std::size_t>(std::numeric_limits<int>::max());
}

bool IsValidOutput(const TF_Output& output) {
  return output.oper != nullptr && output.index >= 0 && output.index < TF_OperationNumOutputs(output.oper);
}

// TF_NewTensor passes the original byte length back, which gives the element count.
void DeallocateStringTensor(void* data, std::size_t len, void*) {
  auto* strings = static_cast<TF_TString*>(data);
  for (std::size_t i = 0; i < len / sizeof(TF_TString); ++i) {
    TF_StringDealloc(&strings[i]);
  }
  delete[] strings;
}

template <typename GetString>
TF_Tensor* CreateStringTensorImpl(const std::int64_t* dims, std::size_t num_dims, std::size_t num_strings, GetString get_string) {
  std::size_t element_count = 0;
  if (!ShapeElementCount(dims, num_dims, element_count) || element_count != num_strings) {
    return nullptr;
  }

  // Nothing between this allocation and TF_NewTensor throws, so every element is initialized before the hand-off.
  std::unique_ptr<TF_TString[]> strings(new TF_TString[num_strings]);
  for (std::size_t i = 0; i < num_strings; ++i) {
    const std::string_view str = get_string(i);
    TF_StringInit(&strings[i]);
    TF_StringCopy(&strings[i], str.empty() ? "" : str.data(), str.size());
  }

  // TF_NewTensor owns the strings from here and invokes DeallocateStringTensor, including when it returns nullptr.
  return TF_NewTensor(TF_STRING,
                      dims, static_cast<int>(num_dims),
                      strings.release(), num_strings * sizeof(TF_TString),
                      &DeallocateStringTensor, nullptr);
}

std::unique_ptr<char[]> ReadGraphFile(const char* path, std::size_t& byte_count, TF_Status* status) {
  std::error_code error;
  const auto info = std::filesystem::status(path, error);
  if (!std::filesystem::is_regular_file(info)) {
    if (info.type() == std::filesystem::file_type::not_found) {
      TF_SetStatus(status, TF_NOT_FOUND, ("Graph file not found: " + std::string(path)).c_str());
    } else if (error) {
      TF_SetStatus(status, error == std::errc::permission_denied ? TF_PERMISSION_DENIED : TF_UNKNOWN, (std::string(path) + ": " + error.message()).c_str());
    } else {
      TF_SetStatus(status, TF_FAILED_PRECONDITION, ("Graph path must name a regular file: " + std::string(path)).c_str());
    }
    return nullptr;
  }

  // Measure and read through the same open file, even if the path is replaced.
  errno = 0;
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    const int open_error = errno;
    if (open_error != 0) {
      TF_SetStatusFromIOError(status, open_error, path);
    } else {
      TF_SetStatus(status, TF_UNKNOWN, "Failed to open or seek in graph file.");
    }
    return nullptr;
  }

  const std::streamoff size = input.tellg();
  if (size <= 0) {
    TF_SetStatus(status, TF_DATA_LOSS, size == 0 ? "Graph file is empty." : "Cannot determine graph file size.");
    return nullptr;
  }

  // A large graph can exceed available memory, so report that as a status.
  std::unique_ptr<char[]> data(new (std::nothrow) char[static_cast<std::size_t>(size)]);
  if (!data) {
    TF_SetStatus(status, TF_RESOURCE_EXHAUSTED, "Failed to allocate graph file buffer.");
    return nullptr;
  }
  if (!input.seekg(0) || !input.read(data.get(), static_cast<std::streamsize>(size))) {
    TF_SetStatus(status, TF_DATA_LOSS, "Failed to read complete graph file.");
    return nullptr;
  }

  byte_count = static_cast<std::size_t>(size);
  return data;
}

enum class ProtobufWireType : std::uint32_t {
  Varint = 0,
  Fixed64 = 1,
  LengthDelimited = 2,
};

void AppendProtobufVarint(std::uint32_t value, std::vector<std::uint8_t>& output) {
  while (value >= 0x80u) {
    output.push_back(static_cast<std::uint8_t>((value & 0x7fu) | 0x80u));
    value >>= 7u;
  }
  output.push_back(static_cast<std::uint8_t>(value));
}

void AppendProtobufKey(std::uint32_t field_number, ProtobufWireType wire_type, std::vector<std::uint8_t>& output) {
  AppendProtobufVarint((field_number << 3u) | static_cast<std::uint32_t>(wire_type), output);
}

void AppendProtobufInt32Field(std::uint32_t field_number, std::int32_t value, std::vector<std::uint8_t>& output) {
  AppendProtobufKey(field_number, ProtobufWireType::Varint, output);
  AppendProtobufVarint(static_cast<std::uint32_t>(value), output);
}

void AppendProtobufBoolField(std::uint32_t field_number, bool value, std::vector<std::uint8_t>& output) {
  AppendProtobufKey(field_number, ProtobufWireType::Varint, output);
  output.push_back(value ? std::uint8_t{1} : std::uint8_t{0});
}

void AppendProtobufDoubleField(std::uint32_t field_number, double value, std::vector<std::uint8_t>& output) {
  static_assert(sizeof(double) == sizeof(std::uint64_t), "Unexpected double size.");
  static_assert(std::numeric_limits<double>::is_iec559, "CreateSessionOptions requires IEEE 754 doubles.");

  AppendProtobufKey(field_number, ProtobufWireType::Fixed64, output);
  std::uint64_t raw = 0;
  std::memcpy(&raw, &value, sizeof(raw));
  // Fixed64 fields are stored little-endian.
  for (std::size_t i = 0; i < sizeof(raw); ++i) {
    output.push_back(static_cast<std::uint8_t>((raw >> (i * 8)) & 0xffu));
  }
}

void AppendProtobufMessageField(std::uint32_t field_number, const std::vector<std::uint8_t>& message, std::vector<std::uint8_t>& output) {
  AppendProtobufKey(field_number, ProtobufWireType::LengthDelimited, output);
  AppendProtobufVarint(static_cast<std::uint32_t>(message.size()), output);
  output.insert(output.end(), message.begin(), message.end());
}

TF_SessionOptions* CreateConfiguredSessionOptions(const std::vector<std::uint8_t>& config, TF_Status* status) {
  const auto status_owner = UseOrCreateStatus(status);
  auto options = TF_NewSessionOptions();

  // TF_SetConfig may leave status untouched on success.
  TF_SetStatus(status, TF_OK, "");
  TF_SetConfig(options, config.data(), config.size(), status);
  if (TF_GetCode(status) != TF_OK) {
    DeleteSessionOptions(options);
    return nullptr;
  }

  return options;
}

} // namespace

namespace detail {

std::vector<std::uint8_t> SerializeGpuMemoryConfig(double gpu_memory_fraction) {
  constexpr std::uint32_t gpu_options_field = 6; // ConfigProto.gpu_options.
  constexpr std::uint32_t allow_soft_placement_field = 7; // ConfigProto.allow_soft_placement.
  constexpr std::uint32_t gpu_memory_fraction_field = 1; // GPUOptions.per_process_gpu_memory_fraction.
  constexpr std::uint32_t gpu_allow_growth_field = 4; // GPUOptions.allow_growth.

  std::vector<std::uint8_t> gpu_options;
  AppendProtobufDoubleField(gpu_memory_fraction_field, gpu_memory_fraction, gpu_options);
  AppendProtobufBoolField(gpu_allow_growth_field, true, gpu_options);

  std::vector<std::uint8_t> config;
  AppendProtobufMessageField(gpu_options_field, gpu_options, config);
  AppendProtobufBoolField(allow_soft_placement_field, true, config);
  return config;
}

std::vector<std::uint8_t> SerializeThreadConfig(std::int32_t intra_op_parallelism_threads, std::int32_t inter_op_parallelism_threads) {
  constexpr std::uint32_t intra_op_parallelism_threads_field = 2; // ConfigProto.intra_op_parallelism_threads.
  constexpr std::uint32_t inter_op_parallelism_threads_field = 5; // ConfigProto.inter_op_parallelism_threads.

  std::vector<std::uint8_t> config;
  AppendProtobufInt32Field(intra_op_parallelism_threads_field, intra_op_parallelism_threads, config);
  AppendProtobufInt32Field(inter_op_parallelism_threads_field, inter_op_parallelism_threads, config);
  return config;
}

} // namespace detail

TF_Graph* LoadGraph(const char* graph_path, TF_Status* status) {
  if (graph_path == nullptr) {
    SetStatus(status, TF_INVALID_ARGUMENT, "Graph path must not be null.");
    return nullptr;
  }

  const auto status_owner = UseOrCreateStatus(status);
  std::size_t size = 0;
  auto bytes = ReadGraphFile(graph_path, size, status);
  if (!bytes) {
    return nullptr;
  }

  auto graph = TF_NewGraph();
  auto opts = TF_NewImportGraphDefOptions();

  const TF_Buffer buffer{bytes.get(), size, nullptr};
  TF_GraphImportGraphDef(graph, &buffer, opts, status);
  TF_DeleteImportGraphDefOptions(opts);

  if (TF_GetCode(status) != TF_OK) {
    DeleteGraph(graph);
    return nullptr;
  }

  return graph;
}

void DeleteGraph(TF_Graph* graph) {
  if (graph != nullptr) {
    TF_DeleteGraph(graph);
  }
}

TF_Session* CreateSession(TF_Graph* graph, TF_Status* status, const TF_SessionOptions* options) {
  if (graph == nullptr) {
    SetStatus(status, TF_INVALID_ARGUMENT, "Graph must not be null.");
    return nullptr;
  }

  const auto status_owner = UseOrCreateStatus(status);
  auto* default_options = options == nullptr ? TF_NewSessionOptions() : nullptr;
  SCOPE_EXIT{ DeleteSessionOptions(default_options); };

  // TF_NewSession borrows the options and returns nullptr on error.
  return TF_NewSession(graph, options != nullptr ? options : default_options, status);
}

TF_Code DeleteSession(TF_Session* session, TF_Status* status) {
  if (session == nullptr) {
    SetStatus(status, TF_OK, "");
    return TF_OK;
  }

  const auto status_owner = UseOrCreateStatus(status);
  TF_CloseSession(session, status);
  if (TF_GetCode(status) != TF_OK) {
    // Keep the close error in status; TF_DeleteSession still releases the session's local resources.
    const StatusPtr cleanup_status(TF_NewStatus(), &TF_DeleteStatus);
    TF_DeleteSession(session, cleanup_status.get());
    return TF_GetCode(status);
  }

  TF_DeleteSession(session, status);
  return TF_GetCode(status);
}

TF_Code RestoreCheckpoint(TF_Session* session, TF_Graph* graph,
                          const char* checkpoint_prefix,
                          const char* checkpoint_prefix_input_operation_name, const char* restore_operation_name,
                          TF_Status* status) {
  if (session == nullptr) {
    return InvalidArgument(status, "Session must not be null.");
  }
  if (graph == nullptr) {
    return InvalidArgument(status, "Graph must not be null.");
  }
  if (checkpoint_prefix == nullptr) {
    return InvalidArgument(status, "Checkpoint prefix must not be null.");
  }
  if (checkpoint_prefix_input_operation_name == nullptr || restore_operation_name == nullptr) {
    return InvalidArgument(status, "Checkpoint restore operation names must not be null.");
  }

  const TF_Output input{TF_GraphOperationByName(graph, checkpoint_prefix_input_operation_name), 0};
  if (input.oper == nullptr) {
    return Fail(status, TF_NOT_FOUND, ("Checkpoint prefix input operation not found: " + std::string(checkpoint_prefix_input_operation_name)).c_str());
  }

  const TF_Operation* restore_op = TF_GraphOperationByName(graph, restore_operation_name);
  if (restore_op == nullptr) {
    return Fail(status, TF_NOT_FOUND, ("Checkpoint restore operation not found: " + std::string(restore_operation_name)).c_str());
  }

  const std::string_view prefix(checkpoint_prefix);
  auto checkpoint_tensor = CreateStringTensor(nullptr, 0, &prefix, 1);
  SCOPE_EXIT{ DeleteTensor(checkpoint_tensor); };
  if (checkpoint_tensor == nullptr) {
    return Fail(status, TF_RESOURCE_EXHAUSTED, "Failed to create checkpoint prefix tensor.");
  }

  return RunSession(session,
                    &input, &checkpoint_tensor, 1,
                    nullptr, nullptr, 0,
                    &restore_op, 1,
                    status);
}

TF_Code RestoreCheckpoint(TF_Session* session, TF_Graph* graph, const char* checkpoint_prefix, TF_Status* status) {
  return RestoreCheckpoint(session, graph, checkpoint_prefix, "save/Const", "save/restore_all", status);
}

TF_Code RunSession(TF_Session* session,
                   const TF_Output* inputs, TF_Tensor* const* input_tensors, std::size_t ninputs,
                   const TF_Output* outputs, TF_Tensor** output_tensors, std::size_t noutputs,
                   TF_Status* status) {
  return RunSession(session,
                    inputs, input_tensors, ninputs,
                    outputs, output_tensors, noutputs,
                    nullptr, 0,
                    status);
}

TF_Code RunSession(TF_Session* session,
                   const TF_Output* inputs, TF_Tensor* const* input_tensors, std::size_t ninputs,
                   const TF_Output* outputs, TF_Tensor** output_tensors, std::size_t noutputs,
                   const TF_Operation* const* target_opers, std::size_t ntargets,
                   TF_Status* status) {
  if (session == nullptr) {
    return InvalidArgument(status, "Session must not be null.");
  }
  if (ninputs != 0 && inputs == nullptr) {
    return InvalidArgument(status, "Input operation array must not be null when input count is non-zero.");
  }
  if (ninputs != 0 && input_tensors == nullptr) {
    return InvalidArgument(status, "Input tensor array must not be null when input count is non-zero.");
  }
  if (noutputs != 0 && outputs == nullptr) {
    return InvalidArgument(status, "Output operation array must not be null when output count is non-zero.");
  }
  if (noutputs != 0 && output_tensors == nullptr) {
    return InvalidArgument(status, "Output tensor array must not be null when output count is non-zero.");
  }
  if (ntargets != 0 && target_opers == nullptr) {
    return InvalidArgument(status, "Target operation array must not be null when target count is non-zero.");
  }
  if (!FitsTensorFlowIntParameter(ninputs) || !FitsTensorFlowIntParameter(noutputs) || !FitsTensorFlowIntParameter(ntargets)) {
    return InvalidArgument(status, "Input, output, and target counts must fit TensorFlow C API int parameters.");
  }

  for (std::size_t i = 0; i < ninputs; ++i) {
    if (!IsValidOutput(inputs[i]) || input_tensors[i] == nullptr) {
      return InvalidArgument(status, "Each input must have a valid operation output and a non-null tensor.");
    }
  }
  for (std::size_t i = 0; i < noutputs; ++i) {
    if (!IsValidOutput(outputs[i])) {
      return InvalidArgument(status, "Each output must have a valid operation and output index.");
    }
    if (output_tensors[i] != nullptr) {
      return InvalidArgument(status, "Output tensor slots must be null to avoid overwriting owned tensors.");
    }
  }
  for (std::size_t i = 0; i < ntargets; ++i) {
    if (target_opers[i] == nullptr) {
      return InvalidArgument(status, "Each target operation must not be null.");
    }
  }

  const auto status_owner = UseOrCreateStatus(status);
  TF_SessionRun(session,
                nullptr, // Run options.
                inputs, input_tensors, static_cast<int>(ninputs), // Input tensors, input tensor values, number of inputs.
                outputs, output_tensors, static_cast<int>(noutputs), // Output tensors, output tensor values, number of outputs.
                target_opers, static_cast<int>(ntargets), // Target operations, number of targets.
                nullptr, // Run metadata.
                status // Output status.
  );

  return TF_GetCode(status);
}

TF_Code RunSession(TF_Session* session,
                   const std::vector<TF_Output>& inputs, const std::vector<TF_Tensor*>& input_tensors,
                   const std::vector<TF_Output>& outputs, std::vector<TF_Tensor*>& output_tensors,
                   TF_Status* status) {
  return RunSession(session, inputs, input_tensors, outputs, output_tensors, {}, status);
}

TF_Code RunSession(TF_Session* session,
                   const std::vector<TF_Output>& inputs, const std::vector<TF_Tensor*>& input_tensors,
                   const std::vector<TF_Output>& outputs, std::vector<TF_Tensor*>& output_tensors,
                   const std::vector<const TF_Operation*>& target_opers,
                   TF_Status* status) {
  if (inputs.size() != input_tensors.size() || outputs.size() != output_tensors.size()) {
    return InvalidArgument(status, "Input and output tensor counts must match operation counts.");
  }

  return RunSession(session,
                    inputs.data(), input_tensors.data(), input_tensors.size(),
                    outputs.data(), output_tensors.data(), output_tensors.size(),
                    target_opers.data(), target_opers.size(),
                    status);
}

TF_Tensor* CreateStringTensor(const std::int64_t* dims, std::size_t num_dims, const std::string_view* strings, std::size_t num_strings) {
  if (strings == nullptr && num_strings != 0) {
    return nullptr;
  }

  return CreateStringTensorImpl(dims, num_dims, num_strings, [strings](std::size_t i) {
    return strings[i];
  });
}

TF_Tensor* CreateStringTensor(const std::vector<std::int64_t>& dims, const std::vector<std::string>& strings) {
  return CreateStringTensorImpl(dims.data(), dims.size(), strings.size(), [&strings](std::size_t i) -> std::string_view {
    return strings[i];
  });
}

TF_Code detail::ValidateTensorData(const TF_Tensor* tensor, TF_DataType data_type, std::size_t element_size, TF_Status* status) {
  if (tensor == nullptr) {
    return InvalidArgument(status, "Tensor must not be null.");
  }
  if (TF_TensorType(tensor) != data_type) {
    return InvalidArgument(status, "Tensor type does not match the requested value type.");
  }
  const auto byte_size = TF_TensorByteSize(tensor);
  const auto element_count = TF_TensorElementCount(tensor);
  if (element_size == 0 || element_count < 0 ||
      static_cast<std::uint64_t>(element_count) > byte_size / element_size) {
    return InvalidArgument(status, "Tensor buffer is too small for its shape and value type.");
  }
  if (element_count != 0 && TF_TensorData(tensor) == nullptr) {
    return InvalidArgument(status, "Non-empty tensor data must not be null.");
  }
  SetStatus(status, TF_OK, "");
  return TF_OK;
}

TF_Code GetStringTensorElement(const TF_Tensor* tensor, std::size_t index, std::string& result, TF_Status* status) {
  const auto code = detail::ValidateTensorData(tensor, TF_STRING, sizeof(TF_TString), status);
  if (code != TF_OK) {
    return code;
  }
  if (index >= static_cast<std::size_t>(TF_TensorElementCount(tensor))) {
    return InvalidArgument(status, "String tensor index is out of range.");
  }

  const auto* str = static_cast<const TF_TString*>(TF_TensorData(tensor)) + index;
  result.assign(TF_StringGetDataPointer(str), TF_StringGetSize(str));
  return TF_OK;
}

TF_Code GetStringTensorData(const TF_Tensor* tensor, std::vector<std::string>& result, TF_Status* status) {
  const auto code = detail::ValidateTensorData(tensor, TF_STRING, sizeof(TF_TString), status);
  if (code != TF_OK) {
    return code;
  }

  const auto* strings = static_cast<const TF_TString*>(TF_TensorData(tensor));
  const auto size = static_cast<std::size_t>(TF_TensorElementCount(tensor));
  std::vector<std::string> values;
  values.reserve(size);
  for (std::size_t i = 0; i < size; ++i) {
    values.emplace_back(TF_StringGetDataPointer(&strings[i]), TF_StringGetSize(&strings[i]));
  }
  result = std::move(values);
  return TF_OK;
}

TF_Tensor* AllocateTensor(TF_DataType data_type, const std::int64_t* dims, std::size_t num_dims) {
  std::size_t expected_len = 0;
  if (!ExpectedTensorByteSize(data_type, dims, num_dims, expected_len)) {
    return nullptr;
  }

  return TF_AllocateTensor(data_type, dims, static_cast<int>(num_dims), expected_len);
}

TF_Tensor* AllocateTensor(TF_DataType data_type, const std::vector<std::int64_t>& dims) {
  return AllocateTensor(data_type, dims.data(), dims.size());
}

TF_Tensor* CreateTensor(TF_DataType data_type, const std::int64_t* dims, std::size_t num_dims, const void* data, std::size_t len) {
  if (data == nullptr && len != 0) {
    return nullptr;
  }

  std::size_t expected_len = 0;
  if (!ExpectedTensorByteSize(data_type, dims, num_dims, expected_len) || len != expected_len) {
    return nullptr;
  }

  auto tensor = TF_AllocateTensor(data_type, dims, static_cast<int>(num_dims), len);
  if (tensor == nullptr || len == 0) {
    return tensor;
  }

  auto tensor_data = TF_TensorData(tensor);
  if (tensor_data == nullptr) {
    DeleteTensor(tensor);
    return nullptr;
  }

  std::memcpy(tensor_data, data, len);
  return tensor;
}

void DeleteTensor(TF_Tensor* tensor) {
  if (tensor != nullptr) {
    TF_DeleteTensor(tensor);
  }
}

void DeleteTensors(std::vector<TF_Tensor*>& tensors) {
  for (auto& t : tensors) {
    DeleteTensor(t);
    t = nullptr;
  }
}

bool SetTensorData(TF_Tensor* tensor, const void* data, std::size_t len) {
  if (tensor == nullptr) {
    return false;
  }
  const auto data_type = TF_TensorType(tensor);
  const auto element_size = TF_DataTypeSize(data_type);
  // Validation rejects TF_STRING (element size 0) and guarantees data for a non-empty tensor.
  if (detail::ValidateTensorData(tensor, data_type, element_size, nullptr) != TF_OK ||
      len != static_cast<std::size_t>(TF_TensorElementCount(tensor)) * element_size) {
    return false;
  }
  if (len == 0) {
    return true;
  }
  if (data == nullptr) {
    return false;
  }

  std::memmove(TF_TensorData(tensor), data, len);
  return true;
}

TF_Code GetTensorShape(TF_Graph* graph, const TF_Output& output, std::optional<std::vector<std::int64_t>>& result, TF_Status* status) {
  if (graph == nullptr || !IsValidOutput(output)) {
    return InvalidArgument(status, "Graph and operation output must be valid.");
  }

  const auto status_owner = UseOrCreateStatus(status);
  // Shape queries may leave status untouched on success.
  TF_SetStatus(status, TF_OK, "");
  const auto num_dims = TF_GraphGetTensorNumDims(graph, output, status);
  if (TF_GetCode(status) != TF_OK) {
    return TF_GetCode(status);
  }
  if (num_dims < 0) {
    result.reset();
    return TF_OK;
  }

  std::vector<std::int64_t> dims(num_dims);
  TF_GraphGetTensorShape(graph, output, dims.data(), num_dims, status);
  if (TF_GetCode(status) != TF_OK) {
    return TF_GetCode(status);
  }
  result = std::move(dims);
  return TF_OK;
}

TF_SessionOptions* CreateSessionOptions(double gpu_memory_fraction, TF_Status* status) {
  // See https://github.com/Neargye/hello_tf_c_api/issues/21 for details.
  if (!std::isfinite(gpu_memory_fraction) || gpu_memory_fraction < 0.0 || gpu_memory_fraction > 1.0) {
    SetStatus(status, TF_INVALID_ARGUMENT, "gpu_memory_fraction must be finite and in the range [0.0, 1.0].");
    return nullptr;
  }

  return CreateConfiguredSessionOptions(detail::SerializeGpuMemoryConfig(gpu_memory_fraction), status);
}

TF_SessionOptions* CreateSessionOptions(std::int32_t intra_op_parallelism_threads, std::int32_t inter_op_parallelism_threads, TF_Status* status) {
  // See https://github.com/tensorflow/tensorflow/issues/13853 for details.
  if (intra_op_parallelism_threads < 0 || inter_op_parallelism_threads < 0) {
    SetStatus(status, TF_INVALID_ARGUMENT, "Thread counts must be non-negative.");
    return nullptr;
  }

  return CreateConfiguredSessionOptions(detail::SerializeThreadConfig(intra_op_parallelism_threads, inter_op_parallelism_threads), status);
}

void DeleteSessionOptions(TF_SessionOptions* options) {
  if (options != nullptr) {
    TF_DeleteSessionOptions(options);
  }
}

const char* DataTypeToString(TF_DataType data_type) {
  switch (data_type) {
    case TF_FLOAT:
      return "TF_FLOAT";
    case TF_DOUBLE:
      return "TF_DOUBLE";
    case TF_INT32:
      return "TF_INT32";
    case TF_UINT8:
      return "TF_UINT8";
    case TF_INT16:
      return "TF_INT16";
    case TF_INT8:
      return "TF_INT8";
    case TF_STRING:
      return "TF_STRING";
    case TF_COMPLEX64:
      return "TF_COMPLEX64";
    case TF_INT64:
      return "TF_INT64";
    case TF_BOOL:
      return "TF_BOOL";
    case TF_QINT8:
      return "TF_QINT8";
    case TF_QUINT8:
      return "TF_QUINT8";
    case TF_QINT32:
      return "TF_QINT32";
    case TF_BFLOAT16:
      return "TF_BFLOAT16";
    case TF_QINT16:
      return "TF_QINT16";
    case TF_QUINT16:
      return "TF_QUINT16";
    case TF_UINT16:
      return "TF_UINT16";
    case TF_COMPLEX128:
      return "TF_COMPLEX128";
    case TF_HALF:
      return "TF_HALF";
    case TF_RESOURCE:
      return "TF_RESOURCE";
    case TF_VARIANT:
      return "TF_VARIANT";
    case TF_UINT32:
      return "TF_UINT32";
    case TF_UINT64:
      return "TF_UINT64";
    case TF_FLOAT8_E5M2:
      return "TF_FLOAT8_E5M2";
    case TF_FLOAT8_E4M3FN:
      return "TF_FLOAT8_E4M3FN";
    case TF_FLOAT8_E4M3FNUZ:
      return "TF_FLOAT8_E4M3FNUZ";
    case TF_FLOAT8_E4M3B11FNUZ:
      return "TF_FLOAT8_E4M3B11FNUZ";
    case TF_FLOAT8_E5M2FNUZ:
      return "TF_FLOAT8_E5M2FNUZ";
    case TF_INT4:
      return "TF_INT4";
    case TF_UINT4:
      return "TF_UINT4";
    case TF_INT2:
      return "TF_INT2";
    case TF_UINT2:
      return "TF_UINT2";
    case TF_FLOAT4_E2M1FN:
      return "TF_FLOAT4_E2M1FN";
    default:
      return "Unknown";
  }
}

} // namespace tf_utils
