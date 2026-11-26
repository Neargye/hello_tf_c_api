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

#pragma once

#if defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 4190)
#endif

#include <tensorflow/c/c_api.h> // TensorFlow C API header.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tf_utils {

namespace detail {

// TF_DataType has no enumerator 0, so it marks element types without a TensorFlow mapping.
template <typename T>
inline constexpr TF_DataType kTensorDataType = static_cast<TF_DataType>(0);
template <> inline constexpr TF_DataType kTensorDataType<float> = TF_FLOAT;
template <> inline constexpr TF_DataType kTensorDataType<double> = TF_DOUBLE;
template <> inline constexpr TF_DataType kTensorDataType<std::int8_t> = TF_INT8;
template <> inline constexpr TF_DataType kTensorDataType<std::uint8_t> = TF_UINT8;
template <> inline constexpr TF_DataType kTensorDataType<std::int16_t> = TF_INT16;
template <> inline constexpr TF_DataType kTensorDataType<std::uint16_t> = TF_UINT16;
template <> inline constexpr TF_DataType kTensorDataType<std::int32_t> = TF_INT32;
template <> inline constexpr TF_DataType kTensorDataType<std::uint32_t> = TF_UINT32;
template <> inline constexpr TF_DataType kTensorDataType<std::int64_t> = TF_INT64;
template <> inline constexpr TF_DataType kTensorDataType<std::uint64_t> = TF_UINT64;

TF_Code ValidateTensorData(const TF_Tensor* tensor, TF_DataType data_type, std::size_t element_size, TF_Status* status);

// Serialized ConfigProto bytes passed to TF_SetConfig by CreateSessionOptions. Arguments are not validated here.
std::vector<std::uint8_t> SerializeGpuMemoryConfig(double gpu_memory_fraction);
std::vector<std::uint8_t> SerializeThreadConfig(std::int32_t intra_op_parallelism_threads, std::int32_t inter_op_parallelism_threads);

} // namespace detail

TF_Graph* LoadGraph(const char* graph_path, TF_Status* status = nullptr);

void DeleteGraph(TF_Graph* graph);

// Options are borrowed for this call. Passing nullptr selects the TensorFlow defaults.
TF_Session* CreateSession(TF_Graph* graph, TF_Status* status, const TF_SessionOptions* options = nullptr);

// Closes and deletes the session. A null session is a no-op that returns TF_OK.
// On a close error the session is still deleted, and status keeps the close error.
TF_Code DeleteSession(TF_Session* session, TF_Status* status = nullptr);

TF_Code RestoreCheckpoint(TF_Session* session, TF_Graph* graph,
                          const char* checkpoint_prefix,
                          const char* checkpoint_prefix_input_operation_name, const char* restore_operation_name,
                          TF_Status* status = nullptr);

TF_Code RestoreCheckpoint(TF_Session* session, TF_Graph* graph, const char* checkpoint_prefix, TF_Status* status = nullptr);

// Pass operations from the session's graph.
// All output tensor slots must be nullptr. The caller owns the returned tensors;
// delete them and reset the slots to nullptr before reusing the output array.
TF_Code RunSession(TF_Session* session,
                   const TF_Output* inputs, TF_Tensor* const* input_tensors, std::size_t ninputs,
                   const TF_Output* outputs, TF_Tensor** output_tensors, std::size_t noutputs,
                   TF_Status* status = nullptr);

TF_Code RunSession(TF_Session* session,
                   const TF_Output* inputs, TF_Tensor* const* input_tensors, std::size_t ninputs,
                   const TF_Output* outputs, TF_Tensor** output_tensors, std::size_t noutputs,
                   const TF_Operation* const* target_opers, std::size_t ntargets,
                   TF_Status* status = nullptr);

TF_Code RunSession(TF_Session* session,
                   const std::vector<TF_Output>& inputs, const std::vector<TF_Tensor*>& input_tensors,
                   const std::vector<TF_Output>& outputs, std::vector<TF_Tensor*>& output_tensors,
                   TF_Status* status = nullptr);

TF_Code RunSession(TF_Session* session,
                   const std::vector<TF_Output>& inputs, const std::vector<TF_Tensor*>& input_tensors,
                   const std::vector<TF_Output>& outputs, std::vector<TF_Tensor*>& output_tensors,
                   const std::vector<const TF_Operation*>& target_opers,
                   TF_Status* status = nullptr);

TF_Tensor* CreateTensor(TF_DataType data_type, const std::int64_t* dims, std::size_t num_dims, const void* data, std::size_t len);

template <typename T>
TF_Tensor* CreateTensor(const std::vector<std::int64_t>& dims, const std::vector<T>& data) {
  static_assert(detail::kTensorDataType<T> != 0, "Use CreateStringTensor for TF_STRING and supported arithmetic types for numeric tensors.");
  return CreateTensor(detail::kTensorDataType<T>, dims.data(), dims.size(), data.data(), data.size() * sizeof(T));
}

TF_Tensor* CreateStringTensor(const std::int64_t* dims, std::size_t num_dims, const std::string_view* strings, std::size_t num_strings);

TF_Tensor* CreateStringTensor(const std::vector<std::int64_t>& dims, const std::vector<std::string>& strings);

// Checked readers return TF_OK for valid empty values and leave result unchanged on error.
TF_Code GetStringTensorElement(const TF_Tensor* tensor, std::size_t index, std::string& result, TF_Status* status = nullptr);

TF_Code GetStringTensorData(const TF_Tensor* tensor, std::vector<std::string>& result, TF_Status* status = nullptr);

// Allocate fixed-size tensor storage. Fill its contents before reading.
TF_Tensor* AllocateTensor(TF_DataType data_type, const std::int64_t* dims, std::size_t num_dims);

TF_Tensor* AllocateTensor(TF_DataType data_type, const std::vector<std::int64_t>& dims);

void DeleteTensor(TF_Tensor* tensor);

// Release each tensor and reset its slot to nullptr. The vector keeps its size.
void DeleteTensors(std::vector<TF_Tensor*>& tensors);

// Writes to the existing buffer. Reuse it only after all readers have finished.
// Outputs and graph state (such as an assigned variable) can retain the buffer after RunSession.
bool SetTensorData(TF_Tensor* tensor, const void* data, std::size_t len);

template <typename T>
bool SetTensorData(TF_Tensor* tensor, const std::vector<T>& data) {
  static_assert(detail::kTensorDataType<T> != 0, "Unsupported TensorFlow tensor value type.");
  if (tensor == nullptr || TF_TensorType(tensor) != detail::kTensorDataType<T>) {
    return false;
  }
  return SetTensorData(tensor, data.data(), data.size() * sizeof(T));
}

// Returns TF_OK for a valid empty tensor; leaves result unchanged on error.
template <typename T>
TF_Code GetTensorData(const TF_Tensor* tensor, std::vector<T>& result, TF_Status* status = nullptr) {
  static_assert(detail::kTensorDataType<T> != 0, "Use GetStringTensorData for TF_STRING and supported arithmetic types for numeric tensors.");
  const auto code = detail::ValidateTensorData(tensor, detail::kTensorDataType<T>, sizeof(T), status);
  if (code != TF_OK) {
    return code;
  }

  // An empty tensor may have null data; a null pointer plus zero is still an empty range.
  const auto* data = static_cast<const T*>(TF_TensorData(tensor));
  result.assign(data, data + TF_TensorElementCount(tensor));
  return TF_OK;
}

// On TF_OK: nullopt means unknown rank, an empty vector means scalar, and -1 dimensions are unknown. On error, result is unchanged.
TF_Code GetTensorShape(TF_Graph* graph, const TF_Output& output, std::optional<std::vector<std::int64_t>>& result, TF_Status* status = nullptr);

// Sets GPUOptions.per_process_gpu_memory_fraction in [0.0, 1.0]; 0.0 keeps TensorFlow's default.
// Also enables GPUOptions.allow_growth and ConfigProto.allow_soft_placement.
TF_SessionOptions* CreateSessionOptions(double gpu_memory_fraction, TF_Status* status = nullptr);

// Sets ConfigProto.intra_op_parallelism_threads and inter_op_parallelism_threads; 0 lets TensorFlow choose.
TF_SessionOptions* CreateSessionOptions(std::int32_t intra_op_parallelism_threads, std::int32_t inter_op_parallelism_threads, TF_Status* status = nullptr);

void DeleteSessionOptions(TF_SessionOptions* options);

const char* DataTypeToString(TF_DataType data_type);

} // namespace tf_utils

#if defined(_MSC_VER)
#  pragma warning(pop)
#endif
