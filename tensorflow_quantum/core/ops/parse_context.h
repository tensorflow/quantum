/* Copyright 2020 The TensorFlow Quantum Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef TFQ_CORE_OPS_PARSE_CONTEXT
#define TFQ_CORE_OPS_PARSE_CONTEXT

#include "absl/synchronization/mutex.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/lib/core/status.h"

// Syncs a threads work status with some global status.
#define NESTED_FN_STATUS_SYNC(global_status, local_status, global_lock) \
  do {                                                                  \
    const ::tensorflow::Status tfq_sync_status = (local_status);        \
    if (TF_PREDICT_FALSE(!tfq_sync_status.ok())) {                      \
      ::absl::MutexLock tfq_sync_lock(&(global_lock));                  \
      (global_status) = tfq_sync_status;                                \
      return;                                                           \
    }                                                                   \
  } while (0)

#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "tensorflow_quantum/core/proto/pauli_sum.pb.h"
#include "tensorflow_quantum/core/proto/program.pb.h"

namespace tfq {

// Simplest Program proto parsing
tensorflow::Status ParsePrograms(tensorflow::OpKernelContext* context,
                                 const std::string& input_name,
                                 std::vector<tfq::proto::Program>* programs);

// Simplest Program proto parsing in 2D.
tensorflow::Status ParsePrograms2D(
    tensorflow::OpKernelContext* context, const std::string& input_name,
    std::vector<std::vector<tfq::proto::Program>>* programs);

// Parses a vector of programs along with another vector of programs to append
tensorflow::Status GetProgramsAndProgramsToAppend(
    tensorflow::OpKernelContext* context,
    std::vector<tfq::proto::Program>* programs,
    std::vector<tfq::proto::Program>* programs_to_append);

// A parameter map is a mapping from the name of the parameter to the index in
// the input parameter value tensor (for gradient computations) and the value
// of the parameter (for forward computation).
typedef absl::flat_hash_map<std::string, std::pair<int, float>> SymbolMap;

// Upper bounds on circuit qubit counts accepted by simulation ops, derived from
// a 256 TiB (2^48-byte) classical memory ceiling and a 1,000,000-qubit circuit
// limit:
// - Dense state-vector ops store 2^n complex<float> amplitudes (8 * 2^n bytes
//   per state vector): at n = 43 a single vector takes 64 TiB, 2-buffer ops
//   (batch-1 state output + workspace, expectation, inner product) take
//   128 TiB, and 3-buffer large-n gradient ops take 192 TiB. At n = 44
//   (128 TiB per vector), 3-buffer ops require 384 TiB and 2-buffer ops hit
//   256 TiB with zero headroom.
// - Dense unitary ops store 2^n x 2^n complex<float> entries (8 * 2^(2n) bytes
//   per matrix): at n = 21 each matrix takes 32 TiB (64 TiB across workspace
//   and batch-1 output), whereas n = 22 (128 TiB per matrix) hits 256 TiB with
//   zero headroom.
// - 1D MPS simulation scales linearly with n up to the 1,000,000-qubit circuit
//   limit.
// Enforcing these bounds during input parsing prevents undefined behavior in
// `1 << n` shifts and TensorShape CHECK-failures on unsimulatable circuits.
inline constexpr int kMaxStateVectorQubits = 43;
inline constexpr int kMaxUnitaryQubits = 21;
inline constexpr int kMaxMPSQubits = 1000000;
static_assert(kMaxStateVectorQubits >= 0 && kMaxStateVectorQubits < 63,
              "kMaxStateVectorQubits must keep (int64_t{1} << n) valid.");
static_assert(kMaxUnitaryQubits >= 0 && 2 * kMaxUnitaryQubits < 63,
              "kMaxUnitaryQubits must keep (int64_t{1} << (2 * n)) valid.");
static_assert(kMaxMPSQubits >= 0, "kMaxMPSQubits must be non-negative.");

// Parses Cirq Program protos out of the 'programs' input tensor, resolves
// QubitIds inside each Program (and optionally PauliSums), and verifies that
// `max_num_qubits >= 0` and every circuit's qubit count is in
// [0, max_num_qubits].
tensorflow::Status GetProgramsAndNumQubits(
    tensorflow::OpKernelContext* context,
    std::vector<tfq::proto::Program>* programs, std::vector<int>* num_qubits,
    std::vector<std::vector<tfq::proto::PauliSum>>* p_sums = nullptr,
    bool swap_endianness = false, int max_num_qubits = kMaxStateVectorQubits);

// Parses Cirq Program protos out of the 'programs' and 'other_programs' input
// tensors, resolves QubitIds ensuring exact qubit matching across paired
// programs, and verifies that `max_num_qubits >= 0` and every circuit's qubit
// count is in [0, max_num_qubits].
tensorflow::Status GetProgramsAndNumQubits(
    tensorflow::OpKernelContext* context,
    std::vector<tfq::proto::Program>* programs, std::vector<int>* num_qubits,
    std::vector<std::vector<tfq::proto::Program>>* other_programs,
    int max_num_qubits = kMaxStateVectorQubits);

// Parses PauliSum protos out of the 'pauli_sums' input tensor. Note this
// function does NOT resolve QubitID's as any paulisum needs a reference
// program to "discover" all of the active qubits and define the ordering.
tensorflow::Status GetPauliSums(
    tensorflow::OpKernelContext* context,
    std::vector<std::vector<tfq::proto::PauliSum>>* p_sums);

// Parses the input context to construct the SymbolMaps for the entire batch.
// The two input Tensors are expected to be of size:
//
// symbol_names : [max_num_symbols]
// symbol_values: [batch_size, max_num_symbols]
//
// and the returns 'maps' is of size [batch_size], where each map contains all
// of the input symbols and their associated value.
tensorflow::Status GetSymbolMaps(tensorflow::OpKernelContext* context,
                                 std::vector<SymbolMap>* maps);

// Upper bound on the number of samples accepted for any single circuit or
// pauli sum. The per-thread work split in BalanceTrajectory and in the noisy
// ops' ComputeSmall uses int arithmetic such as
// (num_samples + num_threads - 1) / num_threads, which overflows when
// num_samples is near INT_MAX; the resulting negative chunk sizes make the
// worker threads skip sampling and leave the output tensor uninitialized.
// 1e7 is far above practical shot counts while leaving more than 200x
// headroom to INT_MAX for any thread count.
inline constexpr int kMaxNumSamples = 10000000;

// Parses the number of samples from the 'num_samples' input tensor. Every
// element must be in the range [1, kMaxNumSamples].
tensorflow::Status GetNumSamples(
    tensorflow::OpKernelContext* context,
    std::vector<std::vector<int>>* parsed_num_samples);

// Parses the 'num_samples' input tensor when it is expected to only
//   contain one element. The element must be in the range
//   [0, kMaxNumSamples]; 0 is legal because the sampling ops return an empty
//   result for it.
tensorflow::Status GetIndividualSample(tensorflow::OpKernelContext* context,
                                       int* n_samples);

// Parses the downstream gradients tensor. Used by adjoint op.
tensorflow::Status GetPrevGrads(
    tensorflow::OpKernelContext* context,
    std::vector<std::vector<float>>* parsed_prev_grads);

}  // namespace tfq

#endif  // TFQ_CORE_OPS_PARSE_CONTEXT
