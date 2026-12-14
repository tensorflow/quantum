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

#include <cmath>
#include <limits>
#include <string>
#include <utility>

#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/shape_inference.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/lib/core/status.h"
#include "tensorflow/core/lib/core/threadpool.h"
#include "tensorflow_quantum/core/ops/parse_context.h"
#include "tensorflow_quantum/core/ops/tfq_simulate_utils.h"
#include "tensorflow_quantum/core/proto/program.pb.h"

namespace tfq {

using ::tensorflow::Status;
using ::tensorflow::Tensor;
using ::tfq::proto::Arg;
using ::tfq::proto::ArgValue;
using ::tfq::proto::Circuit;
using ::tfq::proto::Moment;
using ::tfq::proto::Operation;
using ::tfq::proto::Program;

class TfqPsDecomposeOp : public tensorflow::OpKernel {
 public:
  explicit TfqPsDecomposeOp(tensorflow::OpKernelConstruction *context)
      : OpKernel(context) {}

  void Compute(tensorflow::OpKernelContext *context) override {
    std::vector<Program> programs;

    const int num_inputs = context->num_inputs();
    OP_REQUIRES(context, num_inputs == 1,
                tensorflow::errors::InvalidArgument(absl::StrCat(
                    "Expected 1 inputs, got ", num_inputs, " inputs.")));

    OP_REQUIRES_OK(context, ParsePrograms(context, "programs", &programs));

    tensorflow::Tensor *output = nullptr;
    OP_REQUIRES_OK(context, context->allocate_output(
                                0, context->input(0).shape(), &output));
    auto output_tensor = output->flat<tensorflow::tstring>();

    const int max_buffer_moments = 5;

    Status parse_status;
    absl::Mutex p_lock;
    auto record_error = [&](const Status &status) {
      p_lock.Lock();
      parse_status = status;
      p_lock.Unlock();
      return false;
    };
    auto find_arg = [&](const Operation &op, absl::string_view key,
                        const Arg **out) {
      const auto it = op.args().find(key);
      if (TF_PREDICT_FALSE(it == op.args().end())) {
        return record_error(tensorflow::errors::InvalidArgument(
            absl::StrCat("Could not find arg: ", key, " in op.")));
      }
      *out = &it->second;
      return true;
    };
    auto check_qubits_size = [&](const Operation &op, int expected) {
      if (TF_PREDICT_FALSE(op.qubits_size() != expected)) {
        return record_error(tensorflow::errors::InvalidArgument(
            absl::StrCat("Operation ", op.gate().id(), " expects ", expected,
                         " qubit(s) but got ", op.qubits_size(), ".")));
      }
      return true;
    };

    auto DoWork = [&](int64_t start, int64_t end) {
      for (int64_t i = start; i < end; i++) {
        Program cur_program = programs.at(i);
        Program new_program;
        std::string temp;
        new_program.mutable_language()->set_gate_set("tfq_gate_set");
        new_program.mutable_circuit()->set_scheduling_strategy(
            Circuit::MOMENT_BY_MOMENT);
        for (int j = 0; j < cur_program.circuit().moments().size(); j++) {
          Moment cur_moment(cur_program.circuit().moments().at(j));
          std::vector<Moment> temp_moment_list(max_buffer_moments, Moment());
          int num_extra_moments = 0;
          for (int k = 0; k < cur_moment.operations().size(); k++) {
            Operation cur_op = cur_moment.operations().at(k);
            if (cur_op.gate().id() == "PISP") {
              const Arg *exponent = nullptr;
              const Arg *phase_exponent = nullptr;
              if (!find_arg(cur_op, "exponent", &exponent) ||
                  !find_arg(cur_op, "phase_exponent", &phase_exponent) ||
                  !check_qubits_size(cur_op, 2)) {
                return;
              }
              if (exponent->arg_case() == Arg::ArgCase::kSymbol ||
                  phase_exponent->arg_case() == Arg::ArgCase::kSymbol) {
                // Decompose cirq.PhasedISwapPowGate only if it is
                // parameterized.
                num_extra_moments = 5;
                Operation new_op;
                Operation xx_op;
                Operation yy_op;
                Status status = getOpForISP(cur_op, "XXP", *exponent, &xx_op);
                if (TF_PREDICT_FALSE(!status.ok())) {
                  record_error(status);
                  return;
                }
                status = getOpForISP(cur_op, "YYP", *exponent, &yy_op);
                if (TF_PREDICT_FALSE(!status.ok())) {
                  record_error(status);
                  return;
                }

                new_op = getOpForPISP(cur_op, 0, 0);
                cur_moment.mutable_operations()->at(k) = new_op;
                new_op = getOpForPISP(cur_op, 1, 1);
                *temp_moment_list[0].add_operations() = new_op;
                *temp_moment_list[1].add_operations() = std::move(xx_op);
                *temp_moment_list[2].add_operations() = std::move(yy_op);
                new_op = getOpForPISP(cur_op, 1, 0);
                *temp_moment_list[3].add_operations() = new_op;
                new_op = getOpForPISP(cur_op, 0, 1);
                *temp_moment_list[4].add_operations() = new_op;
              }
            } else if (cur_op.gate().id() == "ISP") {
              const Arg *exponent = nullptr;
              if (!find_arg(cur_op, "exponent", &exponent) ||
                  !check_qubits_size(cur_op, 2)) {
                return;
              }
              if (exponent->arg_case() == Arg::ArgCase::kSymbol) {
                // Decompose cirq.ISwapPowGate only if it is parameterized.
                if (num_extra_moments == 0) num_extra_moments = 1;
                Operation xx_op;
                Operation yy_op;
                Status status = getOpForISP(cur_op, "XXP", *exponent, &xx_op);
                if (TF_PREDICT_FALSE(!status.ok())) {
                  record_error(status);
                  return;
                }
                status = getOpForISP(cur_op, "YYP", *exponent, &yy_op);
                if (TF_PREDICT_FALSE(!status.ok())) {
                  record_error(status);
                  return;
                }
                cur_moment.mutable_operations()->at(k) = std::move(xx_op);
                *temp_moment_list[0].add_operations() = std::move(yy_op);
              }
            } else if (cur_op.gate().id() == "PXP") {
              const Arg *exponent = nullptr;
              const Arg *phase_exponent = nullptr;
              if (!find_arg(cur_op, "exponent", &exponent) ||
                  !find_arg(cur_op, "phase_exponent", &phase_exponent) ||
                  !check_qubits_size(cur_op, 1)) {
                return;
              }
              if (exponent->arg_case() == Arg::ArgCase::kSymbol ||
                  phase_exponent->arg_case() == Arg::ArgCase::kSymbol) {
                // Decompose cirq.PhasedXPowGate only if it is parameterized.
                num_extra_moments = 2;
                Operation new_op;
                new_op = getOpForPXP(cur_op, "ZP", "phase_exponent", true);
                cur_moment.mutable_operations()->at(k) = new_op;
                new_op = getOpForPXP(cur_op, "XP", "exponent", false);
                *temp_moment_list[0].add_operations() = new_op;
                new_op = getOpForPXP(cur_op, "ZP", "phase_exponent", false);
                *temp_moment_list[1].add_operations() = new_op;
              }
            } else if (cur_op.gate().id() == "FSIM") {
              const Arg *theta = nullptr;
              const Arg *phi = nullptr;
              if (!find_arg(cur_op, "theta", &theta) ||
                  !find_arg(cur_op, "phi", &phi) ||
                  !check_qubits_size(cur_op, 2)) {
                return;
              }
              if (theta->arg_case() == Arg::ArgCase::kSymbol ||
                  phi->arg_case() == Arg::ArgCase::kSymbol) {
                // Decompose cirq.FSimGate only if it is parameterized.
                num_extra_moments = 2;
                Operation new_op;
                new_op = getOpForFSIM(cur_op, "XXP", "theta", true);
                cur_moment.mutable_operations()->at(k) = new_op;
                new_op = getOpForFSIM(cur_op, "YYP", "theta", true);
                *temp_moment_list[0].add_operations() = new_op;
                new_op = getOpForFSIM(cur_op, "CZP", "phi", false);
                *temp_moment_list[1].add_operations() = new_op;
              }
            }
          }
          *new_program.mutable_circuit()->add_moments() = cur_moment;
          if (num_extra_moments > 0) {
            for (int l = 0; l < num_extra_moments; l++) {
              *new_program.mutable_circuit()->add_moments() =
                  temp_moment_list[l];
            }
          }
        }
        new_program.SerializeToString(&temp);
        output_tensor(i) = temp;
      }
    };

    const int block_size = GetBlockSize(context, programs.size());
    context->device()
        ->tensorflow_cpu_worker_threads()
        ->workers->TransformRangeConcurrently(block_size, programs.size(),
                                              DoWork);
    OP_REQUIRES_OK(context, parse_status);
  }

 private:
  static Status getArgDoubleValue(const Arg &arg, absl::string_view key,
                                  double *out) {
    if (TF_PREDICT_FALSE(arg.arg_case() != Arg::ArgCase::kArgValue)) {
      return tensorflow::errors::InvalidArgument(
          absl::StrCat("Expected numeric arg value for ", key, "."));
    }
    const auto &val = arg.arg_value();
    switch (val.arg_value_case()) {
      case ArgValue::ArgValueCase::kFloatValue:
        *out = static_cast<double>(val.float_value());
        return ::tensorflow::Status();
      case ArgValue::ArgValueCase::kDoubleValue:
        *out = val.double_value();
        return ::tensorflow::Status();
      default:
        return tensorflow::errors::InvalidArgument(
            absl::StrCat("Expected float or double arg value for ", key, "."));
    }
  }

  static Status narrowToFloat(double value, absl::string_view key, float *out) {
    // Reject non-finite values (including double-overflowed products) and
    // finite values outside float range to avoid UB on narrowing.
    if (TF_PREDICT_FALSE(
            !std::isfinite(value) ||
            std::fabs(value) >
                static_cast<double>(std::numeric_limits<float>::max()))) {
      return tensorflow::errors::InvalidArgument(
          absl::StrCat("Numeric value for ", key,
                       " is non-finite or overflows float range."));
    }
    float narrowed = static_cast<float>(value);
    // Normalize -0.0f so zero values serialize consistently.
    if (narrowed == 0.0f) {
      narrowed = 0.0f;
    }
    *out = narrowed;
    return ::tensorflow::Status();
  }

  // Helper functions for decompositions of ISwapPowGate, PhasedX, FSIM,
  //  PhasedISwapPow.
  static Status getOpForISP(const Operation &cur_op, const std::string &id,
                            const Arg &target_exponent, Operation *new_op) {
    // Step 1. parse the current op.
    const auto &cur_op_map = cur_op.args();
    const auto scalar_it = cur_op_map.find("exponent_scalar");
    double cur_exponent_scalar = 1.0;
    if (scalar_it != cur_op_map.end()) {
      Status status = getArgDoubleValue(scalar_it->second, "exponent_scalar",
                                        &cur_exponent_scalar);
      if (TF_PREDICT_FALSE(!status.ok())) {
        return status;
      }
    }
    const auto &cur_op_qubits = cur_op.qubits();
    // Step 2. create a new op.
    new_op->Clear();
    new_op->mutable_gate()->set_id(id);
    // Step 3. add global_shift, exponent_scalar, exponent.
    auto &new_op_map = *new_op->mutable_args();
    new_op_map["global_shift"].mutable_arg_value()->set_float_value(-0.5f);
    switch (target_exponent.arg_case()) {
      case Arg::ArgCase::kSymbol: {
        if (TF_PREDICT_FALSE(target_exponent.symbol().empty())) {
          return tensorflow::errors::InvalidArgument(
              "Empty symbol name in arg: exponent.");
        }
        float scaled_scalar = 0.0f;
        Status status = narrowToFloat(-0.5 * cur_exponent_scalar,
                                      "exponent_scalar", &scaled_scalar);
        if (TF_PREDICT_FALSE(!status.ok())) {
          return status;
        }
        new_op_map["exponent_scalar"].mutable_arg_value()->set_float_value(
            scaled_scalar);
        new_op_map["exponent"].set_symbol(target_exponent.symbol());
        break;
      }
      case Arg::ArgCase::kArgValue: {
        double numeric_exp = 0.0;
        Status status =
            getArgDoubleValue(target_exponent, "exponent", &numeric_exp);
        if (TF_PREDICT_FALSE(!status.ok())) {
          return status;
        }
        // Fold any scalar multiplier from partial resolution into the numeric
        // exponent in double precision before narrowing.
        float scaled_exp = 0.0f;
        status = narrowToFloat(-0.5 * cur_exponent_scalar * numeric_exp,
                               "exponent", &scaled_exp);
        if (TF_PREDICT_FALSE(!status.ok())) {
          return status;
        }
        new_op_map["exponent_scalar"].mutable_arg_value()->set_float_value(
            1.0f);
        new_op_map["exponent"].mutable_arg_value()->set_float_value(scaled_exp);
        break;
      }
      default:
        return tensorflow::errors::InvalidArgument(
            "Unsupported arg type for exponent in op.");
    }
    // Copy over control metadata.
    const auto cq_it = cur_op_map.find("control_qubits");
    new_op_map["control_qubits"].mutable_arg_value()->set_string_value(
        (cq_it != cur_op_map.end()) ? cq_it->second.arg_value().string_value()
                                    : "");
    const auto cv_it = cur_op_map.find("control_values");
    new_op_map["control_values"].mutable_arg_value()->set_string_value(
        (cv_it != cur_op_map.end()) ? cv_it->second.arg_value().string_value()
                                    : "");
    // Step 4. add qubits.
    *new_op->mutable_qubits() = {cur_op_qubits.begin(), cur_op_qubits.end()};
    return ::tensorflow::Status();
  }

  Operation getOpForPXP(Operation &cur_op, std::string id, std::string key,
                        bool sign_flip = false) {
    // Step 1. parse the current op.
    auto &cur_op_map = *cur_op.mutable_args();
    auto &cur_op_qubits = cur_op.qubits();
    auto target_exponent = cur_op_map[key];
    float target_exponent_scalar =
        cur_op_map[absl::StrCat(key, "_scalar")].arg_value().float_value();
    float sign = (sign_flip) ? -1.0 : 1.0;
    // Step 2. create a new op.
    Operation new_op;
    new_op.mutable_gate()->set_id(id);
    // Step 3. add global_shift, exponent_scalar, exponent.
    auto &new_op_map = *new_op.mutable_args();
    new_op_map["global_shift"].mutable_arg_value()->set_float_value(0.0);
    switch (target_exponent.arg_case()) {
      case Arg::ArgCase::kSymbol:
        new_op_map["exponent_scalar"].mutable_arg_value()->set_float_value(
            sign * target_exponent_scalar);
        new_op_map["exponent"].set_symbol(target_exponent.symbol());
        break;
      case Arg::ArgCase::kArgValue:
        new_op_map["exponent_scalar"].mutable_arg_value()->set_float_value(1.0);
        new_op_map["exponent"].mutable_arg_value()->set_float_value(
            sign * target_exponent.arg_value().float_value());
        break;
      case Arg::ArgCase::kFunc:
        // TODO(jaeyoo) : support this if prepared.
        break;
      default:
        break;
    }
    // Step 4. add qubits.
    *new_op.mutable_qubits() = {cur_op_qubits.begin(), cur_op_qubits.end()};
    // Copy over control metadata.
    new_op_map["control_qubits"].mutable_arg_value()->set_string_value(
        cur_op_map["control_qubits"].arg_value().string_value());
    new_op_map["control_values"].mutable_arg_value()->set_string_value(
        cur_op_map["control_values"].arg_value().string_value());
    return new_op;
  }

  Operation getOpForPISP(Operation &cur_op, bool sign_flip, bool use_target) {
    // Step 1. parse the current op.
    auto &cur_op_map = *cur_op.mutable_args();
    auto &cur_op_qubits = cur_op.qubits();
    auto target_exponent = cur_op_map["phase_exponent"];
    float target_exponent_scalar =
        cur_op_map["phase_exponent_scalar"].arg_value().float_value();
    float sign = (sign_flip) ? -1.0 : 1.0;
    // Step 2. create a new op.
    Operation new_op;
    new_op.mutable_gate()->set_id("ZP");
    // Step 3. add global_shift, exponent_scalar, exponent.
    auto &new_op_map = *new_op.mutable_args();
    new_op_map["global_shift"].mutable_arg_value()->set_float_value(0.0);
    switch (target_exponent.arg_case()) {
      case Arg::ArgCase::kSymbol:
        new_op_map["exponent_scalar"].mutable_arg_value()->set_float_value(
            sign * target_exponent_scalar);
        new_op_map["exponent"].set_symbol(target_exponent.symbol());
        break;
      case Arg::ArgCase::kArgValue:
        new_op_map["exponent_scalar"].mutable_arg_value()->set_float_value(1.0);
        new_op_map["exponent"].mutable_arg_value()->set_float_value(
            sign * target_exponent.arg_value().float_value());
        break;
      case Arg::ArgCase::kFunc:
        // TODO(jaeyoo) : support this if prepared.
        break;
      default:
        break;
    }
    new_op.add_qubits()->CopyFrom(cur_op_qubits.Get(use_target ? 1 : 0));
    // Copy over control metadata.
    new_op_map["control_qubits"].mutable_arg_value()->set_string_value(
        cur_op_map["control_qubits"].arg_value().string_value());
    new_op_map["control_values"].mutable_arg_value()->set_string_value(
        cur_op_map["control_values"].arg_value().string_value());
    return new_op;
  }

  Operation getOpForFSIM(Operation &cur_op, std::string id, std::string key,
                         bool use_global_shift = false) {
    // Step 1. parse the current op.
    auto &cur_op_map = *cur_op.mutable_args();
    auto &cur_op_qubits = cur_op.qubits();
    auto target_exponent = cur_op_map[key];
    float target_exponent_scalar =
        cur_op_map[absl::StrCat(key, "_scalar")].arg_value().float_value();
    float global_shift = (use_global_shift) ? -0.5 : 0.0;
    float sign = (key == "theta") ? 1.0 : -1.0;
    // Step 2. create a new op.
    Operation new_op;
    new_op.mutable_gate()->set_id(id);
    // Step 3. add global_shift, exponent_scalar, exponent.
    auto &new_op_map = *new_op.mutable_args();
    new_op_map["global_shift"].mutable_arg_value()->set_float_value(
        global_shift);
    switch (target_exponent.arg_case()) {
      case Arg::ArgCase::kSymbol:
        new_op_map["exponent_scalar"].mutable_arg_value()->set_float_value(
            sign * target_exponent_scalar / 3.14159265359);
        new_op_map["exponent"].set_symbol(target_exponent.symbol());
        break;
      case Arg::ArgCase::kArgValue:
        new_op_map["exponent_scalar"].mutable_arg_value()->set_float_value(1.0);
        new_op_map["exponent"].mutable_arg_value()->set_float_value(
            sign * target_exponent.arg_value().float_value() / 3.14159265359);
        break;
      case Arg::ArgCase::kFunc:
        // TODO(jaeyoo) : support this if prepared.
        break;
      default:
        break;
    }
    // Step 4. add qubits.
    *new_op.mutable_qubits() = {cur_op_qubits.begin(), cur_op_qubits.end()};
    // Copy over control metadata.
    new_op_map["control_qubits"].mutable_arg_value()->set_string_value(
        cur_op_map["control_qubits"].arg_value().string_value());
    new_op_map["control_values"].mutable_arg_value()->set_string_value(
        cur_op_map["control_values"].arg_value().string_value());
    return new_op;
  }
};

REGISTER_KERNEL_BUILDER(Name("TfqPsDecompose").Device(tensorflow::DEVICE_CPU),
                        TfqPsDecomposeOp);

REGISTER_OP("TfqPsDecompose")
    .Input("programs: string")
    .Output("ps_programs: string")
    .SetShapeFn([](tensorflow::shape_inference::InferenceContext *c) {
      tensorflow::shape_inference::ShapeHandle programs_shape;
      TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 1, &programs_shape));

      c->set_output(0, c->input(0));

      return ::tensorflow::Status();
    });

}  // namespace tfq
