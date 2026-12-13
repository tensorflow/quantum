# Copyright 2021 The TensorFlow Quantum Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests that specifically target tfq_inner_product_grad."""
# Remove PYTHONPATH collisions for protobuf.
# pylint: disable=wrong-import-position
import sys

NEW_PATH = [x for x in sys.path if 'com_google_protobuf' not in x]
sys.path = NEW_PATH
# pylint: enable=wrong-import-position

import copy
import numpy as np
from absl.testing import parameterized
import sympy
import tensorflow as tf
import cirq

from tensorflow_quantum.core.ops.math_ops import inner_product_op
from tensorflow_quantum.python import util


class InnerProductAdjGradTest(tf.test.TestCase, parameterized.TestCase):
    """Tests tfq_inner_product_grad."""

    def test_inner_product_grad_inputs(self):
        """Makes sure that inner_product_adj_grad fails on bad inputs."""
        n_qubits = 5
        batch_size = 5
        n_other_programs = 3
        symbol_names = ['alpha']
        qubits = cirq.GridQubit.rect(1, n_qubits)
        prev_grad = np.ones((batch_size, n_other_programs))
        circuit_batch, resolver_batch = \
          util.random_symbol_circuit_resolver_batch(
              qubits, symbol_names, batch_size)

        symbol_values_array = np.array(
            [[resolver[symbol]
              for symbol in symbol_names]
             for resolver in resolver_batch])

        other_batch = [
            util.random_circuit_resolver_batch(qubits, n_other_programs)[0]
            for i in range(batch_size)
        ]

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'programs must be rank 1'):
            # Circuit tensor has too many dimensions.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor([circuit_batch]),
                symbol_names, symbol_values_array,
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'programs must be rank 1. Got rank 0'):
            # Circuit tensor is a scalar.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch)[0],
                symbol_names, symbol_values_array,
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'symbol_names must be rank 1.'):
            # symbol_names tensor has too many dimensions.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch),
                np.array([symbol_names]), symbol_values_array,
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'symbol_names must be rank 1. Got rank 0'):
            # symbol_names tensor is a scalar.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch),
                tf.constant(symbol_names[0]), symbol_values_array,
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'symbol_values must be rank 2.'):
            # symbol_values_array tensor has too many dimensions.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), symbol_names,
                np.array([symbol_values_array]),
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'symbol_values must be rank 2.'):
            # symbol_values_array tensor has too few dimensions.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch),
                symbol_names, symbol_values_array[0],
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'other_programs must be rank 2.'):
            # other_programs tensor has too few dimensions.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch),
                symbol_names, symbol_values_array,
                util.convert_to_tensor(circuit_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'other_programs must be rank 2.'):
            # pauli_sums tensor has too many dimensions.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), symbol_names,
                symbol_values_array,
                util.convert_to_tensor([[x] for x in other_batch]), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'Unparseable proto'):
            # circuit tensor has the right type but invalid values.
            inner_product_op._inner_product_grad(
                ['junk'] * batch_size, symbol_names, symbol_values_array,
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'Could not find symbol in parameter map'):
            # symbol_names tensor has the right type but invalid values.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch),
                ['junk'], symbol_values_array,
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'not found in reference circuit'):
            # other_programs tensor has the right type but operates on
            # qubits that the reference circuit doesn't have.
            new_qubits = [cirq.GridQubit(5, 5), cirq.GridQubit(9, 9)]
            new_circuits, _ = util.random_circuit_resolver_batch(
                new_qubits, batch_size)
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), symbol_names,
                symbol_values_array,
                util.convert_to_tensor([[x] for x in new_circuits]), prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'not found in paired circuit'):
            # other_programs tensor has the right type but operates on
            # qubits that the reference circuit doesn't have.
            new_qubits = cirq.GridQubit.rect(1, n_qubits - 1)
            new_circuits, _ = util.random_circuit_resolver_batch(
                new_qubits, batch_size)
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), symbol_names,
                symbol_values_array,
                util.convert_to_tensor([[x] for x in new_circuits]), prev_grad)

        with self.assertRaisesRegex(TypeError, 'Cannot convert'):
            # circuits tensor has the wrong type.
            inner_product_op._inner_product_grad(
                [1.0] * batch_size, symbol_names, symbol_values_array,
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(TypeError, 'Cannot convert'):
            # symbol_names tensor has the wrong type.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch),
                [0.1234], symbol_values_array,
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(tf.errors.UnimplementedError, ''):
            # symbol_values tensor has the wrong type.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch),
                symbol_names, [['junk']] * batch_size,
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(TypeError, 'Cannot convert'):
            # other_programs tensor has the wrong type.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), symbol_names,
                symbol_values_array, [[1.0]] * batch_size, prev_grad)

        with self.assertRaisesRegex(TypeError, 'missing'):
            # we are missing an argument.
            # pylint: disable=no-value-for-parameter
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), symbol_names,
                symbol_values_array, prev_grad)
            # pylint: enable=no-value-for-parameter

        with self.assertRaisesRegex(TypeError, 'positional arguments'):
            # pylint: disable=too-many-function-args
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch),
                symbol_names, symbol_values_array,
                util.convert_to_tensor(other_batch), prev_grad, [])

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    expected_regex='do not match'):
            # batch programs has wrong batch size.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), symbol_names,
                symbol_values_array,
                util.convert_to_tensor(other_batch[:int(batch_size * 0.5)]),
                prev_grad)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    expected_regex='do not match'):
            # batch programs has wrong batch size.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), symbol_names,
                symbol_values_array[::int(batch_size * 0.5)],
                util.convert_to_tensor(other_batch), prev_grad)

        with self.assertRaisesRegex(
                tf.errors.InvalidArgumentError,
                expected_regex='Found symbols in other_programs'):
            # other_programs has symbols.
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), symbol_names,
                symbol_values_array,
                util.convert_to_tensor([[x] for x in circuit_batch]), prev_grad)

        res = inner_product_op._inner_product_grad(
            util.convert_to_tensor(circuit_batch), symbol_names,
            symbol_values_array.astype(np.float64),
            util.convert_to_tensor(other_batch), prev_grad)
        self.assertDTypeEqual(res, np.complex64)

    @parameterized.parameters([
        {
            'n_qubits': 5,
            'batch_size': 1,
            'inner_dim_size': 5
        },
        {
            'n_qubits': 5,
            'batch_size': 10,
            'inner_dim_size': 1
        },
        {
            'n_qubits': 10,
            'batch_size': 10,
            'inner_dim_size': 2
        },
        {
            'n_qubits': 5,
            'batch_size': 10,
            'inner_dim_size': 5
        },
    ])
    def test_correctness_with_symbols(self, n_qubits, batch_size,
                                      inner_dim_size):
        """Tests that inner_product works with symbols."""
        symbol_names = ['alpha', 'beta', 'gamma']
        n_params = len(symbol_names)
        qubits = cirq.LineQubit.range(n_qubits)
        circuit_batch, resolver_batch = \
          util.random_symbol_circuit_resolver_batch(
              qubits, symbol_names, batch_size)

        other_batch = [
            util.random_circuit_resolver_batch(qubits, inner_dim_size)[0]
            for i in range(batch_size)
        ]

        symbol_values_array = np.array(
            [[resolver[symbol]
              for symbol in symbol_names]
             for resolver in resolver_batch])

        programs = util.convert_to_tensor(circuit_batch)
        other_programs = util.convert_to_tensor(other_batch)
        symbol_names_tensor = tf.convert_to_tensor(symbol_names,
                                                   dtype=tf.dtypes.string)
        symbol_values = tf.convert_to_tensor(symbol_values_array)
        prev_grad = tf.cast(tf.random.normal((batch_size, inner_dim_size)),
                            tf.complex64)

        out = inner_product_op._inner_product_grad(programs,
                                                   symbol_names_tensor,
                                                   symbol_values,
                                                   other_programs, prev_grad)

        out_arr = np.zeros((batch_size, n_params), dtype=np.complex64)
        # dx came from _GRAD_EPS of core/src/adj_util.cc
        dx = 5e-3
        for i, resolver in enumerate(resolver_batch):
            for k, name in enumerate(symbol_names):
                if name in resolver.param_dict:
                    new_resolver = copy.deepcopy(resolver)
                    new_resolver.param_dict[name] += dx
                    final_circuit_p = cirq.resolve_parameters(
                        circuit_batch[i], new_resolver)
                    new_resolver = copy.deepcopy(resolver)
                    new_resolver.param_dict[name] -= dx
                    final_circuit_m = cirq.resolve_parameters(
                        circuit_batch[i], new_resolver)
                    final_wf_p = cirq.final_state_vector(final_circuit_p)
                    final_wf_m = cirq.final_state_vector(final_circuit_m)
                    # Performs central finite difference.
                    final_wf_grad = 0.5 * (final_wf_p - final_wf_m) / dx
                    for j, other in enumerate(other_batch[i]):
                        internal_wf = cirq.final_state_vector(other)
                        out_arr[i][k] += (prev_grad[i][j] *
                                          np.vdot(final_wf_grad, internal_wf))

        self.assertAllClose(out, np.conj(out_arr), atol=1e-3)

    @parameterized.parameters([
        {
            'n_qubits': 5,
            'batch_size': 1,
            'inner_dim_size': 5
        },
        {
            'n_qubits': 5,
            'batch_size': 10,
            'inner_dim_size': 1
        },
        {
            'n_qubits': 10,
            'batch_size': 10,
            'inner_dim_size': 2
        },
        {
            'n_qubits': 5,
            'batch_size': 10,
            'inner_dim_size': 5
        },
    ])
    def test_correctness_without_symbols(self, n_qubits, batch_size,
                                         inner_dim_size):
        """Tests that inner_product_adj_grad works without symbols."""
        qubits = cirq.GridQubit.rect(1, n_qubits)
        circuit_batch, _ = \
          util.random_circuit_resolver_batch(
              qubits, batch_size)

        other_batch = [
            util.random_circuit_resolver_batch(qubits, inner_dim_size)[0]
            for i in range(batch_size)
        ]

        programs = util.convert_to_tensor(circuit_batch)
        other_programs = util.convert_to_tensor(other_batch)
        symbol_names = tf.convert_to_tensor([], dtype=tf.dtypes.string)
        symbol_values = tf.convert_to_tensor([[] for _ in range(batch_size)])
        prev_grad = np.ones((batch_size, inner_dim_size))

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'symbols must be a positive integer'):
            inner_product_op._inner_product_grad(programs, symbol_names,
                                                 symbol_values, other_programs,
                                                 prev_grad)

    def test_correctness_empty(self):
        """Tests the inner product adj grad between two empty circuits."""
        symbol_names = ['alpha', 'beta']
        empty_cicuit = util.convert_to_tensor([cirq.Circuit()])
        empty_symbols = tf.convert_to_tensor([], dtype=tf.dtypes.string)
        empty_values = tf.convert_to_tensor([[]])
        other_program = util.convert_to_tensor([[cirq.Circuit()]])
        prev_grad = np.ones((1, 1))

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'symbols must be a positive integer'):
            inner_product_op._inner_product_grad(empty_cicuit, empty_symbols,
                                                 empty_values, other_program,
                                                 prev_grad)

        empty_cicuit = util.convert_to_tensor([cirq.Circuit()])
        symbol_names = tf.convert_to_tensor(symbol_names,
                                            dtype=tf.dtypes.string)
        symbol_values = tf.convert_to_tensor([[0.0 for _ in range(2)]])
        other_program = util.convert_to_tensor([[cirq.Circuit()]])

        out = inner_product_op._inner_product_grad(empty_cicuit, symbol_names,
                                                   symbol_values, other_program,
                                                   prev_grad)
        expected = np.zeros((1, len(symbol_names)), dtype=np.complex64)
        self.assertAllClose(out, expected)

    def test_correctness_no_circuit(self):
        """Test the inner product grad between no circuits."""

        empty_circuit = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        empty_symbols = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        empty_values = tf.raw_ops.Empty(shape=(0, 0), dtype=tf.float32)
        other_program = tf.raw_ops.Empty(shape=(0, 0), dtype=tf.string)
        empty_pred_grad = tf.raw_ops.Empty(shape=(0, 0), dtype=tf.float32)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'number of symbols must be a positive'):
            # When using `tf.gradients`, a user will never encounter this error
            # thanks to the `tf.cond` inside of the custom gradient.
            _ = inner_product_op._inner_product_grad(empty_circuit,
                                                     empty_symbols,
                                                     empty_values,
                                                     other_program,
                                                     empty_pred_grad)

    def test_duplicate_symbol_names(self):
        """Tests that duplicate symbol names fail the symbol count check."""
        batch_size = 2
        qubits = cirq.GridQubit.rect(1, 2)
        circuit_batch, _ = util.random_symbol_circuit_resolver_batch(
            qubits, ['alpha'], batch_size)
        other_batch = [
            util.random_circuit_resolver_batch(qubits, 1)[0]
            for _ in range(batch_size)
        ]

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'symbols and symbol maps do not match'):
            inner_product_op._inner_product_grad(
                util.convert_to_tensor(circuit_batch), ['alpha', 'alpha'],
                np.zeros((batch_size, 2)), util.convert_to_tensor(other_batch),
                np.ones((batch_size, 1)))

    @parameterized.parameters([
        {
            'batch_size': 2,
            'inner_dim_size': 64,
            'n_qubits': 6,
            'n_params': 64,
        },
        {
            'batch_size': 12,
            'inner_dim_size': 16,
            'n_qubits': 6,
            'n_params': 128,
        },
        {
            'batch_size': 24,
            'inner_dim_size': 5,
            'n_qubits': 4,
            'n_params': 64,
        },
        {
            'batch_size': 32,
            'inner_dim_size': 1,
            'n_qubits': 6,
            'n_params': 64,
        },
    ])
    def test_compute_small_matches_compute_large_sharded(
            self, batch_size, inner_dim_size, n_qubits, n_params):
        """Verifies ComputeSmall matches ComputeLarge across split rows."""
        rng = np.random.default_rng(42)
        all_symbols = [f's_{i}' for i in range(n_params)]
        active_indices = [0, 1, n_params // 2, n_params - 1]
        active_syms = [sympy.Symbol(all_symbols[idx]) for idx in active_indices]
        qubits = cirq.LineQubit.range(n_qubits)

        circuit_batch = []
        for b in range(batch_size):
            ops = [cirq.H(q) for q in qubits]
            for g, sym in enumerate(active_syms + [active_syms[0]]):
                q = qubits[(b + g) % n_qubits]
                ops.append(cirq.ry(sym)(q))
                ops.append(cirq.CNOT(q, qubits[(b + g + 1) % n_qubits]))
            circuit_batch.append(cirq.Circuit(ops))

        other_batch = []
        for b in range(batch_size):
            row = []
            for m in range(inner_dim_size):
                angles = rng.uniform(-np.pi, np.pi, size=n_qubits)
                ops = [
                    cirq.ry(float(angles[qi]))(q) for qi, q in enumerate(qubits)
                ]
                ops.append(
                    cirq.CNOT(qubits[m % n_qubits], qubits[(m + 1) % n_qubits]))
                row.append(cirq.Circuit(ops))
            other_batch.append(row)

        symbol_values = rng.uniform(-np.pi, np.pi,
                                    size=(batch_size,
                                          n_params)).astype(np.float32)
        prev_grad = rng.uniform(-1.0, 1.0,
                                size=(batch_size,
                                      inner_dim_size)).astype(np.float32)
        programs = util.convert_to_tensor(circuit_batch)
        other_programs = util.convert_to_tensor(other_batch)
        symbol_names_t = tf.convert_to_tensor(all_symbols,
                                              dtype=tf.dtypes.string)

        batched = inner_product_op._inner_product_grad(programs, symbol_names_t,
                                                       symbol_values,
                                                       other_programs,
                                                       prev_grad)
        expected_rows = [
            inner_product_op._inner_product_grad(programs[i:i + 1],
                                                 symbol_names_t,
                                                 symbol_values[i:i + 1],
                                                 other_programs[i:i + 1],
                                                 prev_grad[i:i + 1])[0]
            for i in range(batch_size)
        ]
        self.assertAllClose(batched,
                            np.stack(expected_rows, axis=0),
                            atol=1e-4,
                            rtol=1e-4)

        inactive_mask = np.ones(n_params, dtype=bool)
        inactive_mask[active_indices] = False
        self.assertAllClose(batched.numpy()[:, inactive_mask],
                            np.zeros((batch_size, int(inactive_mask.sum())),
                                     dtype=np.complex64),
                            atol=0.0,
                            rtol=0.0)

    def test_compute_small_mixed_empty_and_parameterized(self):
        """Verifies mixed empty and parameterized circuits in ComputeSmall."""
        rng = np.random.default_rng(7)
        n_params = 64
        inner_dim_size = 32
        n_qubits = 4
        all_symbols = [f's_{i}' for i in range(n_params)]
        active_indices = [0, 1, n_params // 2, n_params - 1]
        active_syms = [sympy.Symbol(all_symbols[idx]) for idx in active_indices]
        qubits = cirq.LineQubit.range(n_qubits)

        param_circuits = []
        for b in range(2):
            ops = [cirq.H(q) for q in qubits]
            for g, sym in enumerate(active_syms + [active_syms[0]]):
                q = qubits[(b + g) % n_qubits]
                ops.append(cirq.ry(sym)(q))
                ops.append(cirq.CNOT(q, qubits[(b + g + 1) % n_qubits]))
            param_circuits.append(cirq.Circuit(ops))

        circuits = [
            cirq.Circuit(), param_circuits[0],
            cirq.Circuit(), param_circuits[1]
        ]
        other_batch = []
        for row_idx in range(4):
            if row_idx in (0, 2):
                other_batch.append(
                    [cirq.Circuit() for _ in range(inner_dim_size)])
            else:
                row = []
                for m in range(inner_dim_size):
                    angles = rng.uniform(-np.pi, np.pi, size=n_qubits)
                    ops = [
                        cirq.ry(float(angles[qi]))(q)
                        for qi, q in enumerate(qubits)
                    ]
                    ops.append(
                        cirq.CNOT(qubits[m % n_qubits],
                                  qubits[(m + 1) % n_qubits]))
                    row.append(cirq.Circuit(ops))
                other_batch.append(row)

        symbol_values = rng.uniform(-np.pi, np.pi,
                                    size=(4, n_params)).astype(np.float32)
        prev_grad = rng.uniform(-1.0, 1.0,
                                size=(4, inner_dim_size)).astype(np.float32)

        programs = util.convert_to_tensor(circuits)
        other_programs = util.convert_to_tensor(other_batch)
        symbol_names_t = tf.convert_to_tensor(all_symbols,
                                              dtype=tf.dtypes.string)

        batched = inner_product_op._inner_product_grad(programs, symbol_names_t,
                                                       symbol_values,
                                                       other_programs,
                                                       prev_grad)
        self.assertAllClose(batched[0],
                            np.zeros(n_params, dtype=np.complex64),
                            atol=0.0,
                            rtol=0.0)
        self.assertAllClose(batched[2],
                            np.zeros(n_params, dtype=np.complex64),
                            atol=0.0,
                            rtol=0.0)
        for row_idx in (1, 3):
            expected = inner_product_op._inner_product_grad(
                programs[row_idx:row_idx + 1], symbol_names_t,
                symbol_values[row_idx:row_idx + 1],
                other_programs[row_idx:row_idx + 1],
                prev_grad[row_idx:row_idx + 1])[0]
            self.assertAllClose(batched[row_idx],
                                expected,
                                atol=1e-4,
                                rtol=1e-4)


class InnerProductGradEmptyBatchTest(tf.test.TestCase, parameterized.TestCase):
    """Tests tfq_inner_product_grad with empty batches or other_programs."""

    @parameterized.parameters([
        {
            'n_others': 0
        },
        {
            'n_others': 1
        },
        {
            'n_others': 3
        },
    ])
    def test_empty_batch(self, n_others):
        """Tests that an empty batch returns an empty gradient."""
        programs = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        symbol_names = tf.constant(['alpha', 'beta'])
        symbol_values = tf.raw_ops.Empty(shape=(0, 2), dtype=tf.float32)
        other_programs = tf.raw_ops.Empty(shape=(0, n_others), dtype=tf.string)
        prev_grad = tf.raw_ops.Empty(shape=(0, n_others), dtype=tf.float32)

        out = inner_product_op.MATH_OP_MODULE.tfq_inner_product_grad(
            programs, symbol_names, symbol_values, other_programs, prev_grad)
        self.assertEqual(out.shape, (0, 2))
        self.assertEqual(out.dtype, tf.complex64)

    def test_empty_batch_gradient_tape(self):
        """Tests the gradient of inner_product on an empty batch."""
        programs = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        symbol_names = tf.constant(['alpha', 'beta'])
        symbol_values = tf.raw_ops.Empty(shape=(0, 2), dtype=tf.float32)
        other_programs = tf.raw_ops.Empty(shape=(0, 3), dtype=tf.string)

        with tf.GradientTape() as tape:
            tape.watch(symbol_values)
            ip = inner_product_op.inner_product(programs, symbol_names,
                                                symbol_values, other_programs)
        grad = tape.gradient(ip, symbol_values)
        self.assertEqual(grad.shape, (0, 2))

    def test_empty_batch_mismatched_prev_grad(self):
        """Tests that a prev_grad width mismatch fails on an empty batch."""
        programs = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        symbol_names = tf.constant(['alpha', 'beta'])
        symbol_values = tf.raw_ops.Empty(shape=(0, 2), dtype=tf.float32)
        other_programs = tf.raw_ops.Empty(shape=(0, 3), dtype=tf.string)
        bad_prev_grad = tf.raw_ops.Empty(shape=(0, 4), dtype=tf.float32)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'gradients and other_programs do not'):
            inner_product_op.MATH_OP_MODULE.tfq_inner_product_grad(
                programs, symbol_names, symbol_values, other_programs,
                bad_prev_grad)

    def test_empty_batch_mismatched_symbol_values(self):
        """Tests that a symbol_values width mismatch fails on an empty batch."""
        programs = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        symbol_names = tf.constant(['alpha', 'beta'])
        bad_symbol_values = tf.raw_ops.Empty(shape=(0, 3), dtype=tf.float32)
        other_programs = tf.raw_ops.Empty(shape=(0, 3), dtype=tf.string)
        prev_grad = tf.raw_ops.Empty(shape=(0, 3), dtype=tf.float32)

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'symbol names and value sizes'):
            inner_product_op.MATH_OP_MODULE.tfq_inner_product_grad(
                programs, symbol_names, bad_symbol_values, other_programs,
                prev_grad)

    # Without the early return in Compute, a batch size of 1 would dispatch to
    # ComputeLarge and larger sizes to ComputeSmall, so cover both shapes.
    @parameterized.parameters([{'batch_size': 1}, {'batch_size': 3}])
    def test_empty_other_programs(self, batch_size):
        """Tests that zero other_programs per circuit give a zero gradient."""
        symbol_names = ['alpha', 'beta']
        qubits = cirq.GridQubit.rect(1, 2)
        circuit_batch, resolver_batch = \
          util.random_symbol_circuit_resolver_batch(
              qubits, symbol_names, batch_size)
        symbol_values = np.array([[resolver[symbol]
                                   for symbol in symbol_names]
                                  for resolver in resolver_batch])
        other_programs = tf.raw_ops.Empty(shape=(batch_size, 0),
                                          dtype=tf.string)
        prev_grad = tf.raw_ops.Empty(shape=(batch_size, 0), dtype=tf.float32)

        out = inner_product_op._inner_product_grad(
            util.convert_to_tensor(circuit_batch), symbol_names, symbol_values,
            other_programs, prev_grad)
        self.assertAllClose(out, np.zeros((batch_size, 2), dtype=np.complex64))


if __name__ == "__main__":
    tf.test.main()
