# Copyright 2020 The TensorFlow Quantum Authors. All Rights Reserved.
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
"""Tests that specifically target tfq_inner_product."""
# Remove PYTHONPATH collisions for protobuf.
# pylint: disable=wrong-import-position
import sys

NEW_PATH = [x for x in sys.path if 'com_google_protobuf' not in x]
sys.path = NEW_PATH
# pylint: enable=wrong-import-position

import copy
import typing
import numpy as np
from absl.testing import parameterized
import sympy
import tensorflow as tf
import cirq

from tensorflow_quantum.core.ops.math_ops import fidelity_op
from tensorflow_quantum.python import util


class _FidelityTestInputs(typing.NamedTuple):
    """Container for 1-qubit fidelity gradient test fixtures."""
    programs: tf.Tensor
    symbol_names: tf.Tensor
    symbol_values: tf.Tensor
    other_programs: tf.Tensor
    weights: tf.Tensor


class FidelityTest(tf.test.TestCase, parameterized.TestCase):
    """Tests tfq_fidelity_op."""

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
        qubits = cirq.GridQubit.rect(1, n_qubits)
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
        symbol_names = tf.convert_to_tensor(symbol_names,
                                            dtype=tf.dtypes.string)
        symbol_values = tf.convert_to_tensor(symbol_values_array)

        out = fidelity_op.fidelity(programs, symbol_names, symbol_values,
                                   other_programs)

        out_arr = np.empty((batch_size, inner_dim_size), dtype=np.complex64)
        for i in range(batch_size):
            final_circuit = cirq.resolve_parameters(circuit_batch[i],
                                                    resolver_batch[i])
            final_wf = cirq.final_state_vector(final_circuit)
            for j in range(inner_dim_size):
                internal_wf = cirq.final_state_vector(other_batch[i][j])
                out_arr[i][j] = np.abs(np.vdot(final_wf, internal_wf))**2

        self.assertAllClose(out, out_arr, atol=1e-5)
        self.assertDTypeEqual(out, tf.float32.as_numpy_dtype)

    @parameterized.parameters([
        {
            'n_qubits': 5,
            'batch_size': 1,
            'inner_dim_size': 5
        },
        {
            'n_qubits': 5,
            'batch_size': 2,
            'inner_dim_size': 1
        },
        {
            'n_qubits': 10,
            'batch_size': 3,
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
        """Tests that inner_product works without symbols."""
        qubits = cirq.LineQubit.range(n_qubits)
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

        out = fidelity_op.fidelity(programs, symbol_names, symbol_values,
                                   other_programs)

        out_arr = np.empty((batch_size, inner_dim_size), dtype=np.complex64)
        for i in range(batch_size):
            final_wf = cirq.final_state_vector(circuit_batch[i])
            for j in range(inner_dim_size):
                internal_wf = cirq.final_state_vector(other_batch[i][j])
                out_arr[i][j] = np.abs(np.vdot(final_wf, internal_wf))**2

        self.assertAllClose(out, out_arr, atol=1e-5)
        self.assertDTypeEqual(out, tf.float32.as_numpy_dtype)

    def test_correctness_empty(self):
        """Tests the fidelity with empty circuits."""

        empty_circuit = util.convert_to_tensor([cirq.Circuit()])
        empty_symbols = tf.convert_to_tensor([], dtype=tf.dtypes.string)
        empty_values = tf.convert_to_tensor([[]])
        other_program = util.convert_to_tensor([[cirq.Circuit()]])

        out = fidelity_op.fidelity(empty_circuit, empty_symbols, empty_values,
                                   other_program)
        expected = np.array([[1.0]], dtype=np.complex64)
        self.assertAllClose(out, expected)
        self.assertDTypeEqual(out, tf.float32.as_numpy_dtype)

        qubit = cirq.GridQubit(0, 0)
        non_empty_circuit = util.convert_to_tensor(
            [cirq.Circuit(cirq.X(qubit))])
        empty_symbols = tf.convert_to_tensor([], dtype=tf.dtypes.string)
        empty_values = tf.convert_to_tensor([[]])
        other_program = util.convert_to_tensor([[cirq.Circuit()]])

        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'qubits not found'):
            fidelity_op.fidelity(non_empty_circuit, empty_symbols, empty_values,
                                 other_program)

    @parameterized.parameters([
        {
            'n_qubits': 5,
            'batch_size': 1,
            'inner_dim_size': 5,
            'n_params': 3
        },
        {
            'n_qubits': 5,
            'batch_size': 3,
            'inner_dim_size': 1,
            'n_params': 3
        },
        {
            'n_qubits': 5,
            'batch_size': 3,
            'inner_dim_size': 2,
            'n_params': 3
        },
        {
            'n_qubits': 5,
            'batch_size': 3,
            'inner_dim_size': 3,
            'n_params': 3
        },
        {
            'n_qubits': 5,
            'batch_size': 2,
            'inner_dim_size': 4,
            'n_params': 1
        },
    ])
    def test_tf_gradient_correctness_with_symbols(self, n_qubits, batch_size,
                                                  inner_dim_size, n_params):
        """Tests that tf.gradient of fidelity works with symbols."""
        symbol_names = ['alpha', 'beta', 'gamma'][:n_params]
        qubits = cirq.GridQubit.rect(1, n_qubits)
        circuit_batch, resolver_batch = \
            util.random_symbol_circuit_resolver_batch(
                qubits, symbol_names, batch_size)

        other_batch = [
            util.random_circuit_resolver_batch(qubits, inner_dim_size)[0]
            for _ in range(batch_size)
        ]

        symbol_values_array = np.array(
            [[resolver[symbol]
              for symbol in symbol_names]
             for resolver in resolver_batch])
        weights = np.linspace(-1.5,
                              2.0,
                              batch_size * inner_dim_size,
                              dtype=np.float32).reshape(batch_size,
                                                        inner_dim_size)

        programs = util.convert_to_tensor(circuit_batch)
        other_programs = util.convert_to_tensor(other_batch)
        symbol_names_tensor = tf.convert_to_tensor(symbol_names,
                                                   dtype=tf.dtypes.string)
        symbol_values = tf.convert_to_tensor(symbol_values_array,
                                             dtype=tf.float32)

        with tf.GradientTape() as tape:
            tape.watch(symbol_values)
            fid = fidelity_op.fidelity(programs, symbol_names_tensor,
                                       symbol_values, other_programs)
            loss = tf.reduce_sum(weights * fid)
        out = tape.gradient(loss, symbol_values)

        out_arr = np.zeros((batch_size, n_params), dtype=np.float32)
        # dx came from _GRAD_EPS of core/src/adj_util.cc
        dx = 5e-3
        for i in range(batch_size):
            other_wfs = [cirq.final_state_vector(c) for c in other_batch[i]]
            for k, name in enumerate(symbol_names):
                if name in resolver_batch[i].param_dict:
                    new_resolver = copy.deepcopy(resolver_batch[i])
                    new_resolver.param_dict[name] += dx
                    final_wf_p = cirq.final_state_vector(
                        cirq.resolve_parameters(circuit_batch[i], new_resolver))
                    new_resolver = copy.deepcopy(resolver_batch[i])
                    new_resolver.param_dict[name] -= dx
                    final_wf_m = cirq.final_state_vector(
                        cirq.resolve_parameters(circuit_batch[i], new_resolver))
                    # Performs central finite difference.
                    for j, internal_wf in enumerate(other_wfs):
                        fid_p = cirq.fidelity(final_wf_p, internal_wf)
                        fid_m = cirq.fidelity(final_wf_m, internal_wf)
                        grad_fid = 0.5 * (fid_p - fid_m) / dx
                        out_arr[i][k] += weights[i][j] * grad_fid

        self.assertAllClose(out, out_arr, atol=1e-3)
        self.assertDTypeEqual(out, tf.float32.as_numpy_dtype)

    def test_tf_gradient_matches_native_tf_complex_graph(self):
        """Tests fidelity gradient matches native TF complex autodiff."""
        qubit = cirq.GridQubit(0, 0)
        a_sym, b_sym = sympy.symbols('a b')
        ref_circuit = cirq.Circuit(cirq.H(qubit),
                                   cirq.Z(qubit)**a_sym,
                                   cirq.Y(qubit)**b_sym)
        others = [
            cirq.Circuit(cirq.I(qubit)),
            cirq.Circuit(cirq.X(qubit)),
            cirq.Circuit(cirq.H(qubit), cirq.S(qubit)),
            cirq.Circuit(cirq.ry(0.7)(qubit),
                         cirq.rz(1.3)(qubit)),
        ]
        other_wfs = tf.constant(
            np.stack([cirq.final_state_vector(c) for c in others],
                     axis=0).astype(np.complex64))
        programs = util.convert_to_tensor([ref_circuit])
        other_programs = util.convert_to_tensor([others])
        symbol_names = tf.constant(['a', 'b'])
        symbol_values = tf.constant([[0.37, -0.61]], dtype=tf.float32)
        weights = tf.constant([[1.5, -2.3, 0.7, -0.4]], dtype=tf.float32)

        with tf.GradientTape() as tape_tf:
            tape_tf.watch(symbol_values)
            a_val = symbol_values[0, 0]
            b_val = symbol_values[0, 1]
            inv_sqrt2 = tf.constant(1.0 / np.sqrt(2.0), dtype=tf.float32)
            pi = tf.constant(np.pi, dtype=tf.float32)
            psi_z = tf.stack([
                tf.complex(inv_sqrt2, 0.0),
                tf.complex(tf.cos(pi * a_val), tf.sin(pi * a_val)) *
                tf.complex(inv_sqrt2, 0.0),
            ])
            half_b = 0.5 * pi * b_val
            phase_b = tf.complex(tf.cos(half_b), tf.sin(half_b))
            cb = tf.complex(tf.cos(half_b), 0.0)
            sb = tf.complex(tf.sin(half_b), 0.0)
            u_y = phase_b * tf.stack([tf.stack([cb, -sb]), tf.stack([sb, cb])])
            psi = tf.linalg.matvec(u_y, psi_z)
            ip_tf = tf.reduce_sum(tf.math.conj(psi)[None, :] * other_wfs,
                                  axis=-1)
            fid_tf = tf.reshape(tf.math.abs(ip_tf)**2, (1, len(others)))
            loss_tf = tf.reduce_sum(weights * fid_tf)
        grad_tf = tape_tf.gradient(loss_tf, symbol_values)

        with tf.GradientTape() as tape_tfq:
            tape_tfq.watch(symbol_values)
            fid_tfq = fidelity_op.fidelity(programs, symbol_names,
                                           symbol_values, other_programs)
            loss_tfq = tf.reduce_sum(weights * fid_tfq)
        grad_tfq = tape_tfq.gradient(loss_tfq, symbol_values)

        self.assertAllClose(fid_tfq, fid_tf, atol=1e-5)
        self.assertAllClose(grad_tfq, grad_tf, atol=1e-3)
        self.assertDTypeEqual(grad_tfq, tf.float32.as_numpy_dtype)

    def _single_qubit_fidelity_inputs(self):
        """Returns 1-qubit fidelity test inputs."""
        qubit = cirq.GridQubit(0, 0)
        a_sym, b_sym = sympy.symbols('a b')
        programs = util.convert_to_tensor([
            cirq.Circuit(cirq.H(qubit),
                         cirq.Z(qubit)**a_sym,
                         cirq.Y(qubit)**b_sym)
        ])
        other_programs = util.convert_to_tensor([[
            cirq.Circuit(cirq.H(qubit), cirq.S(qubit)),
            cirq.Circuit(cirq.ry(0.7)(qubit),
                         cirq.rz(1.3)(qubit)),
            cirq.Circuit(cirq.X(qubit)),
        ]])
        return _FidelityTestInputs(
            programs=programs,
            symbol_names=tf.constant(['a', 'b']),
            symbol_values=tf.constant([[0.37, -0.61]], dtype=tf.float32),
            other_programs=other_programs,
            weights=tf.constant([[1.5, -2.3, 0.7]], dtype=tf.float32),
        )

    def _reference_fidelity_grad(self, inputs):
        """Returns eager float32 reference gradient for `inputs`."""
        with tf.GradientTape() as tape:
            tape.watch(inputs.symbol_values)
            fid = fidelity_op.fidelity(inputs.programs, inputs.symbol_names,
                                       inputs.symbol_values,
                                       inputs.other_programs)
            loss = tf.reduce_sum(inputs.weights * fid)
        return tape.gradient(loss, inputs.symbol_values)

    def test_static_num_params(self):
        """Tests _static_num_params on known, partial, and unknown shapes."""
        # pylint: disable=protected-access
        cases = [
            ([3], [2, 3], 3),
            ([0], [2, 0], 0),
            ([3], [None, None], 3),
            ([2], None, 2),
            ([None], [None, None], None),
            (None, None, None),
        ]
        for names_shape, values_shape, expected in cases:
            names_spec = tf.TensorSpec(names_shape, tf.string)
            values_spec = tf.TensorSpec(values_shape, tf.float32)
            self.assertEqual(
                fidelity_op._static_num_params(names_spec, values_spec),
                expected)
        # pylint: enable=protected-access

    def test_gradient_persistent_tape_variable(self):
        """Tests persistent tapes with Tensor and @tf.function tf.Variable."""
        inputs = self._single_qubit_fidelity_inputs()
        grad_ref = self._reference_fidelity_grad(inputs)

        with tf.GradientTape(persistent=True) as tape:
            tape.watch(inputs.symbol_values)
            fid = fidelity_op.fidelity(inputs.programs, ['a', 'b'],
                                       inputs.symbol_values,
                                       inputs.other_programs)
            loss = tf.reduce_sum(inputs.weights * fid)
        grad_tensor = tape.gradient(loss, inputs.symbol_values)
        del tape
        self.assertAllClose(grad_tensor, grad_ref, atol=1e-5)
        self.assertDTypeEqual(grad_tensor, tf.float32.as_numpy_dtype)

        @tf.function
        def fn_fidelity(x):
            return fidelity_op.fidelity(inputs.programs, inputs.symbol_names, x,
                                        inputs.other_programs)

        var_f32 = tf.Variable(inputs.symbol_values)
        with tf.GradientTape(persistent=True) as tape:
            loss_var = tf.reduce_sum(inputs.weights * fn_fidelity(var_f32))
        grad_var = tape.gradient(loss_var, var_f32)
        del tape
        self.assertAllClose(grad_var, grad_ref, atol=1e-5)
        self.assertDTypeEqual(grad_var, tf.float32.as_numpy_dtype)

    def test_gradient_variable_snapshot_at_forward_time(self):
        """Tests eager float32 Variables are snapshotted at forward time."""
        inputs = self._single_qubit_fidelity_inputs()
        grad_ref = self._reference_fidelity_grad(inputs)

        var_eager = tf.Variable(inputs.symbol_values)
        with tf.GradientTape(persistent=True) as tape:
            fid_eager = fidelity_op.fidelity(inputs.programs,
                                             inputs.symbol_names, var_eager,
                                             inputs.other_programs)
        var_eager.assign([[0.91, 0.42]])
        for _ in range(2):
            grad_snap = tape.gradient(fid_eager,
                                      var_eager,
                                      output_gradients=inputs.weights)
            self.assertAllClose(grad_snap, grad_ref, atol=1e-5)
        del tape

    def test_gradient_dynamic_shapes_cond_fallback(self):
        """Tests dynamic-shape @tf.function traces using tf.cond fallback."""
        inputs = self._single_qubit_fidelity_inputs()
        grad_ref = self._reference_fidelity_grad(inputs)

        @tf.function(input_signature=[
            tf.TensorSpec(shape=[None], dtype=tf.string),
            tf.TensorSpec(shape=[None], dtype=tf.string),
            tf.TensorSpec(shape=[None, None], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.string),
        ])
        def fn_dynamic(p, sn, sv, op):
            with tf.GradientTape() as t:
                t.watch(sv)
                f = fidelity_op.fidelity(p, sn, sv, op)
            return t.gradient(f, sv, output_gradients=inputs.weights)

        grad_dyn = fn_dynamic(inputs.programs, inputs.symbol_names,
                              inputs.symbol_values, inputs.other_programs)
        self.assertAllClose(grad_dyn, grad_ref, atol=1e-5)

        no_sym_p = util.convert_to_tensor(
            [cirq.Circuit(cirq.X(cirq.GridQubit(0, 0)))])
        grad_dyn_zero = fn_dynamic(no_sym_p, tf.constant([], dtype=tf.string),
                                   tf.zeros((1, 0), dtype=tf.float32),
                                   inputs.other_programs)
        self.assertShapeEqual(np.zeros((1, 0)), grad_dyn_zero)

    def test_gradient_dynamic_cond_persistent_tape(self):
        """Tests tf.cond with unknown-rank Variable on a persistent tape."""
        inputs = self._single_qubit_fidelity_inputs()
        grad_ref = self._reference_fidelity_grad(inputs)

        var_dyn = tf.Variable(inputs.symbol_values, shape=tf.TensorShape(None))

        @tf.function(input_signature=[
            tf.TensorSpec(shape=[None], dtype=tf.string),
        ])
        def fn_dynamic_var(sn):
            return fidelity_op.fidelity(inputs.programs, sn, var_dyn,
                                        inputs.other_programs)

        with tf.GradientTape(persistent=True) as tape:
            fid_dyn = fn_dynamic_var(inputs.symbol_names)
        grad_dyn_var = tape.gradient(fid_dyn,
                                     var_dyn,
                                     output_gradients=inputs.weights)
        del tape
        self.assertAllClose(grad_dyn_var, grad_ref, atol=1e-5)

    def test_gradient_unknown_rank_values(self):
        """Tests unknown-rank symbol_values with static symbol_names."""
        inputs = self._single_qubit_fidelity_inputs()
        grad_ref = self._reference_fidelity_grad(inputs)

        @tf.function(input_signature=[
            tf.TensorSpec(shape=None, dtype=tf.float32),
        ])
        def fn_unknown_rank(sv):
            with tf.GradientTape() as t:
                t.watch(sv)
                f = fidelity_op.fidelity(inputs.programs, inputs.symbol_names,
                                         sv, inputs.other_programs)
            return t.gradient(f, sv, output_gradients=inputs.weights)

        grad_unknown = fn_unknown_rank(inputs.symbol_values)
        self.assertAllClose(grad_unknown, grad_ref, atol=1e-5)

    def test_gradient_output_gradients_dtype(self):
        """Tests non-float32 output_gradients are accepted and cast cleanly."""
        inputs = self._single_qubit_fidelity_inputs()
        grad_ref = self._reference_fidelity_grad(inputs)

        with tf.GradientTape() as tape:
            tape.watch(inputs.symbol_values)
            fid = fidelity_op.fidelity(inputs.programs, inputs.symbol_names,
                                       inputs.symbol_values,
                                       inputs.other_programs)
        grad_og = tape.gradient(fid,
                                inputs.symbol_values,
                                output_gradients=tf.cast(
                                    inputs.weights, tf.float64))
        self.assertAllClose(grad_og, grad_ref, atol=1e-5)
        self.assertDTypeEqual(grad_og, tf.float32.as_numpy_dtype)

    def test_gradient_indexed_slices_upstream(self):
        """Tests sparse IndexedSlices upstream gradients densify once."""
        inputs = self._single_qubit_fidelity_inputs()
        grad_ref = self._reference_fidelity_grad(inputs)
        gather_weights = tf.stack([inputs.weights[0], -0.5 * inputs.weights[0]])

        @tf.function
        def fn_gather(sv):
            with tf.GradientTape() as tape:
                tape.watch(sv)
                fid = fidelity_op.fidelity(inputs.programs, inputs.symbol_names,
                                           sv, inputs.other_programs)
                loss = tf.reduce_sum(tf.gather(fid, [0, 0]) * gather_weights)
            return tape.gradient(loss, sv)

        concrete = fn_gather.get_concrete_function(inputs.symbol_values)
        densify_ops = [
            op for op in concrete.graph.get_operations()
            if op.type == 'UnsortedSegmentSum'
        ]
        self.assertEqual(len(densify_ops), 1)
        self.assertAllClose(fn_gather(inputs.symbol_values),
                            0.5 * grad_ref,
                            atol=1e-5)

        sparse_dy = tf.IndexedSlices(values=tf.cast(gather_weights, tf.float64),
                                     indices=tf.constant([0, 0]),
                                     dense_shape=tf.constant([1, 3]))
        with tf.GradientTape() as tape:
            tape.watch(inputs.symbol_values)
            fid = fidelity_op.fidelity(inputs.programs, inputs.symbol_names,
                                       inputs.symbol_values,
                                       inputs.other_programs)
        grad_sparse = tape.gradient(fid,
                                    inputs.symbol_values,
                                    output_gradients=sparse_dy)
        self.assertAllClose(grad_sparse, 0.5 * grad_ref, atol=1e-5)
        self.assertDTypeEqual(grad_sparse, tf.float32.as_numpy_dtype)

    def test_gradient_single_other_fast_path_and_graph_ops(self):
        """Tests single-target 1-call path, broadcast dy, and no EnsureShape."""
        inputs = self._single_qubit_fidelity_inputs()
        single_other = inputs.other_programs[:, :1]
        single_weight = inputs.weights[:, :1]

        @tf.function(input_signature=[
            tf.TensorSpec(shape=[None], dtype=tf.string),
            tf.TensorSpec(shape=[None, 2], dtype=tf.float32),
            tf.TensorSpec(shape=[None, 1], dtype=tf.string),
            tf.TensorSpec(shape=[None, 1], dtype=tf.float32),
        ])
        def fn_single(p, sv, op, w):
            with tf.GradientTape() as tape:
                tape.watch(sv)
                fid = fidelity_op.fidelity(p, inputs.symbol_names, sv, op)
            return tape.gradient(fid, sv, output_gradients=w)

        @tf.function(input_signature=[
            tf.TensorSpec(shape=[None], dtype=tf.string),
            tf.TensorSpec(shape=[None, 2], dtype=tf.float32),
            tf.TensorSpec(shape=[None, None], dtype=tf.string),
            tf.TensorSpec(shape=[None, None], dtype=tf.float32),
        ])
        def fn_general(p, sv, op, w):
            with tf.GradientTape() as tape:
                tape.watch(sv)
                fid = fidelity_op.fidelity(p, inputs.symbol_names, sv, op)
            return tape.gradient(fid, sv, output_gradients=w)

        single_fn = fn_single.get_concrete_function()
        general_fn = fn_general.get_concrete_function()
        self.assertEqual(single_fn.structured_outputs.shape.as_list(),
                         [None, 2])
        self.assertEqual(general_fn.structured_outputs.shape.as_list(),
                         [None, 2])
        single_ops = [op.type for op in single_fn.graph.get_operations()]
        general_ops = [op.type for op in general_fn.graph.get_operations()]
        self.assertEqual(single_ops.count('TfqInnerProductGrad'), 1)
        self.assertEqual(general_ops.count('TfqInnerProductGrad'), 2)
        self.assertEqual(single_ops.count('EnsureShape'), 0)
        self.assertEqual(general_ops.count('EnsureShape'), 0)

        # Verify parity on batch_size=1 (ComputeLarge) and batch_size=2
        # (ComputeSmall, including repeated symbol 'a').
        self.assertAllClose(fn_single(inputs.programs, inputs.symbol_values,
                                      single_other, single_weight),
                            fn_general(inputs.programs, inputs.symbol_values,
                                       single_other, single_weight),
                            atol=1e-6)
        qubit = cirq.GridQubit(0, 0)
        a_sym, b_sym = sympy.symbols('a b')
        rep_program = util.convert_to_tensor([
            cirq.Circuit(cirq.H(qubit),
                         cirq.Z(qubit)**a_sym,
                         cirq.Y(qubit)**b_sym,
                         cirq.Z(qubit)**a_sym)
        ])
        p2 = tf.concat([inputs.programs, rep_program], axis=0)
        sv2 = tf.constant([[0.37, -0.61], [-0.25, 0.83]], dtype=tf.float32)
        op2 = tf.concat([single_other, inputs.other_programs[:, 1:2]], axis=0)
        w2_distinct = tf.constant([[1.5], [-2.3]], dtype=tf.float32)
        self.assertAllClose(fn_single(p2, sv2, op2, w2_distinct),
                            fn_general(p2, sv2, op2, w2_distinct),
                            atol=1e-6)

        # Verify scalar and unit-axis broadcastable output_gradients in eager
        # and dynamic-batch @tf.function modes.
        w2 = tf.constant([[2.0], [2.0]], dtype=tf.float32)
        grad_ref_b2 = fn_general(p2, sv2, op2, w2)
        unit_og = tf.constant([[2.0]], dtype=tf.float32)
        self.assertAllClose(fn_single(p2, sv2, op2, unit_og),
                            grad_ref_b2,
                            atol=1e-6)
        for og in (tf.constant(2.0, dtype=tf.float32), unit_og):
            with tf.GradientTape() as tape:
                tape.watch(sv2)
                fid = fidelity_op.fidelity(p2, inputs.symbol_names, sv2, op2)
            self.assertAllClose(tape.gradient(fid, sv2, output_gradients=og),
                                grad_ref_b2,
                                atol=1e-6)

    def test_gradient_matches_compute_gradient(self):
        """Tests numerical Jacobian parity via tf.test.compute_gradient."""
        inputs = self._single_qubit_fidelity_inputs()

        theoretical, numerical = tf.test.compute_gradient(
            lambda x: fidelity_op.fidelity(inputs.programs, inputs.symbol_names,
                                           x, inputs.other_programs),
            [inputs.symbol_values])
        self.assertAllClose(theoretical[0], numerical[0], atol=1e-3)

    def test_gradient_float64_inputs(self):
        """Tests float64 upstream ops and multi-consumer losses keep float64."""
        inputs = self._single_qubit_fidelity_inputs()
        grad_ref = self._reference_fidelity_grad(inputs)

        sv_f64 = 0.5 * tf.cast(inputs.symbol_values, tf.float64)
        with tf.GradientTape() as tape:
            tape.watch(sv_f64)
            fid64 = fidelity_op.fidelity(inputs.programs, inputs.symbol_names,
                                         2.0 * sv_f64, inputs.other_programs)
            loss64 = tf.reduce_sum(
                tf.cast(inputs.weights, tf.float64) *
                tf.cast(fid64, tf.float64))
            loss64 = loss64 + tf.reduce_sum(sv_f64)
        grad_f64 = tape.gradient(loss64, sv_f64)
        self.assertDTypeEqual(grad_f64, tf.float64.as_numpy_dtype)
        self.assertAllClose(grad_f64, 2.0 * grad_ref.numpy() + 1.0, atol=1e-4)

    def test_second_order_gradient_is_none(self):
        """Tests nested tapes see no second-order gradient."""
        inputs = self._single_qubit_fidelity_inputs()
        with tf.GradientTape() as outer:
            outer.watch(inputs.symbol_values)
            with tf.GradientTape() as inner:
                inner.watch(inputs.symbol_values)
                fid = fidelity_op.fidelity(inputs.programs, inputs.symbol_names,
                                           inputs.symbol_values,
                                           inputs.other_programs)
                loss = tf.reduce_sum(inputs.weights * fid)
            grad = inner.gradient(loss, inputs.symbol_values)
        self.assertIsNone(outer.gradient(grad, inputs.symbol_values))

    @parameterized.parameters([
        {
            'n_qubits': 5,
            'batch_size': 1,
            'inner_dim_size': 5
        },
        {
            'n_qubits': 5,
            'batch_size': 3,
            'inner_dim_size': 2
        },
    ])
    def test_tf_gradient_correctness_without_symbols(self, n_qubits, batch_size,
                                                     inner_dim_size):
        """Tests that tf.gradient of inner_product works without symbols."""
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

        with tf.GradientTape() as tape:
            tape.watch(symbol_values)
            ip = fidelity_op.fidelity(programs, symbol_names, symbol_values,
                                      other_programs)
        out = tape.gradient(ip, symbol_values)
        self.assertAllClose(out, tf.zeros_like(symbol_values), atol=1e-3)
        self.assertDTypeEqual(out, tf.float32.as_numpy_dtype)

    def test_correctness_no_circuit(self):
        """Test the inner product between no circuits."""

        empty_circuit = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        empty_symbols = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        empty_values = tf.raw_ops.Empty(shape=(0, 0), dtype=tf.float32)
        other_program = tf.raw_ops.Empty(shape=(0, 0), dtype=tf.string)

        out = fidelity_op.fidelity(empty_circuit, empty_symbols, empty_values,
                                   other_program)
        self.assertShapeEqual(np.zeros((0, 0)), out)
        self.assertDTypeEqual(out, tf.float32.as_numpy_dtype)

    def test_tf_gradient_correctness_no_circuit(self):
        """Test the fidelity grad between no circuits and empty shapes."""
        empty_circuit = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        empty_symbols = tf.raw_ops.Empty(shape=(0,), dtype=tf.string)
        empty_values = tf.raw_ops.Empty(shape=(0, 0), dtype=tf.float32)
        other_program = tf.raw_ops.Empty(shape=(0, 0), dtype=tf.string)

        with tf.GradientTape() as tape:
            tape.watch(empty_values)
            out = fidelity_op.fidelity(empty_circuit, empty_symbols,
                                       empty_values, other_program)
        grad = tape.gradient(out, empty_values)

        self.assertShapeEqual(np.zeros((0, 0)), grad)
        self.assertDTypeEqual(grad, tf.float32.as_numpy_dtype)

        # Verify gradients on an empty batch that still defines symbols.
        sym_names = tf.constant(['alpha', 'beta'])
        empty_sym_vals = tf.raw_ops.Empty(shape=(0, 2), dtype=tf.float32)
        empty_others = tf.raw_ops.Empty(shape=(0, 3), dtype=tf.string)
        with tf.GradientTape() as tape:
            tape.watch(empty_sym_vals)
            out = fidelity_op.fidelity(empty_circuit, sym_names, empty_sym_vals,
                                       empty_others)
        grad = tape.gradient(out, empty_sym_vals)
        self.assertShapeEqual(np.zeros((0, 2)), grad)
        self.assertDTypeEqual(grad, tf.float32.as_numpy_dtype)

        @tf.function
        def fn_empty_batch(sv):
            with tf.GradientTape() as t:
                t.watch(sv)
                f = fidelity_op.fidelity(empty_circuit, sym_names, sv,
                                         empty_others)
            return t.gradient(f, sv)

        empty_batch_ops = [
            op.type for op in fn_empty_batch.get_concrete_function(
                empty_sym_vals).graph.get_operations()
        ]
        self.assertEqual(empty_batch_ops.count('TfqInnerProductGrad'), 0)
        self.assertEqual(empty_batch_ops.count('EnsureShape'), 0)

    def test_tf_gradient_zero_other_programs(self):
        """Tests fidelity gradient on a non-empty batch with zero others."""
        qubits = cirq.GridQubit.rect(1, 2)
        sym_names = tf.constant(['alpha', 'beta'])
        circuits, _ = util.random_symbol_circuit_resolver_batch(
            qubits, ['alpha', 'beta'], 2)
        programs = util.convert_to_tensor(circuits)
        vals = tf.zeros((2, 2), dtype=tf.float32)
        zero_others = tf.raw_ops.Empty(shape=(2, 0), dtype=tf.string)
        with tf.GradientTape() as tape:
            tape.watch(vals)
            out = fidelity_op.fidelity(programs, sym_names, vals, zero_others)
        grad = tape.gradient(out, vals)
        self.assertAllClose(grad, np.zeros((2, 2), dtype=np.float32))
        self.assertDTypeEqual(grad, tf.float32.as_numpy_dtype)

        @tf.function
        def fn_zero_others(sv):
            with tf.GradientTape() as t:
                t.watch(sv)
                f = fidelity_op.fidelity(programs, sym_names, sv, zero_others)
            return t.gradient(f, sv)

        zero_other_ops = [
            op.type for op in fn_zero_others.get_concrete_function(
                vals).graph.get_operations()
        ]
        self.assertEqual(zero_other_ops.count('TfqInnerProductGrad'), 0)
        self.assertEqual(zero_other_ops.count('EnsureShape'), 0)


if __name__ == "__main__":
    tf.test.main()
