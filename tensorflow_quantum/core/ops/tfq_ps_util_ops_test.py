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
"""Test for ParameterShift specific C++ ops."""
# Remove PYTHONPATH collisions for protobuf.
# pylint: disable=wrong-import-position
import math
import sys

NEW_PATH = [x for x in sys.path if 'com_google_protobuf' not in x]
sys.path = NEW_PATH
# pylint: enable=wrong-import-position

import numpy as np
import tensorflow as tf
import sympy
import cirq

from tensorflow_quantum.core.ops import tfq_ps_util_ops
from tensorflow_quantum.core.proto import program_pb2
from tensorflow_quantum.core.serialize import serializer
from tensorflow_quantum.python import util


def _complex_test_circuit():
    t = sympy.Symbol('t')
    r = sympy.Symbol('r')
    qubits = cirq.GridQubit.rect(1, 6)
    circuit_batch = [
        cirq.Circuit(
            cirq.Moment([cirq.H(q) for q in qubits]),
            cirq.Moment([
                cirq.X(qubits[4]),
                cirq.PhasedXPowGate(phase_exponent=np.random.random() * t).on(
                    qubits[5]),
                cirq.ISwapPowGate(exponent=np.random.random() * t).on(
                    qubits[0], qubits[1]),
                cirq.FSimGate(theta=np.random.random() * t,
                              phi=np.random.random() * r).on(
                                  qubits[2], qubits[3])
            ]), cirq.Moment([cirq.H(q) for q in qubits])),
        cirq.Circuit(
            cirq.FSimGate(theta=np.random.random() * t,
                          phi=np.random.random() * r).on(*qubits[:2]),
            cirq.FSimGate(theta=np.random.random() * r,
                          phi=np.random.random() * t).on(qubits[1], qubits[0])),
        cirq.Circuit(
            cirq.Moment([
                cirq.ISwapPowGate(exponent=np.random.random() *
                                  t).on(*qubits[:2]),
                cirq.PhasedXPowGate(phase_exponent=np.random.random() * r).on(
                    qubits[2]),
                cirq.ISwapPowGate(exponent=np.random.random() *
                                  r).on(*qubits[3:5])
            ]))
    ]
    return circuit_batch


class PsWeightsWorkerStatusSyncTest(tf.test.TestCase):
    """Tests worker status sync in tfq_ps_weights_from_symbols."""

    def test_missing_symbols_batch(self):
        """Tests multi-threaded batches with missing symbols fail."""
        bit = cirq.LineQubit(0)
        sym_alpha = sympy.Symbol('alpha')
        sym_missing = sympy.Symbol('missing')
        valid_circuit = cirq.Circuit(cirq.X(bit)**(sym_alpha * 1.5))
        missing_circuit = cirq.Circuit(cirq.X(bit)**(sym_missing * 2.0))

        valid_raw = util.convert_to_tensor([valid_circuit]).numpy()[0]
        missing_raw = util.convert_to_tensor([missing_circuit]).numpy()[0]
        symbols = tf.constant(['alpha'])

        # 1. Fully invalid batch: 256 circuits with missing symbol.
        all_missing_tensor = tf.constant([missing_raw] * 256)
        for _ in range(20):
            with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                        'not found in symbols'):
                tfq_ps_util_ops.tfq_ps_weights_from_symbols(
                    all_missing_tensor, symbols)

        # 2. Mixed batch: 250 valid circuits and 6 missing-symbol entries.
        mixed_batch = [valid_raw] * 256
        for idx in [0, 42, 100, 150, 200, 255]:
            mixed_batch[idx] = missing_raw
        mixed_tensor = tf.constant(mixed_batch)
        for _ in range(20):
            with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                        'not found in symbols'):
                tfq_ps_util_ops.tfq_ps_weights_from_symbols(
                    mixed_tensor, symbols)


class PSDecomposeTest(tf.test.TestCase):
    """Tests on tfq_ps_decompose"""

    def test_iswap_gate_test(self):
        """Test 1 ISwapPowGate decomposition."""
        t = sympy.Symbol('t')
        qubits = cirq.GridQubit.rect(1, 2)
        circuit = cirq.Circuit(
            cirq.ISwapPowGate(exponent=np.random.random() * t).on(*qubits))
        inputs = util.convert_to_tensor([circuit])
        outputs = tfq_ps_util_ops.tfq_ps_decompose(inputs)
        decomposed_programs = util.from_tensor(outputs)
        rand_resolver = {'t': np.random.random()}
        self.assertAllClose(cirq.unitary(
            cirq.resolve_parameters(circuit, rand_resolver)),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_programs[0],
                                                        rand_resolver)),
                            atol=1e-5)

    def test_phased_x_pow_gate_test(self):
        """Test 1 PhasedXPowGate decomposition."""
        t = sympy.Symbol('t')
        r = sympy.Symbol('r')
        q = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(
            cirq.PhasedXPowGate(phase_exponent=np.random.random() * r,
                                exponent=np.random.random() * t).on(q))
        inputs = util.convert_to_tensor([circuit])
        outputs = tfq_ps_util_ops.tfq_ps_decompose(inputs)
        decomposed_programs = util.from_tensor(outputs)
        rand_resolver = {'t': np.random.random(), 'r': np.random.random()}
        self.assertAllClose(cirq.unitary(
            cirq.resolve_parameters(circuit, rand_resolver)),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_programs[0],
                                                        rand_resolver)),
                            atol=1e-5)

    def test_fsim_gate_test(self):
        """Test 1 FSimPowGate decomposition."""
        t = sympy.Symbol('t')
        r = sympy.Symbol('r')
        qubits = cirq.GridQubit.rect(1, 2)
        circuit = cirq.Circuit(
            cirq.FSimGate(theta=np.random.random() * r,
                          phi=np.random.random() * t).on(*qubits))
        inputs = util.convert_to_tensor([circuit])
        outputs = tfq_ps_util_ops.tfq_ps_decompose(inputs)
        decomposed_programs = util.from_tensor(outputs)
        rand_resolver = {'t': np.random.random(), 'r': np.random.random()}
        self.assertAllClose(cirq.unitary(
            cirq.resolve_parameters(circuit, rand_resolver)),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_programs[0],
                                                        rand_resolver)),
                            atol=1e-5)

    def test_decompose_with_complex_circuit(self):
        """Test decompose with complex circuit."""
        names = ['CLAE', 'HRYV', 'IRKB', 'LKRV', 'PJOU', 'CJKX', 'NASW']
        # Test circuit has a Moment with 1) FSimGate & PhasedXPowGate,
        # 2) PhasedXPowGate & ISwapPowGate and 3) FSimGate & ISwapPowGate.
        # Be careful, they are not decomposed if not parameterized.
        circuit_batch = [
            cirq.Circuit([
                cirq.Moment([
                    cirq.FSimGate(
                        theta=0.10338130973488413 * sympy.Symbol('CLAE'),
                        phi=0.10338130973488413 * sympy.Symbol('IRKB')).on(
                            cirq.GridQubit(0, 2), cirq.GridQubit(0, 3)),
                    cirq.PhasedXPowGate(phase_exponent=1.0,
                                        exponent=0.86426029696045281 *
                                        sympy.Symbol('HRYV')).on(
                                            cirq.GridQubit(0, 1)),
                ]),
                cirq.Moment([
                    cirq.Y.on(cirq.GridQubit(0, 3)),
                    cirq.Z.on(cirq.GridQubit(0, 0)),
                    cirq.FSimGate(theta=1, phi=1).on(cirq.GridQubit(0, 1),
                                                     cirq.GridQubit(0, 2)),
                ]),
                cirq.Moment([
                    (cirq.CNOT**(0.92874230274398684 *
                                 sympy.Symbol('IRKB'))).on(
                                     cirq.GridQubit(0, 1), cirq.GridQubit(0,
                                                                          2)),
                ]),
                cirq.Moment([
                    cirq.PhasedXPowGate(phase_exponent=sympy.Symbol('PJOU'),
                                        exponent=0.2081415255258906 *
                                        sympy.Symbol('LKRV')).on(
                                            cirq.GridQubit(0, 2)),
                    (cirq.ISWAP**(0.32860954996781722 *
                                  sympy.Symbol('PJOU'))).on(
                                      cirq.GridQubit(0, 1),
                                      cirq.GridQubit(0, 3)),
                ]),
                cirq.Moment([
                    cirq.PhasedXPowGate(phase_exponent=sympy.Symbol('CJKX')).on(
                        cirq.GridQubit(0, 1)),
                    cirq.ZZ.on(cirq.GridQubit(0, 0), cirq.GridQubit(0, 3)),
                    (cirq.X**(0.6826594585474709 * sympy.Symbol('HRYV'))).on(
                        cirq.GridQubit(0, 2)),
                ]),
                cirq.Moment([
                    (cirq.ZZ**(0.18781276022427218 * sympy.Symbol('PJOU'))).on(
                        cirq.GridQubit(0, 0), cirq.GridQubit(0, 3)),
                ]),
                cirq.Moment([
                    cirq.Y.on(cirq.GridQubit(0, 0)),
                ]),
                cirq.Moment([
                    cirq.FSimGate(
                        theta=0.13793763138552417 * sympy.Symbol('CJKX'),
                        phi=0.13793763138552417 * sympy.Symbol('PJOU')).on(
                            cirq.GridQubit(0, 2), cirq.GridQubit(0, 3)),
                    (cirq.ISWAP**(0.028165738453673095 *
                                  sympy.Symbol('NASW'))).on(
                                      cirq.GridQubit(0, 0),
                                      cirq.GridQubit(0, 1)),
                ]),
                cirq.Moment([
                    cirq.FSimGate(
                        theta=0.74356520426349459 * sympy.Symbol('CJKX'),
                        phi=0.74356520426349459 * sympy.Symbol('NASW')).on(
                            cirq.GridQubit(0, 3), cirq.GridQubit(0, 0)),
                ]),
                cirq.Moment([
                    cirq.CNOT.on(cirq.GridQubit(0, 0), cirq.GridQubit(0, 2)),
                    cirq.SWAP.on(cirq.GridQubit(0, 3), cirq.GridQubit(0, 1)),
                ]),
                cirq.Moment([
                    cirq.H.on(cirq.GridQubit(0, 3)),
                    cirq.H.on(cirq.GridQubit(0, 2)),
                    cirq.CNOT.on(cirq.GridQubit(0, 1), cirq.GridQubit(0, 0)),
                ]),
                cirq.Moment([
                    cirq.CNOT.on(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)),
                    cirq.YY.on(cirq.GridQubit(0, 2), cirq.GridQubit(0, 3)),
                ]),
                cirq.Moment([
                    cirq.CZ.on(cirq.GridQubit(0, 1), cirq.GridQubit(0, 0)),
                    cirq.CNOT.on(cirq.GridQubit(0, 2), cirq.GridQubit(0, 3)),
                ]),
                cirq.Moment([
                    cirq.FSimGate(theta=1, phi=1).on(cirq.GridQubit(0, 0),
                                                     cirq.GridQubit(0, 2)),
                    cirq.CNOT.on(cirq.GridQubit(0, 3), cirq.GridQubit(0, 1)),
                ]),
                cirq.Moment([
                    cirq.FSimGate(theta=1, phi=1).on(cirq.GridQubit(0, 0),
                                                     cirq.GridQubit(0, 3)),
                    cirq.SWAP.on(cirq.GridQubit(0, 2), cirq.GridQubit(0, 1)),
                ]),
                cirq.Moment([
                    cirq.Y.on(cirq.GridQubit(0, 0)),
                    cirq.PhasedXPowGate(phase_exponent=1.0).on(
                        cirq.GridQubit(0, 2)),
                    cirq.FSimGate(theta=1, phi=1).on(cirq.GridQubit(0, 1),
                                                     cirq.GridQubit(0, 3)),
                ]),
            ])
        ]

        # Decompose programs.
        inputs = util.convert_to_tensor(circuit_batch)
        outputs = tfq_ps_util_ops.tfq_ps_decompose(inputs)
        decomposed_programs = util.from_tensor(outputs)
        self.assertEqual(len(decomposed_programs), len(circuit_batch))

        # Original programs has parameterized ISP, PXP, FSIM, but this result
        # has no such gates at all. All parameterized gates have at most two
        # eigenvalues. There are still ISwap and PhasedX(1.0) because they are
        # not parameterized, which doesn't affect ParameterShift differentiation
        # at all.
        for program in decomposed_programs:
            for moment in program:
                for gate_op in moment:
                    # Consider parameterized gates only
                    if cirq.is_parameterized(gate_op.gate):
                        # Check I. The gate should have _eigen_components.
                        self.assertTrue(
                            hasattr(gate_op.gate, '_eigen_components'))
                        # Check II. The gate should have two eigen values.
                        self.assertEqual(len(gate_op.gate._eigen_components()),
                                         2, gate_op.gate)
        # Now all programs don't have ISWAP & PhasedXPowGate because ISWAP has
        # 3 eigenvalues and PhasedXPowGate doesn't have _eigen_components.
        # Check if two programs are identical.
        rand_resolver = {name: np.random.random() for name in names}
        self.assertAllClose(cirq.unitary(
            cirq.resolve_parameters(circuit_batch[0], rand_resolver)),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_programs[0],
                                                        rand_resolver)),
                            atol=1e-5)

    def test_moment_preservation(self):
        """Test Moment-structure preservation."""
        t = sympy.Symbol('t')
        r = sympy.Symbol('r')
        qubits = cirq.LineQubit.range(6)
        circuit_batch = [
            cirq.Circuit(
                cirq.Moment([cirq.H(q) for q in qubits]),
                cirq.Moment([
                    cirq.X(qubits[4]),
                    cirq.PhasedXPowGate(phase_exponent=np.random.random() *
                                        t).on(qubits[5]),
                    cirq.ISwapPowGate(exponent=np.random.random() * t).on(
                        qubits[0], qubits[1]),
                    cirq.FSimGate(theta=np.random.random() * t,
                                  phi=np.random.random() * r).on(
                                      qubits[2], qubits[3])
                ]), cirq.Moment([cirq.H(q) for q in qubits]))
        ]
        inputs = util.convert_to_tensor(circuit_batch)
        outputs = tfq_ps_util_ops.tfq_ps_decompose(inputs)
        decomposed_programs = util.from_tensor(outputs)
        # Now all programs don't have ISWAP & PhasedXPowGate because ISWAP has
        # 3 eigenvalues and PhasedXPowGate doesn't have _eigen_components.
        # Check if two programs are identical.
        rand_resolver = {'t': np.random.random(), 'r': np.random.random()}
        self.assertAllClose(cirq.unitary(
            cirq.resolve_parameters(circuit_batch[0], rand_resolver)),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_programs[0],
                                                        rand_resolver)),
                            atol=1e-5)
        # Check if the Moments are conserved.
        max_decomposed_length = 3
        n_non_decomposed_moments = 2
        self.assertEqual(len(decomposed_programs[0]),
                         n_non_decomposed_moments + max_decomposed_length)
        # Total length of Moments = 5
        # The non-decomposed moments should be the same.
        self.assertEqual(decomposed_programs[0][0], circuit_batch[0][0])
        self.assertEqual(decomposed_programs[0][-1], circuit_batch[0][-1])
        # Check parallelized decompose gates in Moment[1]~[3].
        # The target ops are replaced by the first decomposition gates. It means
        # the first Moment has exactly the same number of gate ops.
        self.assertEqual(len(decomposed_programs[0][1]),
                         len(circuit_batch[0][1]))
        # From the second Moments, the Moments only have decomposition gates.
        # In this example, two ISwapPowGate & one PhasedXPowGate are located.
        # Since PhasedXPowGate, ISwapPowGate, FSimGate has 3, 2, 3 result gates
        # Moment[2] have 3 gate ops and Moment[3] have 2 gate ops.
        self.assertEqual(len(decomposed_programs[0][2]), 3)
        self.assertEqual(len(decomposed_programs[0][3]), 2)

    def test_more_complex_moment_preservation(self):
        """Test Moment-structure preservation."""
        circuit_batch = _complex_test_circuit()
        inputs = util.convert_to_tensor(circuit_batch)
        outputs = tfq_ps_util_ops.tfq_ps_decompose(inputs)
        decomposed_programs = util.from_tensor(outputs)
        # Now all programs don't have ISWAP & PhasedXPowGate because ISWAP has
        # 3 eigenvalues and PhasedXPowGate doesn't have _eigen_components.
        # Check if two programs are identical.
        rand_resolver = {'t': np.random.random(), 'r': np.random.random()}
        for i in range(3):
            self.assertAllClose(cirq.unitary(
                cirq.resolve_parameters(circuit_batch[i], rand_resolver)),
                                cirq.unitary(
                                    cirq.resolve_parameters(
                                        decomposed_programs[i], rand_resolver)),
                                atol=1e-5)
        # Check if the Moments are conserved.
        # Circuit 1.
        max_decomposed_length = 3
        n_non_decomposed_moments = 2
        self.assertEqual(len(decomposed_programs[0]),
                         n_non_decomposed_moments + max_decomposed_length)
        # Total length of Moments = 5
        # The non-decomposed moments should be the same.
        self.assertEqual(decomposed_programs[0][0], circuit_batch[0][0])
        self.assertEqual(decomposed_programs[0][-1], circuit_batch[0][-1])
        # Check parallelized decompose gates in Moment[1]~[3].
        # The target ops are replaced by the first decomposition gates. It means
        # the first Moment has exactly the same number of gate ops.
        self.assertEqual(len(decomposed_programs[0][1]),
                         len(circuit_batch[0][1]))
        # From the second Moments, the Moments only have decomposition gates.
        # In this example, two ISwapPowGate & one PhasedXPowGate are located.
        # Since PhasedXPowGate, ISwapPowGate, FSimGate has 3, 2, 3 result gates
        # Moment[2] have 3 gate ops and Moment[3] have 2 gate ops.
        self.assertEqual(len(decomposed_programs[0][2]), 3)
        self.assertEqual(len(decomposed_programs[0][3]), 2)

        # Circuit 2. two FSimGates.
        self.assertEqual(len(decomposed_programs[1]), 2 * max_decomposed_length)

        # Circuit 3. one PXP between two ISwapPowGates.
        self.assertEqual(len(decomposed_programs[2]), max_decomposed_length)

    def test_missing_required_args(self):
        """Ensure missing required operation args raise InvalidArgumentError."""
        program = program_pb2.Program()
        op = program.circuit.moments.add().operations.add()
        op.gate.id = 'PISP'
        with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                    'Could not find arg: exponent in op'):
            tfq_ps_util_ops.tfq_ps_decompose(
                tf.constant([program.SerializeToString()]))

        t = sympy.Symbol('t')
        r = sympy.Symbol('r')
        q0, q1 = cirq.GridQubit.rect(1, 2)
        cases = [
            (cirq.PhasedISwapPowGate(exponent=t, phase_exponent=r).on(q0, q1),
             ('exponent', 'phase_exponent')),
            (cirq.ISwapPowGate(exponent=t).on(q0, q1), ('exponent',)),
            (cirq.PhasedXPowGate(exponent=t, phase_exponent=r).on(q0),
             ('exponent', 'phase_exponent')),
            (cirq.FSimGate(theta=t, phi=r).on(q0, q1), ('theta', 'phi')),
        ]
        for gate_op, required_keys in cases:
            circuit = cirq.Circuit(gate_op)
            for key in required_keys:
                proto = serializer.serialize_circuit(circuit)
                del proto.circuit.moments[0].operations[0].args[key]
                with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                            f'Could not find arg: {key} in op'):
                    tfq_ps_util_ops.tfq_ps_decompose(
                        tf.constant([proto.SerializeToString()]))

    def test_phased_iswap_numeric_exponent_symbolic_phase(self):
        """Test PISP decomposition with numeric exponent and symbolic phase."""
        q0, q1 = cirq.GridQubit.rect(1, 2)
        beta = sympy.Symbol('beta')
        test_cases = [
            # Default exponent=1.0, unscaled symbol.
            (cirq.PhasedISwapPowGate(phase_exponent=beta), 1.0),
            # Fractional positive exponent.
            (cirq.PhasedISwapPowGate(phase_exponent=beta, exponent=0.5), 0.5),
            # Negative exponent.
            (cirq.PhasedISwapPowGate(phase_exponent=beta,
                                     exponent=-0.75), -0.75),
            # Zero exponent.
            (cirq.PhasedISwapPowGate(phase_exponent=beta, exponent=0.0), 0.0),
            # Exponent with magnitude > 1 and scaled symbolic phase_exponent.
            (cirq.PhasedISwapPowGate(phase_exponent=0.73 * beta,
                                     exponent=1.75), 1.75),
        ]
        for gate, expected_exp in test_cases:
            circuit = cirq.Circuit(gate.on(q0, q1))
            decomposed = util.from_tensor(
                tfq_ps_util_ops.tfq_ps_decompose(
                    util.convert_to_tensor([circuit])))[0]

            # Ensure no spurious empty symbol is introduced.
            self.assertEqual(cirq.parameter_names(decomposed), {'beta'})
            self.assertLen(decomposed.moments, 6)

            xx_op = decomposed.moments[2].operations[0]
            yy_op = decomposed.moments[3].operations[0]
            self.assertIsInstance(xx_op.gate, cirq.XXPowGate)
            self.assertIsInstance(yy_op.gate, cirq.YYPowGate)
            self.assertFalse(cirq.is_parameterized(xx_op))
            self.assertFalse(cirq.is_parameterized(yy_op))
            self.assertAllClose(xx_op.gate.exponent,
                                -0.5 * expected_exp,
                                atol=1e-5)
            self.assertAllClose(yy_op.gate.exponent,
                                -0.5 * expected_exp,
                                atol=1e-5)
            self.assertAllClose(xx_op.gate.global_shift, -0.5, atol=1e-5)
            self.assertAllClose(yy_op.gate.global_shift, -0.5, atol=1e-5)

            for moment in decomposed:
                for gate_op in moment:
                    if cirq.is_parameterized(gate_op.gate):
                        self.assertTrue(
                            hasattr(gate_op.gate, '_eigen_components'))
                        self.assertEqual(len(gate_op.gate._eigen_components()),
                                         2, gate_op.gate)

            for beta_val in (-0.61, 0.0, 0.72):
                resolver = {'beta': beta_val}
                self.assertAllClose(
                    cirq.unitary(cirq.resolve_parameters(circuit, resolver)),
                    cirq.unitary(cirq.resolve_parameters(decomposed, resolver)),
                    atol=1e-5)

    def test_phased_iswap_mixed_and_non_parameterized(self):
        """Test PISP with symbolic exponent, both symbolic, or both numeric."""
        q0, q1 = cirq.GridQubit.rect(1, 2)
        alpha = sympy.Symbol('alpha')
        beta = sympy.Symbol('beta')

        # Symbolic exponent with numeric phase_exponent.
        circuit_sym_exp = cirq.Circuit(
            cirq.PhasedISwapPowGate(phase_exponent=0.37,
                                    exponent=0.73 * alpha).on(q0, q1))
        decomposed_sym_exp = util.from_tensor(
            tfq_ps_util_ops.tfq_ps_decompose(
                util.convert_to_tensor([circuit_sym_exp])))[0]
        self.assertEqual(cirq.parameter_names(decomposed_sym_exp), {'alpha'})
        self.assertLen(decomposed_sym_exp.moments, 6)
        self.assertAllClose(cirq.unitary(
            cirq.resolve_parameters(circuit_sym_exp, {'alpha': 0.41})),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_sym_exp,
                                                        {'alpha': 0.41})),
                            atol=1e-5)

        # Both symbolic with non-unit scalars.
        circuit_both = cirq.Circuit(
            cirq.PhasedISwapPowGate(phase_exponent=-0.41 * beta,
                                    exponent=0.73 * alpha).on(q0, q1))
        decomposed_both = util.from_tensor(
            tfq_ps_util_ops.tfq_ps_decompose(
                util.convert_to_tensor([circuit_both])))[0]
        self.assertEqual(cirq.parameter_names(decomposed_both),
                         {'alpha', 'beta'})
        self.assertLen(decomposed_both.moments, 6)
        resolver = {'alpha': 0.41, 'beta': 0.63}
        self.assertAllClose(
            cirq.unitary(cirq.resolve_parameters(circuit_both, resolver)),
            cirq.unitary(cirq.resolve_parameters(decomposed_both, resolver)),
            atol=1e-5)

        # Both numeric: gate must remain undecomposed.
        circuit_const = cirq.Circuit(
            cirq.PhasedISwapPowGate(phase_exponent=0.37,
                                    exponent=0.5).on(q0, q1))
        decomposed_const = util.from_tensor(
            tfq_ps_util_ops.tfq_ps_decompose(
                util.convert_to_tensor([circuit_const])))[0]
        self.assertLen(decomposed_const.moments, 1)
        self.assertIsInstance(decomposed_const.moments[0].operations[0].gate,
                              cirq.PhasedISwapPowGate)
        self.assertAllClose(cirq.unitary(circuit_const),
                            cirq.unitary(decomposed_const),
                            atol=1e-5)

    def test_phased_iswap_numeric_exponent_controlled(self):
        """Test controlled PISP with numeric exponent and symbolic phase."""
        q0, q1, c0 = cirq.GridQubit.rect(1, 3)
        beta = sympy.Symbol('beta')
        for control_val in (0, 1):
            circuit = cirq.Circuit(
                cirq.PhasedISwapPowGate(phase_exponent=0.73 * beta,
                                        exponent=0.5).on(q0, q1).controlled_by(
                                            c0, control_values=[control_val]))
            decomposed = util.from_tensor(
                tfq_ps_util_ops.tfq_ps_decompose(
                    util.convert_to_tensor([circuit])))[0]
            self.assertEqual(cirq.parameter_names(decomposed), {'beta'})
            self.assertLen(decomposed.moments, 6)
            for moment in decomposed:
                op = moment.operations[0]
                self.assertEqual(op.controls, (c0,))
                self.assertEqual(op.control_values,
                                 cirq.ProductOfSums([[control_val]]))
            resolver = {'beta': 0.58}
            self.assertAllClose(
                cirq.unitary(cirq.resolve_parameters(circuit, resolver)),
                cirq.unitary(cirq.resolve_parameters(decomposed, resolver)),
                atol=1e-5)

    def test_phased_iswap_numeric_exponent_proto_edge_cases(self):
        """Test scaled kArgValue, double_value, and missing exponent_scalar."""
        q0, q1 = cirq.GridQubit.rect(1, 2)
        alpha = sympy.Symbol('alpha')
        beta = sympy.Symbol('beta')

        # 1. Partially resolved exponent with non-unit exponent_scalar
        # (matches wire format produced by tfq.resolve_parameters).
        orig = cirq.Circuit(
            cirq.PhasedISwapPowGate(phase_exponent=beta,
                                    exponent=0.7 * alpha).on(q0, q1))
        proto = serializer.serialize_circuit(orig)
        op = proto.circuit.moments[0].operations[0]
        op.args['exponent'].arg_value.float_value = 0.5
        decomposed = util.from_tensor(
            tfq_ps_util_ops.tfq_ps_decompose(
                tf.constant([proto.SerializeToString()])))[0]
        self.assertEqual(cirq.parameter_names(decomposed), {'beta'})
        expected = cirq.resolve_parameters(orig, {'alpha': 0.5, 'beta': 0.72})
        self.assertAllClose(cirq.unitary(expected),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed,
                                                        {'beta': 0.72})),
                            atol=1e-5)

        # 2. double_value encoding for numeric exponent and exponent_scalar.
        proto_double = serializer.serialize_circuit(orig)
        op_double = proto_double.circuit.moments[0].operations[0]
        op_double.args['exponent'].arg_value.double_value = 0.5
        op_double.args['exponent_scalar'].arg_value.double_value = 0.7
        decomposed_double = util.from_tensor(
            tfq_ps_util_ops.tfq_ps_decompose(
                tf.constant([proto_double.SerializeToString()])))[0]
        self.assertEqual(cirq.parameter_names(decomposed_double), {'beta'})
        self.assertAllClose(cirq.unitary(expected),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_double,
                                                        {'beta': 0.72})),
                            atol=1e-5)

        # 3. Missing exponent_scalar and control metadata default cleanly.
        circuit_num = cirq.Circuit(
            cirq.PhasedISwapPowGate(phase_exponent=beta,
                                    exponent=0.5).on(q0, q1))
        proto_minimal = serializer.serialize_circuit(circuit_num)
        op_minimal = proto_minimal.circuit.moments[0].operations[0]
        del op_minimal.args['exponent_scalar']
        del op_minimal.args['control_qubits']
        del op_minimal.args['control_values']
        decomposed_minimal = util.from_tensor(
            tfq_ps_util_ops.tfq_ps_decompose(
                tf.constant([proto_minimal.SerializeToString()])))[0]
        self.assertEqual(cirq.parameter_names(decomposed_minimal), {'beta'})
        self.assertAllClose(cirq.unitary(
            cirq.resolve_parameters(circuit_num, {'beta': 0.72})),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_minimal,
                                                        {'beta': 0.72})),
                            atol=1e-5)

        # 4. Zero exponent and zero exponent_scalar normalize -0.0 to +0.0.
        circuit_zero = cirq.Circuit(
            cirq.PhasedISwapPowGate(phase_exponent=beta,
                                    exponent=0.0).on(q0, q1))
        raw_out_zero = tfq_ps_util_ops.tfq_ps_decompose(
            util.convert_to_tensor([circuit_zero])).numpy()[0]
        out_proto_zero = program_pb2.Program()
        out_proto_zero.ParseFromString(raw_out_zero)
        for moment_idx in (2, 3):
            out_op = out_proto_zero.circuit.moments[moment_idx].operations[0]
            val = out_op.args['exponent'].arg_value.float_value
            self.assertEqual(val, 0.0)
            self.assertEqual(math.copysign(1.0, val), 1.0)

        proto_zero_scalar = serializer.serialize_circuit(orig)
        op_zero_scalar = proto_zero_scalar.circuit.moments[0].operations[0]
        op_zero_scalar.args['exponent_scalar'].arg_value.float_value = 0.0
        raw_out_zero_scalar = tfq_ps_util_ops.tfq_ps_decompose(
            tf.constant([proto_zero_scalar.SerializeToString()])).numpy()[0]
        out_proto_zero_scalar = program_pb2.Program()
        out_proto_zero_scalar.ParseFromString(raw_out_zero_scalar)
        for moment_idx in (2, 3):
            out_op = out_proto_zero_scalar.circuit.moments[
                moment_idx].operations[0]
            val = out_op.args['exponent_scalar'].arg_value.float_value
            self.assertEqual(val, 0.0)
            self.assertEqual(math.copysign(1.0, val), 1.0)

    def _assert_invalid_decompose_proto(self, name, proto, error_regex):
        with self.subTest(name=name):
            with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                        error_regex):
                tfq_ps_util_ops.tfq_ps_decompose(
                    tf.constant([proto.SerializeToString()]))

    def test_iswap_symbolic_exponent_proto_edge_cases(self):
        """Test ISP kSymbol double_value, missing scalar, and zero scalar."""
        q0, q1 = cirq.GridQubit.rect(1, 2)
        alpha = sympy.Symbol('alpha')

        # 1. Valid double_value encoding for exponent_scalar.
        orig_scaled = cirq.Circuit(
            cirq.ISwapPowGate(exponent=0.7 * alpha).on(q0, q1))
        proto_double = serializer.serialize_circuit(orig_scaled)
        op_double = proto_double.circuit.moments[0].operations[0]
        op_double.args['exponent_scalar'].arg_value.double_value = 0.7
        decomposed_double = util.from_tensor(
            tfq_ps_util_ops.tfq_ps_decompose(
                tf.constant([proto_double.SerializeToString()])))[0]
        self.assertEqual(cirq.parameter_names(decomposed_double), {'alpha'})
        self.assertLen(decomposed_double.moments, 2)
        self.assertAllClose(cirq.unitary(
            cirq.resolve_parameters(orig_scaled, {'alpha': 0.41})),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_double,
                                                        {'alpha': 0.41})),
                            atol=1e-5)

        # 2. Missing exponent_scalar and control metadata default cleanly
        # (exponent_scalar defaults to 1.0, not 0.0).
        orig_unit = cirq.Circuit(cirq.ISwapPowGate(exponent=alpha).on(q0, q1))
        proto_minimal = serializer.serialize_circuit(orig_unit)
        op_minimal = proto_minimal.circuit.moments[0].operations[0]
        del op_minimal.args['exponent_scalar']
        del op_minimal.args['control_qubits']
        del op_minimal.args['control_values']
        decomposed_minimal = util.from_tensor(
            tfq_ps_util_ops.tfq_ps_decompose(
                tf.constant([proto_minimal.SerializeToString()])))[0]
        self.assertEqual(cirq.parameter_names(decomposed_minimal), {'alpha'})
        self.assertAllClose(cirq.unitary(
            cirq.resolve_parameters(orig_unit, {'alpha': 0.41})),
                            cirq.unitary(
                                cirq.resolve_parameters(decomposed_minimal,
                                                        {'alpha': 0.41})),
                            atol=1e-5)

        # 3. Zero exponent_scalar normalizes -0.0 to +0.0 on both XXP and YYP.
        proto_zero_scalar = serializer.serialize_circuit(orig_unit)
        op_zero_scalar = proto_zero_scalar.circuit.moments[0].operations[0]
        op_zero_scalar.args['exponent_scalar'].arg_value.float_value = 0.0
        raw_out = tfq_ps_util_ops.tfq_ps_decompose(
            tf.constant([proto_zero_scalar.SerializeToString()])).numpy()[0]
        out_proto = program_pb2.Program()
        out_proto.ParseFromString(raw_out)
        for moment_idx in (0, 1):
            out_op = out_proto.circuit.moments[moment_idx].operations[0]
            val = out_op.args['exponent_scalar'].arg_value.float_value
            self.assertEqual(val, 0.0)
            self.assertEqual(math.copysign(1.0, val), 1.0)

    def test_iswap_and_phased_iswap_invalid_exponent_protos(self):
        """Test malformed exponent and exponent_scalar args raise errors."""
        q0, q1 = cirq.GridQubit.rect(1, 2)
        alpha = sympy.Symbol('alpha')
        beta = sympy.Symbol('beta')
        base_pisp_num = cirq.Circuit(
            cirq.PhasedISwapPowGate(phase_exponent=beta,
                                    exponent=0.5).on(q0, q1))
        base_pisp_sym = cirq.Circuit(
            cirq.PhasedISwapPowGate(phase_exponent=beta,
                                    exponent=alpha).on(q0, q1))
        base_isp_sym = cirq.Circuit(
            cirq.ISwapPowGate(exponent=alpha).on(q0, q1))

        # PISP numeric/malformed exponent cases.
        proto = serializer.serialize_circuit(base_pisp_num)
        proto.circuit.moments[0].operations[0].args['exponent'].Clear()
        self._assert_invalid_decompose_proto(
            'pisp_unset_exponent', proto, 'Unsupported arg type for exponent')

        proto = serializer.serialize_circuit(base_pisp_num)
        proto.circuit.moments[0].operations[0].args['exponent'].func.type = (
            'add')
        self._assert_invalid_decompose_proto(
            'pisp_func_exponent', proto, 'Unsupported arg type for exponent')

        proto = serializer.serialize_circuit(base_pisp_num)
        proto.circuit.moments[0].operations[0].args[
            'exponent'].arg_value.string_value = 'bad'
        self._assert_invalid_decompose_proto(
            'pisp_string_exponent', proto, 'Expected float or double arg value')

        proto = serializer.serialize_circuit(base_pisp_num)
        proto.circuit.moments[0].operations[0].args[
            'exponent_scalar'].symbol = 's'
        self._assert_invalid_decompose_proto(
            'pisp_num_symbol_exponent_scalar', proto,
            'Expected numeric arg value for exponent_scalar')

        proto = serializer.serialize_circuit(base_pisp_num)
        proto.circuit.moments[0].operations[0].args[
            'exponent'].arg_value.double_value = 1e300
        self._assert_invalid_decompose_proto('pisp_overflow_exponent_double',
                                             proto, 'overflows float range')

        proto = serializer.serialize_circuit(base_pisp_num)
        op = proto.circuit.moments[0].operations[0]
        op.args['exponent'].arg_value.float_value = 10.0
        op.args['exponent_scalar'].arg_value.float_value = 1e38
        self._assert_invalid_decompose_proto('pisp_overflow_product_float',
                                             proto, 'overflows float range')

        proto = serializer.serialize_circuit(base_pisp_num)
        op = proto.circuit.moments[0].operations[0]
        op.args['exponent'].arg_value.double_value = 1e200
        op.args['exponent_scalar'].arg_value.double_value = 1e200
        self._assert_invalid_decompose_proto(
            'pisp_overflow_product_double', proto,
            'is non-finite or overflows float range')

        for bad_val in (float('inf'), float('-inf'), float('nan')):
            for field in ('float_value', 'double_value'):
                proto = serializer.serialize_circuit(base_pisp_num)
                op = proto.circuit.moments[0].operations[0]
                setattr(op.args['exponent'].arg_value, field, bad_val)
                self._assert_invalid_decompose_proto(
                    f'pisp_nonfinite_exponent_{field}_{bad_val}', proto,
                    'is non-finite or overflows float range')

        proto = serializer.serialize_circuit(base_pisp_num)
        op = proto.circuit.moments[0].operations[0]
        op.args['exponent'].arg_value.float_value = 0.0
        op.args['exponent_scalar'].arg_value.float_value = float('inf')
        self._assert_invalid_decompose_proto(
            'pisp_zero_times_inf_product', proto,
            'is non-finite or overflows float range')

        # kSymbol error cases exercised across both PISP and ISP call sites.
        for gate_name, base_sym in (('pisp', base_pisp_sym), ('isp',
                                                              base_isp_sym)):
            proto = serializer.serialize_circuit(base_sym)
            proto.circuit.moments[0].operations[0].args['exponent'].symbol = ''
            self._assert_invalid_decompose_proto(
                f'{gate_name}_empty_symbol', proto,
                'Empty symbol name in arg: exponent')

            proto = serializer.serialize_circuit(base_sym)
            proto.circuit.moments[0].operations[0].args[
                'exponent_scalar'].symbol = 's'
            self._assert_invalid_decompose_proto(
                f'{gate_name}_symbol_exponent_scalar', proto,
                'Expected numeric arg value for exponent_scalar')

            proto = serializer.serialize_circuit(base_sym)
            proto.circuit.moments[0].operations[0].args[
                'exponent_scalar'].arg_value.string_value = 'bad'
            self._assert_invalid_decompose_proto(
                f'{gate_name}_string_exponent_scalar', proto,
                'Expected float or double arg value for exponent_scalar')

            proto = serializer.serialize_circuit(base_sym)
            proto.circuit.moments[0].operations[0].args[
                'exponent_scalar'].arg_value.double_value = 1e300
            self._assert_invalid_decompose_proto(
                f'{gate_name}_overflow_exponent_scalar_double', proto,
                'overflows float range')

            for bad_val in (float('inf'), float('-inf'), float('nan')):
                for field in ('float_value', 'double_value'):
                    proto = serializer.serialize_circuit(base_sym)
                    op = proto.circuit.moments[0].operations[0]
                    setattr(op.args['exponent_scalar'].arg_value, field,
                            bad_val)
                    self._assert_invalid_decompose_proto(
                        f'{gate_name}_nonfinite_scalar_{field}_{bad_val}',
                        proto, 'is non-finite or overflows float range')


class PSSymbolReplaceTest(tf.test.TestCase):
    """Tests tfq_ps_symbol_replace."""

    def test_simple_case(self):
        """Test trivial case."""
        bit = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
        )
        inputs = util.convert_to_tensor([circuit])
        symbols = tf.convert_to_tensor(['alpha'])
        new = tf.convert_to_tensor(['new'])
        res = tfq_ps_util_ops.tfq_ps_symbol_replace(inputs, symbols, new)
        output = util.from_tensor(res)
        correct_00 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('new'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
        )
        correct_01 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('new'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
        )
        correct_02 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('new'),
        )
        self.assertEqual(correct_00, output[0][0][0])
        self.assertEqual(correct_01, output[0][0][1])
        self.assertEqual(correct_02, output[0][0][2])

    def test_error(self):
        """Ensure that errors happen with bad inputs."""
        bit = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(cirq.X(bit)**(sympy.Symbol('alpha') * 2))
        inputs = util.convert_to_tensor([[circuit]])
        symbols = tf.convert_to_tensor(['test'])
        replacements = tf.convert_to_tensor(['nothing'])
        with self.assertRaisesRegex(Exception,
                                    expected_regex='rank 1. Got rank 2.'):
            tfq_ps_util_ops.tfq_ps_symbol_replace(inputs, symbols, replacements)

        inputs = tf.convert_to_tensor(['junk'])
        with self.assertRaisesRegex(Exception,
                                    expected_regex='Unparseable proto:'):
            tfq_ps_util_ops.tfq_ps_symbol_replace(inputs, symbols, replacements)

        inputs = util.convert_to_tensor([circuit])
        symbols = tf.convert_to_tensor([['test']])
        replacements = tf.convert_to_tensor(['nothing'])
        with self.assertRaisesRegex(Exception,
                                    expected_regex='rank 1. Got rank 2.'):
            tfq_ps_util_ops.tfq_ps_symbol_replace(inputs, symbols, replacements)

        symbols = tf.convert_to_tensor(['test'])
        replacements = tf.convert_to_tensor([['nothing']])
        with self.assertRaisesRegex(Exception,
                                    expected_regex='rank 1. Got rank 2.'):
            tfq_ps_util_ops.tfq_ps_symbol_replace(inputs, symbols, replacements)

        symbols = tf.convert_to_tensor(['test'])
        replacements = tf.convert_to_tensor(['nothing', 'too long'])
        with self.assertRaisesRegex(
                Exception,
                expected_regex=
                'symbols.shape is not equal to replacement_symbols.shape'):
            tfq_ps_util_ops.tfq_ps_symbol_replace(inputs, symbols, replacements)

    def test_weight_coefficient(self):
        """Test that scalar multiples of trivial case work."""
        bit = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(
            cirq.X(bit)**(sympy.Symbol('alpha') * 2.4),
            cirq.Y(bit)**(sympy.Symbol('alpha') * 3.4),
            cirq.Z(bit)**(sympy.Symbol('alpha') * 4.4),
        )
        inputs = util.convert_to_tensor([circuit])
        symbols = tf.convert_to_tensor(['alpha'])
        new = tf.convert_to_tensor(['new'])
        res = tfq_ps_util_ops.tfq_ps_symbol_replace(inputs, symbols, new)
        output = util.from_tensor(res)
        correct_00 = cirq.Circuit(
            cirq.X(bit)**(sympy.Symbol('new') * 2.4),
            cirq.Y(bit)**(sympy.Symbol('alpha') * 3.4),
            cirq.Z(bit)**(sympy.Symbol('alpha') * 4.4),
        )
        correct_01 = cirq.Circuit(
            cirq.X(bit)**(sympy.Symbol('alpha') * 2.4),
            cirq.Y(bit)**(sympy.Symbol('new') * 3.4),
            cirq.Z(bit)**(sympy.Symbol('alpha') * 4.4),
        )
        correct_02 = cirq.Circuit(
            cirq.X(bit)**(sympy.Symbol('alpha') * 2.4),
            cirq.Y(bit)**(sympy.Symbol('alpha') * 3.4),
            cirq.Z(bit)**(sympy.Symbol('new') * 4.4),
        )
        for i, c in enumerate([correct_00, correct_01, correct_02]):
            u1 = cirq.unitary(
                cirq.resolve_parameters(c,
                                        param_resolver={
                                            'alpha': 1.23,
                                            'new': 4.56
                                        }))
            u2 = cirq.unitary(
                cirq.resolve_parameters(output[0][0][i],
                                        param_resolver={
                                            'alpha': 1.23,
                                            'new': 4.56
                                        }))
            self.assertTrue(cirq.approx_eq(u1, u2, atol=1e-5))

    def test_simple_pad(self):
        """Test simple padding."""
        bit = cirq.LineQubit(1)
        circuit = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
        )
        circuit2 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('beta'),
            cirq.Y(bit)**sympy.Symbol('beta'),
            cirq.Z(bit)**sympy.Symbol('beta'),
        )
        circuit3 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
        )
        inputs = util.convert_to_tensor([circuit, circuit2, circuit3])
        symbols = tf.convert_to_tensor(['alpha', 'beta', 'gamma'])
        new = tf.convert_to_tensor(['new', 'old', 'nothing'])
        res = tfq_ps_util_ops.tfq_ps_symbol_replace(inputs, symbols, new)
        output = util.from_tensor(res)

        correct_00 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('new'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
        )
        correct_01 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('new'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
        )
        correct_02 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('new'),
        )
        self.assertEqual(correct_00, output[0][0][0])
        self.assertEqual(correct_01, output[0][0][1])
        self.assertEqual(correct_02, output[0][0][2])

        self.assertEqual(correct_00, output[2][0][0])
        self.assertEqual(correct_01, output[2][0][1])
        self.assertEqual(correct_02, output[2][0][2])

        correct_10 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('old'),
            cirq.Y(bit)**sympy.Symbol('beta'),
            cirq.Z(bit)**sympy.Symbol('beta'),
        )
        correct_11 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('beta'),
            cirq.Y(bit)**sympy.Symbol('old'),
            cirq.Z(bit)**sympy.Symbol('beta'),
        )
        correct_12 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('beta'),
            cirq.Y(bit)**sympy.Symbol('beta'),
            cirq.Z(bit)**sympy.Symbol('old'),
        )
        self.assertEqual(correct_10, output[1][1][0])
        self.assertEqual(correct_11, output[1][1][1])
        self.assertEqual(correct_12, output[1][1][2])

        correct_20 = cirq.Circuit()
        correct_21 = cirq.Circuit()
        correct_22 = cirq.Circuit()
        self.assertEqual(correct_20, output[2][2][0])
        self.assertEqual(correct_21, output[2][2][1])
        self.assertEqual(correct_22, output[2][2][2])

        correct = cirq.Circuit()
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    if i != j and (not (i == 2 and j == 0)):
                        self.assertEqual(correct, output[i][j][k])

    def test_complex_pad(self):
        """Test trickier padding."""
        bit = cirq.GridQubit(0, 0)
        bit2 = cirq.GridQubit(0, 1)
        circuit = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
            cirq.XX(bit, bit2)**sympy.Symbol('alpha'))
        circuit2 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('beta'),
            cirq.Y(bit)**sympy.Symbol('beta'),
            cirq.Z(bit)**sympy.Symbol('beta'),
            cirq.XX(bit, bit2)**sympy.Symbol('alpha'))
        circuit3 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
            cirq.XX(bit, bit2)**sympy.Symbol('alpha'))
        inputs = util.convert_to_tensor([circuit, circuit2, circuit3])
        symbols = tf.convert_to_tensor(['alpha', 'beta', 'gamma'])
        new = tf.convert_to_tensor(['new', 'old', 'nothing'])
        res = tfq_ps_util_ops.tfq_ps_symbol_replace(inputs, symbols, new)
        output = util.from_tensor(res)

        correct_000 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('new'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
            cirq.XX(bit, bit2)**sympy.Symbol('alpha'))
        correct_001 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('new'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
            cirq.XX(bit, bit2)**sympy.Symbol('alpha'))
        correct_002 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('new'),
            cirq.XX(bit, bit2)**sympy.Symbol('alpha'))
        correct_003 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('alpha'),
            cirq.Y(bit)**sympy.Symbol('alpha'),
            cirq.Z(bit)**sympy.Symbol('alpha'),
            cirq.XX(bit, bit2)**sympy.Symbol('new'))

        self.assertEqual(correct_000, output[0][0][0])
        self.assertEqual(correct_001, output[0][0][1])
        self.assertEqual(correct_002, output[0][0][2])
        self.assertEqual(correct_003, output[0][0][3])

        self.assertEqual(correct_000, output[2][0][0])
        self.assertEqual(correct_001, output[2][0][1])
        self.assertEqual(correct_002, output[2][0][2])
        self.assertEqual(correct_003, output[2][0][3])

        correct_110 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('old'),
            cirq.Y(bit)**sympy.Symbol('beta'),
            cirq.Z(bit)**sympy.Symbol('beta'),
            cirq.XX(bit, bit2)**sympy.Symbol('alpha'))
        correct_111 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('beta'),
            cirq.Y(bit)**sympy.Symbol('old'),
            cirq.Z(bit)**sympy.Symbol('beta'),
            cirq.XX(bit, bit2)**sympy.Symbol('alpha'))
        correct_112 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('beta'),
            cirq.Y(bit)**sympy.Symbol('beta'),
            cirq.Z(bit)**sympy.Symbol('old'),
            cirq.XX(bit, bit2)**sympy.Symbol('alpha'))
        correct_113 = cirq.Circuit()

        self.assertEqual(correct_110, output[1][1][0])
        self.assertEqual(correct_111, output[1][1][1])
        self.assertEqual(correct_112, output[1][1][2])
        self.assertEqual(correct_113, output[1][1][3])

        correct_100 = cirq.Circuit(
            cirq.X(bit)**sympy.Symbol('beta'),
            cirq.Y(bit)**sympy.Symbol('beta'),
            cirq.Z(bit)**sympy.Symbol('beta'),
            cirq.XX(bit, bit2)**sympy.Symbol('new'))
        correct_101 = cirq.Circuit()
        correct_102 = cirq.Circuit()
        correct_103 = cirq.Circuit()

        self.assertEqual(correct_100, output[1][0][0])
        self.assertEqual(correct_101, output[1][0][1])
        self.assertEqual(correct_102, output[1][0][2])
        self.assertEqual(correct_103, output[1][0][3])

        correct_220 = cirq.Circuit()
        correct_221 = cirq.Circuit()
        correct_222 = cirq.Circuit()
        correct_223 = cirq.Circuit()

        self.assertEqual(correct_220, output[2][2][0])
        self.assertEqual(correct_221, output[2][2][1])
        self.assertEqual(correct_222, output[2][2][2])
        self.assertEqual(correct_223, output[2][2][3])

        correct = cirq.Circuit()
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    if i != j and (not (i == 2 and j == 0)) \
                        and (not (i == 1 and j == 0)):
                        self.assertEqual(correct, output[i][j][k])


class PSWeightsFromSymbolTest(tf.test.TestCase):
    """Tests tfq_ps_weights_from_symbols."""

    def test_simple(self):
        """Ensure that weight extraction works."""
        bit = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(cirq.X(bit)**(sympy.Symbol('alpha') * 2))
        inputs = util.convert_to_tensor([circuit])
        symbols = tf.convert_to_tensor(['alpha'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        self.assertAllClose(res, np.array([[[2.0]]]))

    def test_empty(self):
        """Test empty circuit. and symbol free circuit. does nothing."""
        bit = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(cirq.X(bit))
        circuit2 = cirq.Circuit()
        inputs = util.convert_to_tensor([circuit, circuit2])
        symbols = tf.convert_to_tensor(['alpha'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        self.assertAllClose(res, np.array([[[]], [[]]]))

    def test_rotation_gates(self):
        """Test that rotation gates work."""
        bit = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(cirq.rx(sympy.Symbol('alpha') * 5.0)(bit))
        inputs = util.convert_to_tensor([circuit])
        symbols = tf.convert_to_tensor(['alpha'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        self.assertAllClose(res, np.array([[[5.0 / np.pi]]]))

    def test_error(self):
        """Ensure if a symbol can't be found the op errors."""
        bit = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(cirq.X(bit)**(sympy.Symbol('delta') * 2))
        inputs = util.convert_to_tensor([circuit])
        symbols = tf.convert_to_tensor(['alpha', 'delta'])
        tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        symbols = tf.convert_to_tensor(['alpha'])
        with self.assertRaisesRegex(Exception, expected_regex='sympy.Symbol'):
            tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)

        symbols = tf.convert_to_tensor([['delta']])
        with self.assertRaisesRegex(Exception,
                                    expected_regex='rank 1. Got rank 2.'):
            tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)

        inputs = tf.convert_to_tensor(['junk'])
        symbols = tf.convert_to_tensor(['delta'])
        with self.assertRaisesRegex(Exception,
                                    expected_regex='Unparseable proto:'):
            tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)

        inputs = util.convert_to_tensor([[circuit]])
        with self.assertRaisesRegex(Exception,
                                    expected_regex='rank 1. Got rank 2.'):
            tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)

    def test_missing_required_args(self):
        """Ensure missing required operation args raise InvalidArgumentError."""
        bit = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(cirq.X(bit)**(sympy.Symbol('delta') * 2))
        symbols = tf.convert_to_tensor(['delta'])
        for key in ('exponent', 'exponent_scalar'):
            proto = serializer.serialize_circuit(circuit)
            del proto.circuit.moments[0].operations[0].args[key]
            with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                        f'Could not find arg: {key} in op'):
                tfq_ps_util_ops.tfq_ps_weights_from_symbols(
                    tf.constant([proto.SerializeToString()]), symbols)

    def test_many_values(self):
        """Ensure that padding with few symbols and many values works."""
        bit = cirq.LineQubit(1)
        circuits = [
            cirq.Circuit(
                cirq.X(bit)**(sympy.Symbol('alpha') * 2.0),
                cirq.Y(bit)**(sympy.Symbol('alpha') * 3.0),
                cirq.Z(bit)**(sympy.Symbol('alpha')),
                cirq.X(bit)**(sympy.Symbol('alpha') * 4.0)),
            cirq.Circuit(cirq.X(bit)**(sympy.Symbol('alpha') * 9.0)),
            cirq.Circuit(cirq.X(bit)**sympy.Symbol('beta'))
        ]
        inputs = util.convert_to_tensor(circuits)
        symbols = tf.convert_to_tensor(['alpha', 'beta'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        self.assertAllClose(
            res,
            np.array([[[2.0, 3.0, 1.0, 4.0], [0.0, 0.0, 0.0, 0.0]],
                      [[9.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                      [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]))

    def test_many_symbols(self):
        """Ensure that padding with few values and many symbols works."""
        bit = cirq.GridQubit(0, 0)
        circuits = [
            cirq.Circuit(cirq.X(bit)**(sympy.Symbol('alpha') * 2.0)),
            cirq.Circuit(cirq.X(bit)**(sympy.Symbol('beta') * 6)),
            cirq.Circuit(cirq.X(bit)**(sympy.Symbol('alpha') * 5.0)),
            cirq.Circuit(cirq.X(bit)**(sympy.Symbol('gamma') * 8)),
            cirq.Circuit(cirq.X(bit)**(sympy.Symbol('delta') * 9))
        ]
        inputs = util.convert_to_tensor(circuits)
        symbols = tf.convert_to_tensor(['alpha', 'beta', 'gamma', 'delta'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        self.assertAllClose(
            res,
            np.array([[[2.0], [0.0], [0.0], [0.0]], [[0.0], [6.0], [0.0],
                                                     [0.0]],
                      [[5.0], [0.0], [0.0], [0.0]], [[0.0], [0.0], [8.0],
                                                     [0.0]],
                      [[0.0], [0.0], [0.0], [9.0]]]))

    def test_out_of_order(self):
        """Test that discovery order of symbols in circuits doesn't matter."""
        bit = cirq.GridQubit(0, 0)
        circuit = cirq.Circuit(
            cirq.X(bit)**(sympy.Symbol('alpha') * 2),
            cirq.Y(bit)**(sympy.Symbol('beta') * 3))
        inputs = util.convert_to_tensor([circuit])
        symbols = tf.convert_to_tensor(['alpha', 'beta'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        self.assertAllClose(res, np.array([[[2.0], [3.0]]]))
        symbols = tf.convert_to_tensor(['beta', 'alpha'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        self.assertAllClose(res, np.array([[[3.0], [2.0]]]))

    def test_padding(self):
        """Ensure that the padding is correct in a complex example."""
        bit = cirq.GridQubit(0, 0)
        circuits = [
            cirq.Circuit(
                cirq.X(bit)**(sympy.Symbol('alpha') * 2.0),
                cirq.Y(bit)**(sympy.Symbol('alpha') * 3.0),
                cirq.Z(bit)**(sympy.Symbol('beta') * 4.0),
            ),
            cirq.Circuit(
                cirq.X(bit)**(sympy.Symbol('alpha') * 2.0),
                cirq.Y(bit)**(sympy.Symbol('beta') * 3.0),
                cirq.Z(bit)**(sympy.Symbol('beta') * 4.0),
            ),
            cirq.Circuit(
                cirq.X(bit)**(sympy.Symbol('alpha') * 2.0),
                cirq.Y(bit)**(sympy.Symbol('beta') * 3.0),
                cirq.Z(bit)**(sympy.Symbol('gamma') * 4.0),
            )
        ]
        inputs = util.convert_to_tensor(circuits)
        symbols = tf.convert_to_tensor(['alpha', 'beta', 'gamma'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        self.assertAllClose(
            res,
            np.array([[[2.0, 3.0], [4.0, 0.0], [0.0, 0.0]],
                      [[2.0, 0.0], [3.0, 4.0], [0.0, 0.0]],
                      [[2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]]))

    def test_padding_with_non_parameterized_gates(self):
        """Ensure that the padding is correct in a complex example."""
        bit = cirq.GridQubit(0, 0)
        circuits = [
            cirq.Circuit(
                cirq.X(bit)**(sympy.Symbol('alpha') * 2.0),
                cirq.Y(bit)**3.0,
                cirq.Z(bit)**(sympy.Symbol('beta') * 4.0),
            ),
            cirq.Circuit(
                cirq.X(bit)**(sympy.Symbol('alpha') * 2.0),
                cirq.Y(bit)**(sympy.Symbol('beta') * 3.0),
                cirq.Z(bit)**4.0,
            ),
            cirq.Circuit(
                cirq.X(bit)**2.0,
                cirq.Y(bit)**(sympy.Symbol('beta') * 3.0),
                cirq.Z(bit)**(sympy.Symbol('gamma') * 4.0),
            )
        ]
        inputs = util.convert_to_tensor(circuits)
        symbols = tf.convert_to_tensor(['alpha', 'beta', 'gamma'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        self.assertAllClose(
            res,
            np.array([[[2.0], [4.0], [0.0]], [[2.0], [3.0], [0.0]],
                      [[0.0], [3.0], [4.0]]]))

    def test_ignorance(self):
        """Test ignorance of ISP, PXP, FSIM gates."""
        circuit_batch = _complex_test_circuit()
        inputs = util.convert_to_tensor(circuit_batch)
        symbols = tf.convert_to_tensor(['r', 't'])
        res = tfq_ps_util_ops.tfq_ps_weights_from_symbols(inputs, symbols)
        # Because there are no weights to be gathered, the last dimension = 0
        self.assertAllClose(tf.shape(res), [len(circuit_batch), 2, 0])


def _make_program_proto(gate_id, num_qubits, is_symbolic=True):
    """Creates serialized Program proto with specified gate and qubit arity."""
    prog = util.program_pb2.Program()
    prog.language.gate_set = 'tfq_gate_set'
    prog.circuit.scheduling_strategy = (
        util.program_pb2.Circuit.MOMENT_BY_MOMENT)
    moment = prog.circuit.moments.add()
    op = moment.operations.add()
    op.gate.id = gate_id
    for i in range(num_qubits):
        op.qubits.add().id = f'0_{i}'

    if gate_id in ('PXP', 'PISP'):
        if is_symbolic:
            op.args['exponent'].symbol = 'alpha'
            op.args['phase_exponent'].symbol = 'beta'
        else:
            op.args['exponent'].arg_value.float_value = 0.5
            op.args['phase_exponent'].arg_value.float_value = 0.25
        op.args['exponent_scalar'].arg_value.float_value = 1.0
        op.args['phase_exponent_scalar'].arg_value.float_value = 1.0
    elif gate_id == 'ISP':
        if is_symbolic:
            op.args['exponent'].symbol = 'alpha'
        else:
            op.args['exponent'].arg_value.float_value = 0.5
        op.args['exponent_scalar'].arg_value.float_value = 1.0
    elif gate_id == 'FSIM':
        if is_symbolic:
            op.args['theta'].symbol = 'alpha'
            op.args['phi'].symbol = 'beta'
        else:
            op.args['theta'].arg_value.float_value = 0.5
            op.args['phi'].arg_value.float_value = 0.25
        op.args['theta_scalar'].arg_value.float_value = 1.0
        op.args['phi_scalar'].arg_value.float_value = 1.0

    op.args['control_qubits'].arg_value.string_value = ''
    op.args['control_values'].arg_value.string_value = ''
    return prog.SerializeToString()


class PsDecomposeQubitArityTest(tf.test.TestCase):
    """Tests arity validation and qubit mapping in tfq_ps_decompose."""

    def test_pxp_invalid_arity(self):
        """Verifies PXP gate arity validation on 0 and 2 qubits."""
        for num_qubits in (0, 2):
            for is_symbolic in (True, False):
                raw_program = _make_program_proto('PXP', num_qubits,
                                                  is_symbolic)
                inputs = tf.constant([raw_program], dtype=tf.string)
                pattern = (f'Operation PXP expects 1 qubit\\(s\\) '
                           f'but got {num_qubits}\\.')
                with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                            pattern):
                    tfq_ps_util_ops.tfq_ps_decompose(inputs)

    def test_two_qubit_gates_invalid_arity(self):
        """Verifies arity validation on PISP, ISP, and FSIM gates."""
        for gate_id in ('PISP', 'ISP', 'FSIM'):
            for num_qubits in (0, 1, 3):
                for is_symbolic in (True, False):
                    raw_program = _make_program_proto(gate_id, num_qubits,
                                                      is_symbolic)
                    inputs = tf.constant([raw_program], dtype=tf.string)
                    pattern = (f'Operation {gate_id} expects 2 qubit\\(s\\) '
                               f'but got {num_qubits}\\.')
                    with self.assertRaisesRegex(tf.errors.InvalidArgumentError,
                                                pattern):
                        tfq_ps_util_ops.tfq_ps_decompose(inputs)

    def test_batch_concurrent_parse_status_propagation(self):
        """Verifies status propagation in concurrent multi-element batches."""
        batch = []
        for i in range(64):
            if i % 8 == 3:
                batch.append(_make_program_proto('PISP', 0, is_symbolic=True))
            elif i % 8 == 7:
                batch.append(_make_program_proto('PXP', 0, is_symbolic=True))
            elif i % 2 == 0:
                batch.append(_make_program_proto('PISP', 2, is_symbolic=True))
            else:
                batch.append(_make_program_proto('PXP', 1, is_symbolic=True))

        inputs = tf.constant(batch, dtype=tf.string)
        with self.assertRaisesRegex(
                tf.errors.InvalidArgumentError,
                r'Operation (PISP|PXP) expects (1|2) qubit\(s\) but got 0\.'):
            tfq_ps_util_ops.tfq_ps_decompose(inputs)

    def test_pisp_positive_decomposition_qubit_mapping(self):
        """Verifies decomposed PISP circuits map control and target qubits."""
        q0 = cirq.GridQubit(0, 0)
        q1 = cirq.GridQubit(0, 1)
        alpha = sympy.Symbol('alpha')
        beta = sympy.Symbol('beta')
        circuit = cirq.Circuit(
            cirq.PhasedISwapPowGate(phase_exponent=beta,
                                    exponent=alpha).on(q0, q1))
        inputs = util.convert_to_tensor([circuit])
        outputs = tfq_ps_util_ops.tfq_ps_decompose(inputs)
        decomposed_programs = util.from_tensor(outputs)
        self.assertLen(decomposed_programs, 1)
        decomposed_circuit = decomposed_programs[0]

        self.assertLen(decomposed_circuit.moments, 6)
        self.assertEqual(decomposed_circuit.moments[0].operations[0].qubits,
                         (q0,))
        self.assertEqual(decomposed_circuit.moments[1].operations[0].qubits,
                         (q1,))
        self.assertEqual(decomposed_circuit.moments[2].operations[0].qubits,
                         (q0, q1))
        self.assertEqual(decomposed_circuit.moments[3].operations[0].qubits,
                         (q0, q1))
        self.assertEqual(decomposed_circuit.moments[4].operations[0].qubits,
                         (q0,))
        self.assertEqual(decomposed_circuit.moments[5].operations[0].qubits,
                         (q1,))

        resolver = {'alpha': 0.35, 'beta': 0.72}
        self.assertAllClose(
            cirq.unitary(cirq.resolve_parameters(circuit, resolver)),
            cirq.unitary(cirq.resolve_parameters(decomposed_circuit, resolver)),
            atol=1e-5)


if __name__ == "__main__":
    tf.test.main()
