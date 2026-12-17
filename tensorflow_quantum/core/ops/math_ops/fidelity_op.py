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
"""Module for tfq.math.fidelity op."""
import tensorflow as tf
from tensorflow_quantum.core.ops.math_ops import inner_product_op


def _static_num_params(symbol_names, symbol_values):
    """Returns the number of symbols if known at trace time, else None."""
    if symbol_values.shape.rank == 2 and symbol_values.shape[1] is not None:
        return symbol_values.shape[1]
    if symbol_names.shape.rank == 1:
        return symbol_names.shape[0]
    return None


def _fidelity_grad_nonempty(programs, symbol_names, symbol_values,
                            other_programs, ip, dy):
    """Returns d(sum(dy * |ip|^2))/d(symbol_values) for n_params > 0."""
    # For z = ip = u + i*v and g = dz/dtheta = a + i*b,
    # d(|z|^2)/dtheta = 2 * Re(conj(z) * g) = 2 * (u*a + v*b).
    # Cast before converting to a dense Tensor so IndexedSlices values are cast
    # to float32 and densified once instead of once per real/imag weight.
    f32_dy = tf.convert_to_tensor(tf.cast(dy, tf.float32))
    if ip.shape.rank == 2 and ip.shape[1] == 1:
        # With one target circuit per batch item, there is no sum over j, so
        # one C++ gradient call suffices. Broadcast scalar or unit-axis dy to
        # match the elementwise multiplication path.
        if not (f32_dy.shape.is_fully_defined() and f32_dy.shape == ip.shape):
            f32_dy = tf.broadcast_to(f32_dy, tf.shape(ip))
        ip_grad = inner_product_op.MATH_OP_MODULE.tfq_inner_product_grad(
            programs, symbol_names, symbol_values, other_programs, f32_dy)
        grad = (tf.math.real(ip) * tf.math.real(ip_grad) +
                tf.math.imag(ip) * tf.math.imag(ip_grad))
    else:
        # TfqInnerProductGrad only accepts real float32 weights, so
        # backpropagate the real and imaginary weights separately.
        real_grad = inner_product_op.MATH_OP_MODULE.tfq_inner_product_grad(
            programs, symbol_names, symbol_values, other_programs,
            f32_dy * tf.math.real(ip))
        imag_grad = inner_product_op.MATH_OP_MODULE.tfq_inner_product_grad(
            programs, symbol_names, symbol_values, other_programs,
            f32_dy * tf.math.imag(ip))
        grad = tf.math.real(real_grad) + tf.math.imag(imag_grad)
    # TfqInnerProductGrad has no registered gradient, so stop gradients here to
    # keep nested tapes consistent across static and dynamic shapes (returning
    # None) and prevent cond_v2 from tracing _IfGrad under persistent tapes.
    return tf.stop_gradient(2.0 * grad)


def _fidelity_grad(programs, symbol_names, symbol_values, other_programs, ip,
                   dy):
    """Computes the fidelity VJP, handling zero-size inputs."""
    n_params = _static_num_params(symbol_names, symbol_values)
    has_empty_ip = (ip.shape.rank == 2 and
                    (ip.shape[0] == 0 or ip.shape[1] == 0))
    if n_params == 0 or has_empty_ip:
        return tf.zeros_like(symbol_values, dtype=tf.float32)

    def _compute_nonempty():
        return _fidelity_grad_nonempty(programs, symbol_names, symbol_values,
                                       other_programs, ip, dy)

    if n_params is not None:
        result = _compute_nonempty()
    else:
        # TfqInnerProductGrad rejects n_params == 0, so dispatch at run time.
        is_empty = tf.equal(tf.size(symbol_names), 0)
        result = tf.cond(is_empty,
                         lambda: tf.zeros_like(symbol_values, dtype=tf.float32),
                         _compute_nonempty)
    # Refine static shape because TfqInnerProductGrad leaves dim 1 unknown.
    result.set_shape(symbol_values.shape)
    return result


@tf.custom_gradient
def _fidelity_f32(programs, symbol_names, symbol_values, other_programs):
    """Differentiable fidelity helper operating on float32 symbol values."""
    # Stop gradients on the raw forward op so persistent tapes and @tf.function
    # tracing do not attempt to differentiate through TfqInnerProduct directly.
    ip = tf.stop_gradient(
        inner_product_op.MATH_OP_MODULE.tfq_inner_product(
            programs, symbol_names, symbol_values, other_programs))

    def grad(dy):
        return [
            None, None,
            _fidelity_grad(programs, symbol_names, symbol_values,
                           other_programs, ip, dy), None
        ]

    return tf.math.abs(ip)**2, grad


def fidelity(programs, symbol_names, symbol_values, other_programs):
    r"""Calculate the fidelity between circuits.

    Compute (potentially many) fidelities between the given circuits and
    the symbol free comparison circuits.

    Calculates out[i][j] as:
    $$
    |\langle \psi_{\text{programs[i]}}(\text{symbol_values[i]}) \mid
    \psi_{\text{other_programs[j]}} \rangle|^2
    $$


    >>> symbols = sympy.symbols('alpha beta')
    >>> qubits = cirq.GridQubit.rect(1, 2)
    >>> reference_circuits = [
    ...     cirq.Circuit((cirq.H**symbols[0]).on_each(qubits)),
    ...     cirq.Circuit(
    ...         cirq.X(qubits[0]) ** symbols[0],
    ...         cirq.Y(qubits[1]) ** symbols[1])
    ... ]
    >>> other_circuits = [
    ...     cirq.Circuit(cirq.X.on_each(qubits)),
    ...     cirq.Circuit((cirq.Y**0.125).on_each(qubits)),
    ...     cirq.Circuit((cirq.X**0.5).on_each(qubits))
    ... ]
    >>> reference_tensor = tfq.convert_to_tensor(reference_circuits)
    >>> symbol_tensor = tf.convert_to_tensor([s.name for s in symbols])
    >>> values_tensor = tf.convert_to_tensor(np.arange(4).reshape(2, 2))
    >>> other_tensor = tfq.convert_to_tensor([other_circuits, other_circuits])
    >>> fid = tfq.math.fidelity(reference_tensor, symbol_tensor,
    ...                             values_tensor, other_tensor)
    >>> fid
    tf.Tensor(
        [[ 0., 0.925, 0.25],
         [ 0., 0.036, 0.25]],shape=(2, 3), dtype=float32)



    Note: `other_programs` must not contain any free symbols. These can
        be resolved beforehand with `tfq.resolve_parameters`.

    Note: Only first-order gradients with respect to `symbol_values` are
        supported; higher-order gradients return `None`.

    Args:
        programs: `tf.Tensor` of strings with shape [batch_size] containing
            the string representations of the circuits
        symbol_names: `tf.Tensor` of strings with shape [n_params], which
            is used to specify the order in which the values in
            `symbol_values` should be placed inside of the circuits in
            `programs`.
        symbol_values: `tf.Tensor` of real numbers with shape
            [batch_size, n_params] specifying parameter values to resolve
            into the circuits specified by programs, following the ordering
            dictated by `symbol_names`.
        other_programs: `tf.Tensor` of strings with shape [batch_size, n_others]
            containing the string representations of the circuits with which to
            compute the overlap on `programs` with. Must not contain any free
            symbols.
    Returns:
        `tf.Tensor` with shape [batch_size, n_others] where `out[i][j]` is equal
            to the fidelity of `programs[i]` with `symbol_values[i]`
            resolved in and `other_programs[i][j]`.
    """
    programs = tf.convert_to_tensor(programs, dtype=tf.string)
    symbol_names = tf.convert_to_tensor(symbol_names, dtype=tf.string)
    # Read variables once so the custom gradient sees a forward-time snapshot.
    f32_vals = tf.cast(tf.convert_to_tensor(symbol_values), tf.float32)
    other_programs = tf.convert_to_tensor(other_programs, dtype=tf.string)
    return _fidelity_f32(programs, symbol_names, f32_vals, other_programs)
