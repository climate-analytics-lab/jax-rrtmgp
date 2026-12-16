# Copyright 2024 The swirl_jatmos Authors.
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

"""Utility library for solving the radiative transfer equation (RTE)."""

import inspect
from typing import Any, Callable, TypeAlias

import jax
import jax.numpy as jnp
from rrtmgp import backend

Array: TypeAlias = jax.Array


def recurrent_op_1d(
    f: Callable[[Any], tuple[Array, Array]],
    init: Array,
    inputs: dict[str, Array],
    forward: bool = True,
) -> tuple[Array, Array]:
  """Compute sequence of recurrent operations for 1D array inputs.

  This version work on a 1D array and is written to have a similar style as
  _local_recurrent_op().  It uses a for loop, not scan.  However, it returns
  both the carry state and the accumulated output, even though these are equal
  here, in order to match the style of jax.lax.scan().  If this is slow, we can
  change it to only return the output.

  Currently not allowing length to be an optional input; could add that.

  Args:
    f: The recurrent operation to apply.
    init: The initial state of the recurrent operation.
    inputs: A dictionary of inputs to the recurrent operation.
    forward: Whether to run the recurrent operation in the forward direction.

  Returns:
    A tuple of the final carry state and the accumulated output.
  """
  for v in inputs:
    break
  n = len(inputs[v])  # pylint: disable=undefined-loop-variable, disable=unused-variable

  output = jnp.zeros(n)
  carry = init
  for i in range(n):
    slice_idx = i if forward else -i - 1
    plane_args = {k: v[slice_idx] for k, v in inputs.items()}

    arg_list = [
        plane_args[k]
        for j, k in enumerate(inspect.getfullargspec(f).args)
        if j != 0  # Assuming the first argument is the carry state.
    ]
    carry, next_layer = f(carry, *arg_list)

    if forward:
      i_set = i
    else:
      i_set = -i - 1
    output = output.at[i_set].set(next_layer)

  return carry, output


def recurrent_op_1d_scan(
    f: Callable[[Any], tuple[Array, Array]],
    init: Array,
    inputs: dict[str, Array],
    forward: bool = True,
) -> tuple[Array, Array]:
  """Compute sequence of recurrent operations for 1D array inputs using scan.

  Note: jax.lax.scan() may be inefficient on GPUs, because each iteration must
  launch a new kernel. May want to use the version with for loops on GPU.

  Args:
    f: The recurrent operation to apply.
    init: The initial state of the recurrent operation.
    inputs: A dictionary of inputs to the recurrent operation.
    forward: Whether to run the recurrent operation in the forward direction.

  Returns:
    A tuple of the final carry state and the accumulated output.
  """

  # `scan()` requires a single inputs argument, so use a wrapped version of `f`
  # that assumes the 2nd argument is a dictionary, and unpacks it and sends it
  # on to `f`.
  def wrapped_f_for_scan(
      carry: Any, inputs: dict[str, Array]
  ) -> tuple[Array, Array]:
    return f(carry, **inputs)

  return jax.lax.scan(wrapped_f_for_scan, init, inputs, reverse=not forward)


def recurrent_op(
    f: Callable[..., tuple[Array, Array]],
    init: Array,
    inputs: dict[str, Array],
    forward: bool = True,
    fence_chain: bool = False,
) -> tuple[Array, Array]:
  """Compute sequence of recurrent operations.

  This version work on 3D arrays over the last dimension, and is written to have
  a similar style as _local_recurrent_op().  It uses a for loop, not scan.

  Currently not allowing length to be an optional input; could add that.

  For this and the scan() version below, as an alternate implementation, it may
  also be possible to simply vmap over the 1D versions of the recurrent_op
  functions.

  Args:
    f: The recurrent operation to apply.
    init: The initial state of the recurrent operation.
    inputs: A dictionary of inputs to the recurrent operation.
    forward: Whether to run the recurrent operation in the forward direction.
    fence_chain: If True, return `(carry, output)` through an
      `optimization_barrier` straight after the level loop. `output` is built as
      a chain of `nz` dynamic-update-slices, which XLA executes in place only
      while that chain is the root of its fusion. Anything fused onto it (the
      zero-pad and boundary `.at[].set` of `recurrent_op_with_halos`, say) makes
      the chain's consumer the root instead, and the chain is then re-evaluated
      per output element. The barrier keeps the chain a fusion of its own.
      No value changes. It is off by default because the placement is
      solver- and mode-dependent: the no-scattering longwave solver needs this
      inner fence while the gas optics is inside the g-point loop (measured on
      an A100, 3138 -> 502 ms per radiation call) and loses from it once the
      gas optics is hoisted (163.5 -> 210 ms), whereas for the two-stream
      solvers it costs time (350 -> 561 ms per call) and only the barrier at the
      end of `recurrent_op_with_halos` helps.

  Returns:
    A tuple of the final carry state and the accumulated output.
  """
  for v in inputs:
    break
  shape = inputs[v].shape  # pylint: disable=undefined-loop-variable, pylint: disable=undefined-variable
  assert len(shape) == 3
  nz = shape[2]
  if jax.default_backend() == 'mps':
    arg_names = [
        k for j, k in enumerate(inspect.getfullargspec(f).args) if j != 0
    ]
    layers = [None] * nz
    carry = init
    for i in range(nz):
      slice_idx = i if forward else nz - 1 - i
      arg_list = [inputs[k][:, :, slice_idx] for k in arg_names]
      carry, next_layer = f(carry, *arg_list)
      layers[slice_idx] = next_layer
    output = jnp.stack(layers, axis=-1)
    if fence_chain:
      return jax.lax.optimization_barrier((carry, output))
    return carry, output
  output = jnp.zeros_like(inputs[v])  # pylint: disable=undefined-loop-variable, pylint: disable=undefined-variable
  carry = init
  for i in range(nz):
    # prev_idx = i - 1
    slice_idx = i if forward else -i - 1
    plane_args = {k: v[:, :, slice_idx] for k, v in inputs.items()}
    # prev_slice_idx = prev_idx if forward else -prev_idx - 1

    arg_list = [
        plane_args[k]
        for j, k in enumerate(inspect.getfullargspec(f).args)
        if j != 0
    ]
    carry, next_layer = f(carry, *arg_list)

    if forward:
      i_set = i
    else:
      i_set = -i - 1
    output = output.at[:, :, i_set].set(next_layer)

  if fence_chain:
    return jax.lax.optimization_barrier((carry, output))
  return carry, output


def recurrent_op_scan(
    f: Callable[..., tuple[Array, Array]],
    init: Array,
    inputs: dict[str, Array],
    forward: bool = True,
) -> tuple[Array, Array]:
  """Compute sequence of recurrent operations for 3D array inputs using scan.

  Scan over the last dimension (internally transform to first dimension).

  Note: jax.lax.scan() may be inefficient on GPUs, because each iteration must
  launch a new kernel. May want to use the version with for loops on GPU.

  Args:
    f: The recurrent operation to apply.
    init: The initial state of the recurrent operation.
    inputs: A dictionary of inputs to the recurrent operation.
    forward: Whether to run the recurrent operation in the forward direction.

  Returns:
    A tuple of the final carry state and the accumulated output.
  """
  # Transpose axes because scan() always scans over the first dimension, whereas
  # we want to scan over the last dimension.

  def wrapped_f_for_scan(carry, inputs):
    return f(carry, **inputs)

  # Move last axis (z) to first before going into the scan. so that inputs are
  # (nz, nx, ny) instead of (nx, ny, nz).
  inputs = {k: jnp.moveaxis(v, -1, 0) for k, v in inputs.items()}

  carry, output = jax.lax.scan(
      wrapped_f_for_scan, init, inputs, reverse=not forward
  )

  # carry is (nx, ny); output is (nz, nx, ny).
  # Move first axis (z) to last after coming out of the scan so that the
  # output field has the desired shape (nx, ny, nz).
  output = jnp.moveaxis(output, 0, -1)

  return carry, output


def recurrent_op_with_halos(
    f: Callable[..., tuple[Array, Array]],
    init: Array,
    inputs: dict[str, Array],
    forward: bool = True,
    use_scan: bool = False,
    fence_chain: bool = False,
) -> tuple[Array, Array]:
  """Compute sequence of recurrent operations, accounting for halos in z.

  The result is returned through an `optimization_barrier` (see the end of the
  function), except with the TPU kernels and `use_scan`, where the scan is a
  loop of its own and there is no update chain to keep out of its consumers.
  `fence_chain` additionally fences the unrolled chain inside `recurrent_op`
  before the halo pad is applied; see `recurrent_op` for why and for when it
  pays. It has no effect with `use_scan`.

  Args:
    f: The recurrent operation to apply.
    init: The initial state, also written into the halo face that starts the
      recurrence.
    inputs: A dictionary of inputs, with a one-layer halo on each z end.
    forward: Whether to run the recurrent operation in the forward direction.
    use_scan: Use `jax.lax.scan` instead of the unrolled loop.
    fence_chain: Fence the unrolled chain inside `recurrent_op`.

  Returns:
    A tuple of the final carry state and the output, padded back to the input's
    z extent.
  """
  halo_width = 1  # Assumed and hardcoded.

  # Step 1. Remove halos in z dimension.
  inputs = {k: v[:, :, halo_width:-halo_width] for k, v in inputs.items()}

  # Step 2. Run recurrent operation.
  if use_scan:
    carry, output = recurrent_op_scan(f, init, inputs, forward)
  else:
    carry, output = recurrent_op(f, init, inputs, forward, fence_chain)

  if backend.use_tpu_kernels() or jax.default_backend() == 'mps':
    # Restore halo layers via concatenation rather than `.at[...].set(...)`,
    # which lowers to scatters (serial on a TPU), in every layout and under
    # `vmap`. On CPU/GPU the indexed update is kept: there it is part of the
    # in-place update chain the barrier below is about.
    zeros_halo = jnp.zeros_like(init)[..., jnp.newaxis]
    init_halo = init[..., jnp.newaxis]
    if forward:
      output = jnp.concatenate([init_halo, output, zeros_halo], axis=-1)
    else:
      output = jnp.concatenate([zeros_halo, output, init_halo], axis=-1)
    if use_scan:
      return carry, output
    return jax.lax.optimization_barrier((carry, output))

  # Step 3. Pad result with halo layers that were removed so the output shape
  # matches the input shape. The values in the halos are set to be zero.
  output = jnp.pad(
      output,
      ((0, 0), (0, 0), (halo_width, halo_width)),
      mode='constant',
      constant_values=0.0,
  )

  # Step 4. For the face that initiates the recurrence, set the halo layer to be
  # the initial value.
  if forward:
    output = output.at[:, :, 0].set(init)
  else:
    output = output.at[:, :, -1].set(init)

  # Keep the recurrence a fusion of its own. The unrolled form builds `output`
  # as a chain of dynamic-update-slices, which XLA runs in place only while the
  # chain's result is the fusion root; fused into a consumer (the spectral-sum
  # `add`, or the next recurrence reading `output[:, :, 1]`) the chain is
  # re-evaluated per output element and its cost grows with its depth. The
  # barrier makes the result opaque to fusion without changing any value.
  return jax.lax.optimization_barrier((carry, output))


def scan_levels(
    f: Callable[[Any, Any], tuple[Any, Any]],
    init: Any,
    xs: Any,
    *,
    reverse: bool = False,
    vacuum: Any = None,
    block: int = 8,
) -> tuple[Any, Any]:
  """`jax.lax.scan` of a vertical recurrence over column-minor arrays.

  The column-minor counterpart of `recurrent_op_with_halos`: every leaf of
  `xs` has the levels on its leading axis (and no halo), and the recurrence
  runs over them from the first level up (`reverse=False`) or from the last
  level down.

  With the TPU kernels (`rrtmgp.backend`) and a `vacuum` given, the scan takes
  `block` levels per step, unrolled inside the step body, which amortises the
  per-step cost of a TPU loop over that many levels. The levels are padded to a
  multiple of `block` past the last one with `vacuum`: per-leaf values of `xs`
  for which `f` is the identity on its carry (a transparent, non-emitting,
  non-reflecting layer). Whichever way the scan runs, the padding then leaves
  the carry through the real levels unchanged, and its outputs are dropped.

  Args:
    f: `(carry, x) -> (carry, y)`, the recurrence at one level.
    init: The initial carry.
    xs: Pytree of `(n_levels, ...)` arrays.
    reverse: Run from the last level to the first.
    vacuum: Pytree like `xs` of scalars that make `f` an identity on the
      carry, or `None` to always scan a level per step.
    block: Levels per scan step on the TPU.

  Returns:
    The final carry and the stacked per-level outputs, as `jax.lax.scan`.
  """
  n = jax.tree.leaves(xs)[0].shape[0]
  if (
      not backend.use_tpu_kernels()
      or vacuum is None
      or block <= 1
      or n < 2 * block
  ):
    return jax.lax.scan(f, init, xs, reverse=reverse)

  pad = (-n) % block
  if pad:
    xs = jax.tree.map(
        lambda a, v: jnp.pad(
            a,
            ((0, pad),) + ((0, 0),) * (a.ndim - 1),
            constant_values=jnp.asarray(v, dtype=a.dtype),
        ),
        xs,
        vacuum,
    )
  n_padded = n + pad
  xs = jax.tree.map(
      lambda a: a.reshape(n_padded // block, block, *a.shape[1:]), xs
  )
  order = range(block - 1, -1, -1) if reverse else range(block)

  def step(carry, x_block):
    ys = [None] * block
    for k in order:
      carry, ys[k] = f(carry, jax.tree.map(lambda a, k=k: a[k], x_block))
    return carry, jax.tree.map(lambda *y: jnp.stack(y, axis=0), *ys)

  carry, ys = jax.lax.scan(step, init, xs, reverse=reverse)
  ys = jax.tree.map(lambda a: a.reshape(n_padded, *a.shape[2:])[:n], ys)
  return carry, ys
