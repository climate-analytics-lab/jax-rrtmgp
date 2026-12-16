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

"""Utility library for common operations on the RRTMGP tables."""

import collections
from collections.abc import Iterator, Sequence
import contextlib
import dataclasses
import inspect
import math
import os
import string
from typing import Callable, TypeAlias

import jax
import jax.numpy as jnp
from rrtmgp import backend

Array: TypeAlias = jax.Array

# Backend for the gas-optics table lookups (`lookup_values`):
#   "gather" — direct advanced indexing (`vals[tuple(idx)]`). The default:
#              substantially faster on GPU/CPU, where the dense one-hot einsum
#              has to stream the whole table every call (see
#              climate-analytics-lab/jax-rrtmgp#6: ~2.8x faster radiation at GCM
#              resolution).
#   "matmul" — one-hot vectors + einsum. Avoids the gather op, which is slow on
#              TPU; uses the matrix-multiply unit instead. Select it via
#              $RRTMGP_LOOKUP_IMPL=matmul or `set_lookup_impl`.
# Unless a backend was chosen explicitly (either way), the TPU kernels (see
# `rrtmgp.backend`) contract the 1D tables -- cloud Mie curves and the Planck
# `totplnk` -- on the MXU in `interpolate`, whatever the default says.
_LOOKUP_IMPL = os.environ.get("RRTMGP_LOOKUP_IMPL", "gather")
if _LOOKUP_IMPL not in ("matmul", "gather"):
  _LOOKUP_IMPL = "gather"
_LOOKUP_IMPL_EXPLICIT = "RRTMGP_LOOKUP_IMPL" in os.environ


def set_lookup_impl(impl: str) -> None:
  """Select the table-lookup backend: 'matmul' or 'gather'.

  Must be set before the gas-optics functions are traced/compiled; changing it
  afterwards has no effect on already-compiled functions.
  """
  global _LOOKUP_IMPL, _LOOKUP_IMPL_EXPLICIT
  if impl not in ("matmul", "gather"):
    raise ValueError(f"impl must be 'matmul' or 'gather', got {impl!r}")
  _LOOKUP_IMPL = impl
  _LOOKUP_IMPL_EXPLICIT = True


def get_lookup_impl() -> str:
  """Return the active table-lookup backend ('matmul' or 'gather')."""
  return _LOOKUP_IMPL


@contextlib.contextmanager
def lookup_impl(impl: str) -> Iterator[None]:
  """`set_lookup_impl(impl)` inside the block; the prior selection after it.

  Restores whether the backend had been chosen explicitly as well as which one
  it was, so the block leaves the TPU 1D-table default (see `interpolate`) as
  it found it.

  Args:
    impl: The table-lookup backend to select inside the block.

  Yields:
    Nothing; the selection is active until the block exits.
  """
  global _LOOKUP_IMPL, _LOOKUP_IMPL_EXPLICIT
  prev = (_LOOKUP_IMPL, _LOOKUP_IMPL_EXPLICIT)
  try:
    set_lookup_impl(impl)
    yield
  finally:
    _LOOKUP_IMPL, _LOOKUP_IMPL_EXPLICIT = prev


@dataclasses.dataclass
class IndexAndWeight:
  """Wrapper for a pair of index tensor and associated interpolation weight."""

  # Index tensor.
  idx: Array
  # Interpolant weight tensor associated with index.
  weight: Array


@dataclasses.dataclass
class Interpolant:
  """Wrapper for a single dimension interpolant."""

  # Index and interpolation weight of floor reference value.
  interp_low: IndexAndWeight
  # Index and interpolation weight of upper endpoint of matching reference
  # interval.
  interp_high: IndexAndWeight


def exact_index(idx: Array, dtype) -> IndexAndWeight:
  """An axis of a lookup table that is indexed exactly, not interpolated.

  `interpolate` accepts one of these in place of an `Interpolant` for any axis
  where a single entry is selected rather than a value interpolated between
  two. It contributes a unit weight and no extra interpolation branches, so
  the axis costs nothing beyond carrying its index into the same lookup as the
  interpolated axes.

  This is what lets a table be indexed on a "which entry" axis whose index is
  itself an array -- one lookup over the whole batch instead of slicing the
  table once per entry.

  Args:
    idx: Index array for the axis. Broadcast against the other axes' indices.
    dtype: Floating dtype of the table, so the unit weight does not promote.

  Returns:
    An `IndexAndWeight` selecting `idx` with weight one.
  """
  return IndexAndWeight(idx, jnp.ones((), dtype=dtype))


def _einsum_expression_from_lookup_table(table: Array):
  """Return an einsum expression for performing matmul on a lookup table."""
  rank = table.ndim
  eq_idx = ''
  eq_tb = '...'
  for i in range(rank):
    dim_var = string.ascii_lowercase[i]
    eq_idx += f'...{dim_var},'
    eq_tb += f'{dim_var}'
  return eq_idx + eq_tb + '->...'


def lookup_values(vals: Array, idx_list: Sequence[Array]) -> Array:
  """Gather values from `vals` as specified by a list of index arrays.

  Args:
    vals: An array of coefficients to be gathered.
    idx_list: A list of length equal to the rank of `vals` containing arrays of
      indices, one for each axis of `vals` and in the same order.

  Returns:
    An array having the same shape as an element of `idx_list` where the indices
    have been replaced by the corresponding value from `vals`.
  """
  # On TPU the gather op is slow, so the one-hot + einsum formulation (which
  # runs on the matrix-multiply unit) is preferred. On GPU/CPU a direct gather
  # is substantially faster: the einsum streams the full table through the MXU
  # on every call, whereas the gather only reads the corners it needs. See
  # climate-analytics-lab/jax-rrtmgp#6. The backend defaults by platform.
  if _LOOKUP_IMPL == "gather":
    return lookup_values_direct_indexing(vals, idx_list)
  eq = _einsum_expression_from_lookup_table(vals)
  inputs = [
      jax.nn.one_hot(idx, vals.shape[i], dtype=vals.dtype)
      for i, idx in enumerate(idx_list)
  ]
  inputs.append(vals)
  return jnp.einsum(eq, *inputs)


def lookup_values_direct_indexing(vals, idx_list: Sequence[Array]) -> Array:
  """Gather values from `vals` as specified by a list of index arrays.

  This function implements the same lookup as `lookup_values` but does so via
  direct indexing into the array, rather than using a one-hot vector and
  matrix multiplication.  It serves as a reference implementation.

  Args:
    vals: An array of coefficients to be gathered.
    idx_list: A list of length equal to the rank of `vals` containing arrays of
      indices, one for each axis of `vals` and in the same order.

  Returns:
    An array having the same shape as an element of `idx_list` where the indices
    have been replaced by the corresponding value from `vals`.
  """
  if jax.default_backend() != 'mps' or len(idx_list) <= 1:
    return vals[tuple(idx_list)]
  dim0 = vals.shape[0]
  idx0 = jnp.asarray(idx_list[0], dtype=jnp.int32)
  flat_idx = jnp.where(idx0 < 0, idx0 + dim0, idx0)
  for axis, idx in enumerate(idx_list[1:], start=1):
    dim = vals.shape[axis]
    idx_i = jnp.asarray(idx, dtype=jnp.int32)
    idx_i = jnp.where(idx_i < 0, idx_i + dim, idx_i)
    flat_idx = flat_idx * dim + idx_i
  return vals.reshape(-1)[flat_idx]


def evaluate_weighted_lookup(
    coeffs: Array,
    weight_idx_list: Sequence[IndexAndWeight],
) -> Array:
  """Perform a lookup of coefficients and scales them with pointwise weights.

  Args:
    coeffs: The array of coefficients that will be gathered.
    weight_idx_list: A list of `IndexAndWeight`s containing a pair of index
      array and weight array for each axis of the `coeffs` array.

  Returns:
    An array of the same shape as an element of `weight_idx_list` containing
    the gathered coefficients scaled by the pointwise product of corresponding
    weights.
  """
  vals = lookup_values(coeffs, [idx.idx for idx in weight_idx_list])
  vals *= jax.tree.reduce(jnp.multiply, [idx.weight for idx in weight_idx_list])

  return vals


def _one_hot_weighted(
    weighted_idx: IndexAndWeight, vals: Array, axis: int
) -> Array:
  """Convert an instance of IndexAndWeight to a vector representation."""
  return weighted_idx.weight[..., jnp.newaxis] * jax.nn.one_hot(
      weighted_idx.idx, vals.shape[axis], dtype=vals.dtype
  )


def combine_linearly(
    vals: Array,
    weight_idx_list: Sequence[Interpolant | IndexAndWeight],
) -> Array:
  """Perform a linear combination on `vals` according to `weight_idx_list`.

  Used for the optimized matmul-based lookup.

  Args:
    vals: The array of coefficients that will be combined.
    weight_idx_list: A list of `IndexAndWeight`s containing a pair of index
      array and weight array for each axis of the `coeffs` array.

  Returns:
    An array of the same shape as an element of `weight_idx_list` containing
    the gathered coefficients scaled by the pointwise product of associated
    weights.
  """
  eq = _einsum_expression_from_lookup_table(vals)
  inputs = []
  for i, idx in enumerate(weight_idx_list):
    if isinstance(idx, IndexAndWeight):
      inputs.append(_one_hot_weighted(idx, vals, i))
    else:
      low_endpoint = _one_hot_weighted(idx.interp_low, vals, i)
      high_endpoint = _one_hot_weighted(idx.interp_high, vals, i)
      inputs.append(low_endpoint + high_endpoint)
  inputs.append(vals)
  return jnp.einsum(eq, *inputs)


def floor_idx(f: Array, reference_values: Array) -> Array:
  """Return the indices of the floor reference values.

  Note that the `reference_values` should consist of evenly spaced points. Each
  index returned corresponds to the highest index k such that
  reference_values[k] <= f.

  Args:
    f: The array whose values will be mapped to a floor reference value.
    reference_values: A 1D array of reference values.

  Returns:
    An `Array` of the same shape as `f` containing the indices of the floor
    reference values for the values of `f`. Each index corresponds to the
    highest index k such that reference_values[k] <= f.
  """
  delta = reference_values[1] - reference_values[0]
  size = reference_values.shape[0]
  truncated_div = jnp.floor_divide(f - reference_values[0], delta)
  truncated_div = truncated_div.astype(int)
  return jnp.clip(truncated_div, 0, size - 1)


EXTRAPOLATE = 'extrapolate'
CLAMP = 'clamp'


def floor_at_zero(x: Array) -> Array:
  """Floor an interpolated table value at zero.

  Every RRTMGP gas-optics table (absorption coefficients, Rayleigh
  coefficients, Planck fractions, the Planck source) is non-negative, and so is
  any interpolation of it with weights in [0, 1]. Linear extrapolation beyond a
  table edge is not bounded that way: extending the Planck source's end segment
  far enough below 160 K, for instance, crosses zero. RRTMGP itself never meets
  this, because its frontend rejects out-of-range temperatures and pressures
  (`check_values` in `mo_gas_optics_rrtmgp.F90`), and it says nothing about
  what the kernels should return if they were to see one. A jitted library
  cannot raise, so the result is floored at zero instead.

  Only use it on a quantity that stands on its own. Flooring the members of a
  partition element-wise (the Planck fractions of a band, which sum to one)
  changes their sum; such a table is clamped instead of extrapolated, so that
  it never needs a floor.

  The select is written `where(x < 0, 0, x)` rather than `maximum(x, 0)`:

  * where `x >= 0`, which is everywhere inside a table, it returns `x` itself
    (bit-identical, `-0.0` included) with a unit derivative. `maximum` would
    halve the derivative wherever `x == 0` exactly, which a zero table entry
    at a node produces;
  * a NaN input propagates as a NaN instead of being masked to zero.

  Args:
    x: An interpolated (possibly extrapolated) value of a non-negative table.

  Returns:
    `x` where it is non-negative, zero where it is negative.
  """
  return jnp.where(x < 0, jnp.zeros_like(x), x)


def _interval_idx(f: Array, reference_values: Array) -> Array:
  """Index of the lower node of the table interval that `f` is referred to.

  The same floor computation as `floor_idx`, but limited to `[0, size - 2]`
  (the lower node of an interval that has an upper node) rather than to
  `[0, size - 1]`. The two nodes of the chosen interval are therefore always
  distinct table entries, and a value beyond either end of the table is
  referred to the end interval rather than to a single end node.
  """
  delta = reference_values[1] - reference_values[0]
  size = reference_values.shape[0]
  truncated_div = jnp.floor_divide(f - reference_values[0], delta)
  truncated_div = truncated_div.astype(int)
  return jnp.clip(truncated_div, 0, size - 2)


def create_linear_interpolant(
    f: Array,
    f_ref: Array,
    offset: Array | None = None,
    out_of_range: str = EXTRAPOLATE,
) -> Interpolant:
  """Create a linear interpolant based on the evenly spaced reference values.

  The linear interpolant is created by matching the values of `f` to an interval
  of the reference values and storing information about the location of the
  endpoints. Linear interpolation weights are computed based on the signed
  distance of the value from the lower endpoint.

  Out-of-range values follow the RRTMGP kernels
  (`rrtmgp/kernels/mo_gas_optics_rrtmgp_kernels.F90::interpolation` and
  `interpolate1D`) and RRTMG (`mo_rrtm_coeffs.f90`,
  `mo_lrtm_driver.f90::planckFunction`): the interval index is limited to the
  interior of the table and the fractional weight is left signed and
  unbounded. With `out_of_range=EXTRAPOLATE` (the default) a value beyond
  either end is therefore linearly extrapolated along the end interval, and
  its derivative is that interval's slope. With `out_of_range=CLAMP` the
  weight is limited to [0, 1] instead, so beyond either end the result is held
  at the end entry and its derivative is zero.

  The weight is never passed through `abs`. Inside the table it is
  non-negative anyway; below the first node, `abs` would reflect the table
  about that node, giving a value below the table the entry as far above the
  first node as the value is below it, with a derivative of the wrong sign.
  At the node itself `abs` has a kink, so its derivative there would be set by
  a convention of the autodiff system rather than by the table.

  At a node the value is continuous (both adjacent intervals reproduce the
  node's entry) and the derivative is the one-sided derivative of the interval
  that starts there, or of the last interval at the table's upper end.

  Args:
    f: A tensor of arbitrary shape whose values are to be located in the
      reference values in `f_ref`.
    f_ref: The 1-D tensor of evenly spaced reference values for the variable.
      Must have at least two entries; may be increasing or decreasing.
    offset: An optional tensor of the same shape as `f` that should be added to
      the interpolant indices.
    out_of_range: `EXTRAPOLATE` or `CLAMP`, the behaviour for values of `f`
      beyond either end of `f_ref` (see above). Static.

  Returns:
    An `Interpolant` object containing the pointwise floor and ceiling indices
    and interpolation weights of `f`.
  """
  if out_of_range not in (EXTRAPOLATE, CLAMP):
    raise ValueError(
        f'out_of_range must be {EXTRAPOLATE!r} or {CLAMP!r}, got'
        f' {out_of_range!r}'
    )
  delta = f_ref[1] - f_ref[0]
  idx_low = _interval_idx(f, f_ref)
  idx_high = idx_low + 1
  # Compute the interpolant weights for the two endpoints. `weight2` is the
  # signed fractional position of `f` in the interval: in [0, 1] inside the
  # table, below 0 before its first node and above 1 past its last.
  lower_reference_vals = f_ref[0] + delta * idx_low.astype(f_ref.dtype)
  weight2 = (f - lower_reference_vals) / delta
  if out_of_range == CLAMP:
    # Strict comparisons, so that exactly at an end node the weight is the
    # unclamped expression and its derivative is the end interval's slope (the
    # one-sided derivative from inside the table). `jnp.clip` would give half
    # of it there, splitting the derivative between its two arms at the tie.
    weight2 = jnp.where(
        weight2 < 0,
        jnp.zeros_like(weight2),
        jnp.where(weight2 > 1, jnp.ones_like(weight2), weight2),
    )
  weight1 = 1.0 - weight2
  if offset is not None:
    idx_low += offset
    idx_high += offset
  idx_weight_low = IndexAndWeight(idx_low, weight1)
  idx_weight_high = IndexAndWeight(idx_high, weight2)
  return Interpolant(idx_weight_low, idx_weight_high)


def interpolate_orig(
    coeffs: Array,
    interpolant_fns: collections.OrderedDict[str, Callable[..., Interpolant]],
) -> Array:
  """Interpolate coefficients linearly according to the `interpolant_fns`.

  Original interpolation method.  See docstring of `interpolate` for more
  detail.

  Args:
    coeffs: The array of coefficients of arbitrary shape whose values will be
      interpolated.
    interpolant_fns: An ordered dictionary of interpolant functions keyed by the
      name of the variable they correspond to. There should be one for each axis
      of `coeffs` and their order should match the order of the axes. Note that
      they should be sorted in topological order (dependent indices appearing
      after the indices they depend on). The axes of `coeffs` are assumed to
      already conform to this ordering.

  Returns:
    An `Array` of the same shape as any of the index arrays, but with the
    indices replaced by the interpolated coefficients.
  """
  # Initial pass-through over all interpolation variables to determine
  # dependencies between them.
  dependency_args = {
      k: inspect.getfullargspec(v).args for k, v in interpolant_fns.items()
  }
  weighted_indices = [collections.OrderedDict()]
  for varname, interpolant_fn in interpolant_fns.items():
    for idx_weight_dict in list(weighted_indices):
      interpolant_fn_kwargs = {
          k: v
          for k, v in idx_weight_dict.items()
          if k in dependency_args[varname]
      }
      interpolant = interpolant_fn(**interpolant_fn_kwargs)
      if isinstance(interpolant, IndexAndWeight):
        # An exactly-indexed axis (see `exact_index`): one endpoint, so it
        # joins every lookup rather than doubling the number of them.
        idx_weight_dict[varname] = interpolant
        continue
      idx_weight_dict_low = idx_weight_dict.copy()
      idx_weight_dict_low[varname] = interpolant.interp_low
      weighted_indices.append(idx_weight_dict_low)
      idx_weight_dict[varname] = interpolant.interp_high

  weighted_vals = [
      evaluate_weighted_lookup(coeffs, list(x.values()))
      for x in weighted_indices
  ]
  weighted_sum = jax.tree.reduce(jnp.add, weighted_vals)
  return weighted_sum


def interpolate_optimized(
    coeffs: Array,
    interpolant_fns: collections.OrderedDict[str, Callable[..., Interpolant]],
) -> Array:
  """Interpolate coefficients linearly according to the `interpolant_fns`.

  Optimized version of `interpolate_orig` that combines lookups.  See docstring
  of `interpolate_orig` for more detail.

  Args:
    coeffs: The array of coefficients of arbitrary shape whose values will be
      interpolated.
    interpolant_fns: An ordered dictionary of interpolant functions keyed by the
      name of the variable they correspond to. There should be one for each axis
      of `coeffs` and their order should match the order of the axes. Note that
      they should be sorted in topological order (dependent indices appearing
      after the indices they depend on). The axes of `coeffs` are assumed to
      already conform to this ordering.

  Returns:
    An `Array` of the same shape as any of the index arrays, but with the
    indices replaced by the interpolated coefficients.
  """
  # Set of interpolation variables that are depended on by other variables.
  dependency_vars = set()
  # Mapping of interpolation variable name to a list of its dependencies' names.
  dependency_args = {}
  # Initial pass-through over all interpolation variables to determine
  # dependencies between them.
  for k, interpolant_fn in interpolant_fns.items():
    interp_args = inspect.getfullargspec(interpolant_fn).args
    dependency_vars.update(interp_args)
    dependency_args[k] = interp_args

  # `interpolation_subtrees` refers to the partial interpolation graphs that can
  # be computed with a chain of matmul operations in a single `einsum` op.
  interpolation_subtrees = [collections.OrderedDict()]

  for varname, interpolant_fn in interpolant_fns.items():
    for interpolant_dict in list(interpolation_subtrees):
      # Get all the predecessor indices that the current variable `varname`
      # depends on.
      interpolant_fn_kwargs = {
          k: v
          for k, v in interpolant_dict.items()
          if k in dependency_args[varname]
      }
      interpolant = interpolant_fn(**interpolant_fn_kwargs)
      # If `varname` is a variable that other interpolation variables depend on,
      # branch out into separate graphs for the upper and lower endpoints.
      if varname in dependency_vars:
        interpolant_dict_high = interpolant_dict.copy()
        interpolant_dict_high[varname] = interpolant.interp_high
        interpolation_subtrees.append(interpolant_dict_high)
        # Reuse existing dictionary for the lower index subgraph.
        interpolant_dict[varname] = interpolant.interp_low
      else:
        # If no other interpolant depends on this variable, both endpoints of
        # interpolation interval can be encoded in the same matmul operation.
        interpolant_dict[varname] = interpolant

  partial_interpolated_values = [
      combine_linearly(coeffs, list(x.values())) for x in interpolation_subtrees
  ]
  weighted_sum = jax.tree.reduce(jnp.add, partial_interpolated_values)
  return weighted_sum


# Size of the one-hot weights above which `interpolate_rows_1d`, with the TPU
# kernels, contracts a 2D cell array one leading-axis slice at a time instead
# of all of it at once.
_TPU_ONE_HOT_BLOCK_BYTES = 16 * 1024 * 1024


def interpolate_rows_1d(table: Array, interp: Interpolant) -> Array:
  """Linear interpolation of every row of a `(n_rows, n_nodes)` table.

  Each row is a 1D table on the nodes `interp` was built against, and each is
  interpolated as `interpolate` interpolates a 1D table, all rows in one pass:
  a row gather on CPU/GPU, and with the TPU kernels (`rrtmgp.backend`) a
  contraction of the table with the cells' one-hot interpolation weights at
  `Precision.HIGHEST`, the cells on the minor axis. A 2D cell array whose
  one-hot weights would exceed `_TPU_ONE_HOT_BLOCK_BYTES` is contracted a
  leading-axis slice (a level of a column-minor array) at a time.

  Args:
    table: `(n_rows, n_nodes)`.
    interp: The cells' interpolant on the `n_nodes` nodes.

  Returns:
    `(n_rows, *cell_shape)`.
  """
  lo, hi = interp.interp_low, interp.interp_high
  cell_shape = lo.idx.shape
  n_rows, n_nodes = table.shape
  n_cells = math.prod(cell_shape)
  if not backend.use_tpu_kernels():
    rows = table.T
    out = rows[lo.idx.reshape(n_cells)] * lo.weight.reshape(n_cells, 1) + (
        rows[hi.idx.reshape(n_cells)] * hi.weight.reshape(n_cells, 1)
    )
    return out.T.reshape(n_rows, *cell_shape)

  def contract(idx_lo: Array, w_lo: Array, w_hi: Array) -> Array:
    # The weights are a sum of two one-hots, which XLA fuses into the matmul's
    # operand. The equivalent one-hot of `idx_lo` padded onto both nodes
    # (`gas_optics._spread`) does not fuse here, and the level-minor solve,
    # which calls this per g-point, measured 54% slower with it on a TPU v5e.
    m = idx_lo.shape[0]
    weights = w_lo.reshape(1, m) * jax.nn.one_hot(
        idx_lo, n_nodes, dtype=table.dtype, axis=0
    ) + w_hi.reshape(1, m) * jax.nn.one_hot(
        idx_lo + 1, n_nodes, dtype=table.dtype, axis=0
    )
    return jnp.matmul(table, weights, precision=jax.lax.Precision.HIGHEST)

  one_hot_bytes = n_nodes * n_cells * table.dtype.itemsize
  if len(cell_shape) == 2 and one_hot_bytes > _TPU_ONE_HOT_BLOCK_BYTES:
    out = jax.lax.map(
        lambda args: contract(*args), (lo.idx, lo.weight, hi.weight)
    )
    return jnp.swapaxes(out, 0, 1)
  return contract(
      lo.idx.reshape(n_cells),
      lo.weight.reshape(n_cells),
      hi.weight.reshape(n_cells),
  ).reshape(n_rows, *cell_shape)


def interpolate(
    coeffs: Array,
    interpolant_fns: collections.OrderedDict[str, Callable[..., Interpolant]],
) -> Array:
  """Interpolate coefficients linearly according to the `interpolant_fns`.

  The `interpolant_fns` are provided as functions taking in a dictionary of
  `IndexAndWeight` objects that the interpolant might depend on and returning
  an `Interpolant` object. This is particularly useful when the variables used
  to index into `coeffs` have dependencies between them. Take as an example the
  RRTMGP `kmajor` coefficient table, which is indexed by temperature, pressure,
  and the relative abundance fraction. Temperature and pressure are independent
  variables, but the relative abundance calculation depends on both of them.
  Providing the interpolant as a function allows a straightforward expression of
  this dependency.

  For example, if `coeffs` has rank 2, where the first axis is indexed by a
  variable `t`, the second axis is indexed by a variable `s`, and `s` depends on
  `t`, the interpolation can be done as follows:

  independent_t_interpolant = create_linear_interpolant(t, t_ref)

  def dependent_s_interpolant_func(dep: Dict[Text, IndexAndWeight]):
    t_idx = dep['t'].idx
    s = compute_s(t_idx, ...)
    return create_linear_interpolant(s, s_ref)

  interpolant_fns = {
      't': lambda: independent_x_interp,
      's': dependent_s_interpolant_func,
  }

  interpolated_vals = interpolate(coeffs, interpolant_fns)

  Args:
    coeffs: The array of coefficients of arbitrary shape whose values will be
      interpolated.
    interpolant_fns: An ordered dictionary of interpolant functions keyed by the
      name of the variable they correspond to. There should be one for each axis
      of `coeffs` and their order should match the order of the axes. Note that
      they should be sorted in topological order (dependent indices appearing
      after the indices they depend on). The axes of `coeffs` are assumed to
      already conform to this ordering. A function may return an
      `IndexAndWeight` (see `exact_index`) instead of an `Interpolant` for an
      axis that is indexed exactly rather than interpolated.

  Returns:
    An `Array` of the same shape as any of the index arrays, but with the
    indices replaced by the interpolated coefficients.
  """
  if _LOOKUP_IMPL == "gather":
    if (
        backend.use_tpu_kernels()
        and coeffs.ndim == 1
        and len(interpolant_fns) == 1
        and not _LOOKUP_IMPL_EXPLICIT
    ):
      # A 1D table (a cloud Mie curve, the Planck `totplnk`) is a single
      # contraction on the TPU matrix unit, with no gather.
      interp = next(iter(interpolant_fns.values()))()
      if isinstance(interp, Interpolant):
        return interpolate_rows_1d(coeffs[jnp.newaxis], interp)[0]
    # interpolate_orig routes through evaluate_weighted_lookup, which honours
    # the direct-indexing gather backend selected above.
    return interpolate_orig(coeffs, interpolant_fns)
  return interpolate_optimized(coeffs, interpolant_fns)


