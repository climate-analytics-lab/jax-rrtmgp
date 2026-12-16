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

"""Fused Apple Silicon Metal kernels for column-minor RRTMGP LW and SW solves.

On Apple Silicon unified memory (`mps` backend), evaluating correlated-k gas
optics (`kmajor`, `planck_fraction`, `kminor`, `rayleigh`) and the two-stream
cell properties + Shonk-Hogan adding recurrences across separate array kernels
moves many `(nz, n_gpt, nc)` intermediate tensors through a 120 GB/s memory
bus. This module fuses gas-optics table interpolation, cloud/aerosol mixing,
two-stream cell properties, vertical adding recurrences, and spectral reduction
into coalesced Metal compute kernels (`32` contiguous columns per SIMD-group)
that never materialize an `(nz, n_gpt, nc)` tensor: per-g-point optics stay in
registers, and the adding workspace covers only the 8 g-points of a
threadgroup. They reproduce the pure-JAX `solve_lw_zc` / `solve_sw_zc` outputs
to float32 rounding (~1e-4 W/m^2).

Used only for concrete (non-traced) forward evaluations on `mps`; any `jax.jit`
or autodiff (`jax.grad` / `jax.vjp` / `jax.jvp`) trace stays on the pure-JAX
implementation in `two_stream.py`.
"""

from collections.abc import Mapping
import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from rrtmgp.optics import gas_optics
from rrtmgp.optics import optics_base

try:
  import mlx.core as mx  # pylint: disable=g-import-not-at-top

  _MLX_AVAILABLE = bool(mx.metal.is_available())
except Exception:  # pylint: disable=broad-exception-caught
  mx = None  # type: ignore[assignment]
  _MLX_AVAILABLE = False

# Per-process caches. Table caches are keyed on `id()` of a lookup or optics
# object and hold that object, so its id cannot be reused while cached.
_METAL_GAS_TABLES: dict[tuple[int, bool], tuple[object, dict[str, Any]]] = {}
_SOLAR_FRAC_CACHE: dict[int, tuple[object, Any]] = {}
_PLANCK_TABLE_CACHE: dict[int, tuple[object, Any, float, float, int, int]] = {}
_CLOUD_TABLE_CACHE: dict[
    tuple[int, bool],
    tuple[object, Any, Any, tuple[float, ...], int, int, int],
] = {}
_COMPILED_KERNELS: dict[tuple[Any, ...], Any] = {}
_COMPILED_INTERP: dict[tuple[Any, ...], Any] = {}
_UNPACK_CACHE: dict[tuple[bool, int, Any], Any] = {}
_LWSW_UNPACK_CACHE: dict[tuple[int, int, Any], Any] = {}
_LW_PREP_CACHE: dict[tuple[Any, ...], Any] = {}
_SW_PREP_CACHE: dict[tuple[Any, ...], Any] = {}
_LWSW_PREP_CACHE: dict[tuple[Any, ...], Any] = {}


def _as_f32_np(x: Any) -> np.ndarray:
  arr = np.asarray(x)
  return arr if arr.dtype == np.float32 else arr.astype(np.float32)


def _get_solar_frac_mx(optics_lib: Any) -> Any:
  key = id(optics_lib)
  cached = _SOLAR_FRAC_CACHE.get(key)
  if cached is not None and cached[0] is optics_lib:
    return cached[1]
  arr_mx = mx.array(_as_f32_np(optics_lib.solar_fraction_by_gpt))
  mx.eval(arr_mx)
  _SOLAR_FRAC_CACHE[key] = (optics_lib, arr_mx)
  return arr_mx


def _lw_problems(summed: jax.Array, n_probs: int, out_dtype: Any):
  """`(flux_up, flux_down, flux_net)` per problem, halo row restored."""
  padded = jnp.pad(summed, ((0, 0), (1, 0), (0, 0))).astype(out_dtype)
  out = []
  for p_idx in range(n_probs):
    fu = padded[2 * p_idx]
    fd = padded[2 * p_idx + 1]
    out.append((fu, fd, fu - fd))
  return tuple(out)


def _sw_problems(
    flux: jax.Array, dir_sfc: jax.Array, n_probs: int, out_dtype: Any
):
  """`_lw_problems` plus each problem's `flux_down_dir_sfc`."""
  dir_cast = dir_sfc.astype(out_dtype)
  return tuple(
      (*fluxes, dir_cast[p_idx])
      for p_idx, fluxes in enumerate(_lw_problems(flux, n_probs, out_dtype))
  )


def _get_flux_unpack_jit(is_lw: bool, n_probs: int, out_dtype: Any):
  key = (is_lw, n_probs, jnp.dtype(out_dtype))
  fn = _UNPACK_CACHE.get(key)
  if fn is None:
    if is_lw:
      fn = jax.jit(lambda summed: _lw_problems(summed, n_probs, out_dtype))
    else:
      fn = jax.jit(
          lambda flux, dir_sfc: _sw_problems(flux, dir_sfc, n_probs, out_dtype)
      )
    _UNPACK_CACHE[key] = fn
  return fn


def _get_lw_sw_flux_unpack_jit(n_probs_lw: int, n_probs_sw: int, out_dtype: Any):
  key = (n_probs_lw, n_probs_sw, jnp.dtype(out_dtype))
  fn = _LWSW_UNPACK_CACHE.get(key)
  if fn is None:
    fn = jax.jit(
        lambda lw_summed, sw_flux, sw_dir: (
            _lw_problems(lw_summed, n_probs_lw, out_dtype),
            _sw_problems(sw_flux, sw_dir, n_probs_sw, out_dtype),
        )
    )
    _LWSW_UNPACK_CACHE[key] = fn
  return fn


# The deepest column the generated kernels are used for; deeper columns stay
# on the pure-JAX solve.
_MAX_NZ = 128


def is_available() -> bool:
  """Return whether the MLX Metal runtime is available in this process."""
  return _MLX_AVAILABLE


def has_tracer(*trees: Any) -> bool:
  """Whether any leaf of `trees` is a JAX tracer (under `jit`, `grad`, ...).

  Plain dataclasses, such as `AtmosphericState`, are not pytrees, so
  `tree_leaves` returns them whole: their fields are searched as well.
  """
  pending = list(trees)
  while pending:
    for leaf in jax.tree_util.tree_leaves(pending.pop()):
      if isinstance(leaf, jax.core.Tracer):
        return True
      if dataclasses.is_dataclass(leaf) and not isinstance(leaf, type):
        pending.extend(getattr(leaf, f.name) for f in dataclasses.fields(leaf))
  return False


def on_mps(x: Any) -> bool:
  """Whether the solve runs on `mps`: the default backend, or `x`'s device."""
  if jax.default_backend() == "mps":
    return True
  return getattr(getattr(x, "device", None), "platform", None) == "mps"


def can_solve(temperature: Any, *inputs: Any) -> bool:
  """Whether a column-minor solve of `temperature` can run on these kernels.

  Args:
    temperature: The `(nz + 2, nc)` temperature of the solve.
    *inputs: Every other input of the solve, searched for tracers: a traced
      solve (`jax.jit`, autodiff) stays on the pure-JAX implementation.

  Returns:
    Whether the solve is on `mps` with MLX's Metal runtime available, of a
    supported depth, and concrete.
  """
  nzh, nc = temperature.shape
  return (
      on_mps(temperature)
      and 1 <= nzh - 2 <= _MAX_NZ
      and nc >= 1
      and is_available()
      and not has_tracer(temperature, *inputs)
  )


def _get_metal_gas_tables(lookup: Any, vmr_lib: Any, is_lw: bool) -> dict[str, Any]:
  """Pack and transpose correlated-k gas tables once per lookup instance."""
  key = (id(lookup), is_lw)
  cached = _METAL_GAS_TABLES.get(key)
  if cached is not None and cached[0] is lookup:
    return cached[1]

  kmaj_np = np.asarray(lookup.kmajor, dtype=np.float32)
  n_t, n_p, n_eta, n_gpt = kmaj_np.shape
  n_tpe = n_t * n_p * n_eta
  n_te = n_t * n_eta
  n_bnd = lookup.n_bnd

  kmaj_flat = np.ascontiguousarray(kmaj_np.reshape(n_tpe, n_gpt).T).ravel()
  if is_lw:
    pf_np = np.asarray(lookup.planck_fraction, dtype=np.float32)
    sec_flat = np.ascontiguousarray(pf_np.reshape(n_tpe, n_gpt).T).ravel()
  else:
    rayl_lo = np.asarray(lookup.rayl_lower, dtype=np.float32)
    rayl_up = np.asarray(lookup.rayl_upper, dtype=np.float32)
    rayl_both = np.stack([rayl_lo, rayl_up], axis=0).reshape(2 * n_te, n_gpt)
    sec_flat = np.ascontiguousarray(rayl_both.T).ravel()

  kmin_lo_flat = np.ascontiguousarray(
      np.asarray(lookup.kminor_lower, dtype=np.float32).reshape(n_te, -1).T
  ).ravel()
  kmin_up_flat = np.ascontiguousarray(
      np.asarray(lookup.kminor_upper, dtype=np.float32).reshape(n_te, -1).T
  ).ravel()

  off_kmaj = 0
  off_sec = off_kmaj + kmaj_flat.size
  off_kmlo = off_sec + sec_flat.size
  off_kmup = off_kmlo + kmin_lo_flat.size
  gas_tables_mx = mx.array(
      np.concatenate([kmaj_flat, sec_flat, kmin_lo_flat, kmin_up_flat])
  )

  g2b_np = np.asarray(lookup.g_point_to_bnd, dtype=np.int32)
  ks_all = np.asarray(lookup.key_species)
  grp_keys: list[tuple[int, ...]] = []
  grp_species: list[tuple[int, int, int, int]] = []
  bnd_to_grp = np.zeros(n_bnd, dtype=np.int32)
  for b in range(n_bnd):
    k_tup = tuple(ks_all[b].ravel().tolist())
    if k_tup not in grp_keys:
      grp_keys.append(k_tup)
      grp_species.append((
          int(ks_all[b, 0, 0]),
          int(ks_all[b, 1, 0]),
          int(ks_all[b, 0, 1]),
          int(ks_all[b, 1, 1]),
      ))
    bnd_to_grp[b] = grp_keys.index(k_tup)
  g2grp_np = bnd_to_grp[g2b_np]

  scale_specs: list[tuple[int, int, bool, bool]] = []
  lo_starts = np.zeros(n_gpt, dtype=np.int32)
  lo_counts = np.zeros(n_gpt, dtype=np.int32)
  lo_cols: list[int] = []
  lo_sidxs: list[int] = []
  up_starts = np.zeros(n_gpt, dtype=np.int32)
  up_counts = np.zeros(n_gpt, dtype=np.int32)
  up_cols: list[int] = []
  up_sidxs: list[int] = []

  bnd_slots = {b: gas_optics._minor_slot_meta(lookup, b) for b in range(n_bnd)}  # pylint: disable=protected-access
  bnd_gpt_lo = {
      b: int(gas_optics._band_gpt_range(lookup, b)[0]) for b in range(n_bnd)  # pylint: disable=protected-access
  }

  for g in range(n_gpt):
    b = int(g2b_np[g])
    g_off = g - bnd_gpt_lo[b]
    lo_starts[g] = len(lo_cols)
    up_starts[g] = len(up_cols)
    c_lo = 0
    c_up = 0
    for sl in bnd_slots[b]:
      sp_key = (sl.gas, sl.scaling_gas, sl.scales_with_density, sl.by_complement)
      if sp_key not in scale_specs:
        scale_specs.append(sp_key)
      s_idx = scale_specs.index(sp_key)
      col = sl.shift + (g_off if sl.width > 1 else 0)
      if sl.is_lower:
        lo_cols.append(col)
        lo_sidxs.append(s_idx)
        c_lo += 1
      else:
        up_cols.append(col)
        up_sidxs.append(s_idx)
        c_up += 1
    lo_counts[g] = c_lo
    up_counts[g] = c_up

  meta_parts = [
      g2b_np,
      g2grp_np,
      lo_starts,
      lo_counts,
      up_starts,
      up_counts,
      np.array(lo_cols or [0], dtype=np.int32),
      np.array(lo_sidxs or [0], dtype=np.int32),
      np.array(up_cols or [0], dtype=np.int32),
      np.array(up_sidxs or [0], dtype=np.int32),
  ]
  meta_offs: list[int] = []
  cur = 0
  for mp in meta_parts:
    meta_offs.append(cur)
    cur += mp.size
  meta_ints_mx = mx.array(np.concatenate(meta_parts))

  idx_gases = lookup.idx_gases
  n_gases_ref = int(lookup.vmr_ref.shape[1])
  vmr_gm = [0.0] * n_gases_ref
  for k, v in vmr_lib.global_means.items():
    g_i = int(idx_gases[k])
    if 0 <= g_i < n_gases_ref:
      vmr_gm[g_i] = float(v)

  t_ref_np = np.asarray(lookup.t_ref, dtype=np.float32)
  p_ref_np = np.asarray(lookup.p_ref, dtype=np.float32)
  log_p_ref_np = np.log(p_ref_np)

  plan: dict[str, Any] = {
      "lookup_id": id(lookup),
      "n_t": n_t,
      "n_p": n_p,
      "n_eta": n_eta,
      "n_gpt": n_gpt,
      "n_bnd": n_bnd,
      "n_grp": len(grp_species),
      "n_scale": len(scale_specs),
      "n_pref": int(p_ref_np.size),
      "p_ref_tropo": float(np.asarray(lookup.p_ref_tropo)),
      "t_ref0": float(t_ref_np[0]),
      "t_delta": float(t_ref_np[1] - t_ref_np[0]),
      "logp_ref0": float(log_p_ref_np[0]),
      "logp_delta": float(log_p_ref_np[1] - log_p_ref_np[0]),
      "idx_h2o": int(lookup.idx_h2o),
      "grp_species": tuple(grp_species),
      "scale_specs": tuple(scale_specs),
      "vmr_gm": tuple(vmr_gm),
      "vmr_ref_mx": mx.array(np.asarray(lookup.vmr_ref, dtype=np.float32)),
      "gas_tables_mx": gas_tables_mx,
      "table_offs": (off_kmaj, off_sec, off_kmlo, off_kmup),
      "meta_ints_mx": meta_ints_mx,
      "meta_offs": tuple(meta_offs),
      "is_lw": is_lw,
  }
  mx.eval(plan["vmr_ref_mx"], plan["gas_tables_mx"], plan["meta_ints_mx"])
  _METAL_GAS_TABLES[key] = (lookup, plan)
  return plan


def _get_cell_interp_kernel(
    plan: dict[str, Any],
    vmr_sig: tuple[tuple[int, int], ...],
    has_perm: bool = False,
):
  """Compile (or fetch cached) coalesced 2-D cell-interpolation Metal kernel."""
  key = ("cell_interp_kern_v2", plan["lookup_id"], plan["is_lw"], vmr_sig, has_perm)
  cached = _COMPILED_INTERP.get(key)
  if cached is not None:
    return cached

  is_lw = plan["is_lw"]
  n_t = plan["n_t"]
  n_eta = plan["n_eta"]
  n_pref = plan["n_pref"]
  p_tropo = plan["p_ref_tropo"]
  t_ref0 = plan["t_ref0"]
  t_delta = plan["t_delta"]
  lp_ref0 = plan["logp_ref0"]
  lp_delta = plan["logp_delta"]
  idx_h2o = plan["idx_h2o"]
  vmr_gm = plan["vmr_gm"]
  n_gases = len(vmr_gm)

  sig_map = dict(vmr_sig)
  keys_0d = tuple(k for k, nd in vmr_sig if nd == 0)
  keys_2d = tuple(k for k, nd in vmr_sig if nd > 0)
  pos_0d = {k: i for i, k in enumerate(keys_0d)}
  pos_2d = {k: i for i, k in enumerate(keys_2d)}

  def gas_expr(sp_idx: int) -> str:
    if sp_idx not in sig_map:
      return f"{vmr_gm[sp_idx]:.9e}f"
    if sig_map[sp_idx] == 0:
      return f"vmr_0d[{pos_0d[sp_idx]}]"
    return f"vmr_2d[{pos_2d[sp_idx]}u * ncell + cell]"

  has_h2o = idx_h2o in sig_map
  h2o_code = f"float h2o_v = {gas_expr(idx_h2o)};" if has_h2o else "float h2o_v = 0.0f;"
  dry_code = (
      "float dry_factor = 1.0f / (1.0f + h2o_v);"
      if has_h2o
      else "float dry_factor = 1.0f;"
  )

  int_slot = 3
  flt_slot = 4 if not is_lw else 3
  grp_lines: list[str] = []
  inv_eta_step = float(n_eta - 1)
  for sp00, sp10, sp01, sp11 in plan["grp_species"]:
    grp_lines.append(f"""
        {{
            float v0 = is_t0 ? ({gas_expr(sp00)}) : ({gas_expr(sp10)});
            float v1 = is_t0 ? ({gas_expr(sp01)}) : ({gas_expr(sp11)});
            #pragma clang loop unroll(full)
            for (int ts = 0; ts < 2; ++ts) {{
                int ti = t_idx_lo + ts;
                float r0 = is_t0
                    ? vmr_ref[(ti * {n_gases} + {sp00}) * 2 + 0]
                    : vmr_ref[(ti * {n_gases} + {sp10}) * 2 + 1];
                float r1 = is_t0
                    ? vmr_ref[(ti * {n_gases} + {sp01}) * 2 + 0]
                    : vmr_ref[(ti * {n_gases} + {sp11}) * 2 + 1];
                float comb = v0 + (r0 / r1) * v1;
                float rel = (comb > 0.0f) ? (v0 / comb) : 0.5f;
                float eraw = metal::floor(rel * {inv_eta_step:.8f}f);
                int e_idx = metal::clamp(int(eraw), 0, {n_eta - 2});
                float e_whi = rel * {inv_eta_step:.8f}f - float(e_idx);
                cell_ints[uint({int_slot} + ts) * ncell + cell] = e_idx;
                cell_flts[uint({flt_slot} + 2 * ts + 0) * ncell + cell] = e_whi;
                cell_flts[uint({flt_slot} + 2 * ts + 1) * ncell + cell] = comb;
            }}
        }}""")
    int_slot += 2
    flt_slot += 4

  scale_lines: list[str] = []
  for gas_i, sgas_i, with_dens, by_comp in plan["scale_specs"]:
    if not with_dens:
      scale_lines.append(
          f"cell_flts[{flt_slot}u * ncell + cell] = ({gas_expr(gas_i)}) * mol_cm2;"
      )
    elif sgas_i <= 0:
      scale_lines.append(
          f"cell_flts[{flt_slot}u * ncell + cell] = ({gas_expr(gas_i)}) * mol_cm2 * p_over_t;"
      )
    elif by_comp:
      scale_lines.append(
          f"cell_flts[{flt_slot}u * ncell + cell] = ({gas_expr(gas_i)}) * mol_cm2 * (p_over_t * (1.0f - ({gas_expr(sgas_i)}) * dry_factor));"
      )
    else:
      scale_lines.append(
          f"cell_flts[{flt_slot}u * ncell + cell] = ({gas_expr(gas_i)}) * mol_cm2 * (p_over_t * (({gas_expr(sgas_i)}) * dry_factor));"
      )
    flt_slot += 1

  rayl_line = ""
  if not is_lw:
    rayl_expr = "(1.0f + h2o_v) * mol_cm2" if has_h2o else "mol_cm2"
    rayl_line = f"cell_flts[3u * ncell + cell] = {rayl_expr};"

  grp_src = "\n".join(grp_lines)
  scale_src = "\n        ".join(scale_lines)
  if has_perm:
    idx_header = """
      uint idx = thread_position_in_grid.x;
      uint nc = uint(meta_c[0]);
      uint n_lev = uint(meta_c[1]);
      uint n_act = uint(meta_c[2]);
      if (idx >= n_lev * n_act) return;
      uint ncell = n_lev * nc;
      uint k_lev = idx / n_act;
      uint col = uint(col_perm[idx % n_act]);
      uint cell = k_lev * nc + col;
    """
    in_names = [
        "meta_c", "p_in", "t_in", "mol_in", "vmr_ref", "vmr_0d", "vmr_2d", "col_perm",
    ]
  else:
    idx_header = """
      uint cell = thread_position_in_grid.x;
      uint ncell = uint(meta_c[0]);
      if (cell >= ncell) return;
    """
    in_names = ["meta_c", "p_in", "t_in", "mol_in", "vmr_ref", "vmr_0d", "vmr_2d"]
  src = f"""
      {idx_header}

      float p_v = p_in[cell];
      float t_v = t_in[cell];
      float mol_cm2 = mol_in[cell] * 1.0e-4f;

      bool is_t0 = !(p_v <= {p_tropo:.9e}f);
      int tropo_idx = is_t0 ? 0 : 1;

      int t_raw = int(metal::floor((t_v - {t_ref0:.9e}f) / {t_delta:.9e}f));
      int t_idx_lo = metal::clamp(t_raw, 0, {n_t - 2});
      float t_w_hi = (t_v - ({t_ref0:.9e}f + {t_delta:.9e}f * float(t_idx_lo))) / {t_delta:.9e}f;

      float lp_v = metal::log(p_v);
      int p_raw = int(metal::floor((lp_v - {lp_ref0:.9e}f) / {lp_delta:.9e}f));
      int p_idx_raw = metal::clamp(p_raw, 0, {n_pref - 2});
      float p_w_hi = (lp_v - ({lp_ref0:.9e}f + {lp_delta:.9e}f * float(p_idx_raw))) / {lp_delta:.9e}f;
      int p_idx_lo = p_idx_raw + tropo_idx;

      {h2o_code}
      {dry_code}
      float p_over_t = 0.01f * p_v / t_v;

      cell_ints[0u * ncell + cell] = tropo_idx;
      cell_ints[1u * ncell + cell] = t_idx_lo;
      cell_ints[2u * ncell + cell] = p_idx_lo;

      cell_flts[0u * ncell + cell] = t_w_hi;
      cell_flts[1u * ncell + cell] = p_w_hi;
      cell_flts[2u * ncell + cell] = mol_cm2;
      {rayl_line}
      {grp_src}
      {scale_src}
  """
  kern = mx.fast.metal_kernel(
      name=f"rrtmgp_cell_interp_v2_{int(is_lw)}_{len(vmr_sig)}_{int(has_perm)}",
      input_names=in_names,
      output_names=["cell_ints", "cell_flts"],
      source=src,
  )
  out_info = (kern, keys_0d, keys_2d, int_slot, flt_slot)
  _COMPILED_INTERP[key] = out_info
  return out_info


def _eval_cell_interp_compiled(
    plan: dict[str, Any],
    p_mx: Any,
    t_mx: Any,
    mol_mx: Any,
    vmr_mx_dict: dict[int, Any],
    col_perm_mx: Any = None,
    n_active: int | None = None,
):
  """Run fused Metal 2-D cell interpolation across active columns."""
  vmr_sig = tuple(sorted((k, v.ndim) for k, v in vmr_mx_dict.items()))
  n_lev, nc = p_mx.shape
  use_perm = col_perm_mx is not None and n_active is not None and n_active < nc
  kern, keys_0d, keys_2d, n_ints, n_flts = _get_cell_interp_kernel(
      plan, vmr_sig, has_perm=use_perm
  )
  vmr_0d = (
      mx.stack([vmr_mx_dict[k] for k in keys_0d], axis=0)
      if keys_0d
      else mx.zeros((1,), dtype=mx.float32)
  )
  vmr_2d = (
      mx.stack([vmr_mx_dict[k] for k in keys_2d], axis=0)
      if keys_2d
      else mx.zeros((1,), dtype=mx.float32)
  )
  if use_perm:
    assert n_active is not None
    tot_threads = n_lev * n_active
    meta_c = mx.array([nc, n_lev, n_active], dtype=mx.int32)
    inputs = [
        meta_c, p_mx, t_mx, mol_mx, plan["vmr_ref_mx"], vmr_0d, vmr_2d, col_perm_mx,
    ]
  else:
    tot_threads = n_lev * nc
    meta_c = mx.array([tot_threads], dtype=mx.int32)
    inputs = [meta_c, p_mx, t_mx, mol_mx, plan["vmr_ref_mx"], vmr_0d, vmr_2d]
  gx = ((tot_threads + 255) // 256) * 256
  return kern(
      inputs=inputs,
      grid=(gx, 1, 1),
      threadgroup=(256, 1, 1),
      output_shapes=[(n_ints, n_lev, nc), (n_flts, n_lev, nc)],
      output_dtypes=[mx.int32, mx.float32],
  )


def _get_lw_kernel(
    plan: dict[str, Any], nz: int, has_mask: int, prob_specs: tuple[tuple[bool, bool], ...]
):
  """Compile (or fetch cached) coalesced-workspace fused LW Metal kernel."""
  n_gpt = plan["n_gpt"]
  n_bnd = plan["n_bnd"]
  n_t, n_p, n_eta, n_grp = plan["n_t"], plan["n_p"], plan["n_eta"], plan["n_grp"]
  table_offs = plan["table_offs"]
  meta_offs = plan["meta_offs"]
  g_block = 8
  n_probs = len(prob_specs)
  k_tile = 1 if n_probs > 2 else 2
  n_gchunks = (n_gpt + g_block - 1) // g_block
  key = (
      "lw_ws_v8", nz, n_gpt, n_bnd, n_t, n_p, n_eta, n_grp,
      has_mask, prob_specs, table_offs, meta_offs, g_block, k_tile,
  )
  if key in _COMPILED_KERNELS:
    return _COMPILED_KERNELS[key]
  clr_indices = tuple(
      prob_specs.index((False, u[1])) if (False, u[1]) in prob_specs else idx
      for idx, u in enumerate(prob_specs)
  )
  use_cld_arr = "{" + ", ".join("true" if u[0] else "false" for u in prob_specs) + "}"
  use_aer_arr = "{" + ", ".join("true" if u[1] else "false" for u in prob_specs) + "}"
  clr_idx_arr = "{" + ", ".join(str(idx) for idx in clr_indices) + "}"
  is_base_arr = "{" + ", ".join(
      "true" if clr_indices[idx] == idx else "false" for idx in range(n_probs)
  ) + "}"
  off_kmaj, off_sec, off_kmlo, off_kmup = table_offs
  (
      m_g2b, m_g2grp, m_los, m_loc, m_ups, m_upc,
      m_locol, m_losi, m_upcol, m_upsi,
  ) = meta_offs
  any_cld = any(u[0] for u in prob_specs)
  any_aer = any(u[1] for u in prob_specs)

  lw_hdr = f"""
      constant bool USE_CLD[{n_probs}] = {use_cld_arr};
      constant bool USE_AER[{n_probs}] = {use_aer_arr};
      constant int CLR_IDX[{n_probs}] = {clr_idx_arr};
      constant bool IS_BASE[{n_probs}] = {is_base_arr};
  """

  src = f"""
      uint gid_x = thread_position_in_grid.x;
      uint tx = thread_position_in_threadgroup.x;
      uint ty = thread_position_in_threadgroup.y;

      const int NZ = {nz};
      const int NZH = {nz + 2};
      const int NG = {n_gpt};
      const int NB = {n_bnd};
      const int NP = {n_probs};
      const int G_BLOCK = {g_block};
      const int N_GCHUNKS = {n_gchunks};
      const int K_TILE = {k_tile};
      const int N_P = {n_p};
      const int N_ETA = {n_eta};
      const int N_TPE = {n_t * n_p * n_eta};
      const int N_TE = {n_t * n_eta};
      const int N_GRP = {n_grp};
      const bool HAS_MASK = {"true" if has_mask else "false"};
      const bool HAS_CLD_BUF = {"true" if any_cld else "false"};
      const bool HAS_AER_BUF = {"true" if any_aer else "false"};

      int NC = nc_arr[0];
      int GRID_COLS = nc_arr[1];
      int ncell = NZH * NC;
      int ws_k_stride = GRID_COLS;
      int ws_slot_stride = G_BLOCK * NZ * GRID_COLS;

      auto ws_off = [&](int slot, int k) -> int {{
          return slot * ws_slot_stride + (int(ty) * NZ + k) * ws_k_stride + int(gid_x);
      }};

      auto eval_lw_gas = [&](int kh, int grp, int g_idx, uint col, bool need_tau,
                             thread float& out_tau, thread float& out_pf) {{
          int cell = kh * NC + int(col);
          int tropo = cell_ints[0 * ncell + cell];
          int ti0   = cell_ints[1 * ncell + cell];
          int pi0   = cell_ints[2 * ncell + cell];
          int ei_t0 = cell_ints[(3 + grp * 2 + 0) * ncell + cell];
          int ei_t1 = cell_ints[(3 + grp * 2 + 1) * ncell + cell];

          float tw1 = cell_flts[0 * ncell + cell];
          float pw1 = cell_flts[1 * ncell + cell];
          float mcm = cell_flts[2 * ncell + cell];
          int f_eta = 3 + grp * 4;
          float ew1_t0 = cell_flts[(f_eta + 0) * ncell + cell];
          float cm_t0  = cell_flts[(f_eta + 1) * ncell + cell];
          float ew1_t1 = cell_flts[(f_eta + 2) * ncell + cell];
          float cm_t1  = cell_flts[(f_eta + 3) * ncell + cell];

          float tw0 = 1.0f - tw1, pw0 = 1.0f - pw1;
          float twc1 = metal::clamp(tw1, 0.0f, 1.0f), twc0 = 1.0f - twc1;
          float pwc1 = metal::clamp(pw1, 0.0f, 1.0f), pwc0 = 1.0f - pwc1;
          float ew0_t0 = 1.0f - ew1_t0, ew0_t1 = 1.0f - ew1_t1;

          int base_kmaj = {off_kmaj} + g_idx * N_TPE;
          int base_sec  = {off_sec}  + g_idx * N_TPE;
          float maj_acc = 0.0f, pf_acc = 0.0f;

          #pragma clang loop unroll(full)
          for (int es = 0; es < 2; ++es) {{
              int de = (es == 0) ? 1 : 0;
              float eu_t1 = (es == 0) ? ew1_t1 : ew0_t1;
              float eu_t0 = (es == 0) ? ew1_t0 : ew0_t0;
              #pragma clang loop unroll(full)
              for (int ps = 0; ps < 2; ++ps) {{
                  int pi = pi0 + ((ps == 0) ? 1 : 0);
                  float pw  = (ps == 0) ? pw1  : pw0;
                  float pwc = (ps == 0) ? pwc1 : pwc0;
                  {{
                      int fidx = ((ti0 + 1) * N_P + pi) * N_ETA + (ei_t1 + de);
                      pf_acc += gas_tables[base_sec + fidx] * ((twc1 * pwc) * eu_t1);
                      if (need_tau) maj_acc += gas_tables[base_kmaj + fidx] * ((tw1 * pw) * (eu_t1 * cm_t1));
                  }}
                  {{
                      int fidx = (ti0 * N_P + pi) * N_ETA + (ei_t0 + de);
                      pf_acc += gas_tables[base_sec + fidx] * ((twc0 * pwc) * eu_t0);
                      if (need_tau) maj_acc += gas_tables[base_kmaj + fidx] * ((tw0 * pw) * (eu_t0 * cm_t0));
                  }}
              }}
          }}
          out_pf = pf_acc;
          if (!need_tau) {{ out_tau = 0.0f; return; }}

          float tau_tot = mcm * (maj_acc < 0.0f ? 0.0f : maj_acc);
          int i_11 = (ti0 + 1) * N_ETA + (ei_t1 + 1);
          int i_01 = ti0 * N_ETA + (ei_t0 + 1);
          int i_10 = (ti0 + 1) * N_ETA + ei_t1;
          int i_00 = ti0 * N_ETA + ei_t0;
          float w_11 = tw1 * ew1_t1, w_01 = tw0 * ew1_t0, w_10 = tw1 * ew0_t1, w_00 = tw0 * ew0_t0;

          int f_sc_base = 3 + N_GRP * 4;
          float min_acc = 0.0f;
          if (tropo == 0) {{
              int ms = meta_ints[{m_los} + g_idx];
              int mc = meta_ints[{m_loc} + g_idx];
              for (int m = 0; m < mc; ++m) {{
                  int mcol = {off_kmlo} + meta_ints[{m_locol} + ms + m] * N_TE;
                  int sidx = meta_ints[{m_losi} + ms + m];
                  float kv = gas_tables[mcol + i_11] * w_11 + gas_tables[mcol + i_01] * w_01
                           + gas_tables[mcol + i_10] * w_10 + gas_tables[mcol + i_00] * w_00;
                  if (kv > 0.0f) min_acc += kv * cell_flts[(f_sc_base + sidx) * ncell + cell];
              }}
          }} else {{
              int ms = meta_ints[{m_ups} + g_idx];
              int mc = meta_ints[{m_upc} + g_idx];
              for (int m = 0; m < mc; ++m) {{
                  int mcol = {off_kmup} + meta_ints[{m_upcol} + ms + m] * N_TE;
                  int sidx = meta_ints[{m_upsi} + ms + m];
                  float kv = gas_tables[mcol + i_11] * w_11 + gas_tables[mcol + i_01] * w_01
                           + gas_tables[mcol + i_10] * w_10 + gas_tables[mcol + i_00] * w_00;
                  if (kv > 0.0f) min_acc += kv * cell_flts[(f_sc_base + sidx) * ncell + cell];
              }}
          }}
          out_tau = min_acc + tau_tot;
      }};

      auto eval_lw_cell = [](float tg, float lsb, float lst,
                             float tc, float sc, float gc,
                             float ta, float sa, float ga,
                             bool use_c, bool use_a, bool want_su,
                             thread float& td, thread float& rd,
                             thread float& su_cell, thread float& sd_cell) {{
          float tau = tg, ssa = 0.0f, asy = 0.0f;
          if (use_c) {{
              float t_tot = tau + tc;
              float su = tc * sc;
              asy = (su * gc) / metal::max(su, 1e-6f);
              ssa = su / metal::max(t_tot, 1e-6f);
              tau = t_tot;
          }}
          if (use_a) {{
              float t_tot = tau + ta;
              float su1 = tau * ssa, su2 = ta * sa;
              float su = su1 + su2;
              asy = (su1 * asy + su2 * ga) / metal::max(su, 1e-6f);
              ssa = su / metal::max(t_tot, 1e-6f);
              tau = t_tot;
          }}
          tau = metal::max(tau, 0.0f);
          if (ssa == 0.0f) {{
              float x = 1.66f * tau;
              float e1 = metal::exp(-x);
              float u = (x < 1e-3f) ? (x * (1.0f - x * (0.5f - x * 0.16666667f))) : (1.0f - e1);
              float gmt = (x < 0.25f)
                  ? x * (0.5f + x * (-0.33333333f + x * (0.125f + x * (-0.03333333f + x * 0.00694444f))))
                  : (u / x - e1);
              rd = 0.0f;
              td = e1;
              float dsrc = lsb - lst;
              su_cell = want_su ? (3.141592653589793f * (lst * u + dsrc * gmt)) : 0.0f;
              sd_cell = 3.141592653589793f * (lsb * u - dsrc * gmt);
              return;
          }}
          float g1 = 1.66f * (1.0f - 0.5f * ssa * (1.0f + asy));
          float g2 = 0.83f * ssa * (1.0f - asy);
          float gsum = metal::max(g1 + g2, 1.1920929e-7f);
          float gdiff = g1 - g2;
          float k2 = metal::max((g1 + g2) * gdiff, 0.0f);
          float x = metal::sqrt(k2) * tau;
          float e1 = metal::exp(-x);
          float u = (x < 1e-3f) ? (x * (1.0f - x * (0.5f - x * 0.16666667f))) : (1.0f - e1);
          float h_e = (x < 1e-2f) ? (1.0f - x * (0.5f - x * (0.16666667f - x * 0.04166667f))) : (u / x);
          float s_e = h_e * (1.0f - 0.5f * u);
          float c_e = 1.0f - u + 0.5f * u * u;
          float se_m_e1 = (x < 0.25f)
              ? (x * x) * (0.16666667f + x * (-0.16666667f + x * (0.09166667f + x * (-0.03611111f + x * 0.01130952f))))
              : (s_e - e1);
          float inv_d = 1.0f / (c_e + g1 * tau * s_e);
          float hk = 0.5f * k2 * tau * h_e * h_e;
          rd = (g2 * tau * s_e) * inv_d;
          td = e1 * inv_d;
          float omrt = (tau * (hk + gdiff * s_e)) * inv_d;
          float gmt = (hk / gsum + se_m_e1) * inv_d;
          float dsrc = lsb - lst;
          su_cell = want_su ? (3.141592653589793f * (lst * omrt + dsrc * gmt)) : 0.0f;
          sd_cell = 3.141592653589793f * (lsb * omrt - dsrc * gmt);
      }};

      threadgroup float sh[K_TILE][G_BLOCK][2 * NP][33];
      for (int c_base = 0; c_base < NC; c_base += GRID_COLS) {{
      uint c = uint(c_base) + gid_x;
      float sfc_e = (int(c) < NC) ? bc_cols[0 * NC + int(c)] : 0.0f;
      float sfc_r = 1.0f - sfc_e;
      float toa_d = (int(c) < NC) ? bc_cols[1 * NC + int(c)] : 0.0f;

      for (int cg = 0; cg < N_GCHUNKS; ++cg) {{
          int g = cg * G_BLOCK + int(ty);
          bool valid = (int(c) < NC) && (g < NG);
          int bnd0 = valid ? meta_ints[{m_g2b} + g] : 0;
          int grp0 = valid ? meta_ints[{m_g2grp} + g] : 0;

          float cur_alb[NP];
          float cur_em[NP];
          #pragma clang loop unroll(full)
          for (int p = 0; p < NP; ++p) {{ cur_alb[p] = 0.0f; cur_em[p] = 0.0f; }}

          int k_first = NZ;
          if (valid) {{
              float pf_prev = 0.0f, pf_curr = 0.0f, next_tau_gas = 0.0f;
              eval_lw_gas(0, grp0, g, c, false, next_tau_gas, pf_prev);
              eval_lw_gas(1, grp0, g, c, true, next_tau_gas, pf_curr);
              float em0 = 3.141592653589793f * sfc_e * (pf_curr * b_sfc[bnd0 * NC + int(c)]);
              #pragma clang loop unroll(full)
              for (int p = 0; p < NP; ++p) {{ cur_alb[p] = sfc_r; cur_em[p] = em0; }}

              for (int k = 0; k < NZ; ++k) {{
                  float pf_next = 0.0f, tau_next = 0.0f;
                  eval_lw_gas(k + 2, grp0, g, c, (k + 1) < NZ, tau_next, pf_next);

                  int idx_kbc = (k * NB + bnd0) * NC + int(c);
                  int idx_kgc = (k * NG + g) * NC + int(c);
                  float bf_b = b_face[idx_kbc];
                  float bf_t = b_face[idx_kbc + NB * NC];
                  float prod_b = (pf_curr * bf_b) * (pf_prev * bf_b);
                  float prod_t = (pf_next * bf_t) * (pf_curr * bf_t);
                  float lsb = prod_b > 0.0f ? metal::sqrt(prod_b) : 0.0f;
                  float lst = prod_t > 0.0f ? metal::sqrt(prod_t) : 0.0f;

                  float tg = next_tau_gas;
                  pf_prev = pf_curr;
                  pf_curr = pf_next;
                  next_tau_gas = tau_next;

                  bool m_on = (!HAS_MASK) || (mask_lw[idx_kgc] != 0);
                  if (m_on && k_first == NZ) {{
                      #pragma clang loop unroll(full)
                      for (int p = 0; p < NP; ++p) {{
                          if (!IS_BASE[p]) {{
                              int q = CLR_IDX[p];
                              cur_alb[p] = cur_alb[q];
                              cur_em[p]  = cur_em[q];
                          }}
                      }}
                      k_first = k;
                  }}

                  float tc = 0.0f, sc = 0.0f, gc = 0.0f;
                  if (HAS_CLD_BUF && m_on) {{
                      tc = cld_props[idx_kbc];
                      sc = cld_props[idx_kbc + NZ * NB * NC];
                      gc = cld_props[idx_kbc + 2 * NZ * NB * NC];
                  }}
                  float ta = 0.0f, sa = 0.0f, ga = 0.0f;
                  if (HAS_AER_BUF) {{
                      int idx_bkc = (bnd0 * NZ + k) * NC + int(c);
                      ta = aer_od[idx_bkc];
                      sa = aer_ssa[idx_bkc];
                      ga = aer_asy[idx_bkc];
                  }}

                  int last_st = -1;
                  bool has_st0 = false;
                  float td = 0.0f, rd = 0.0f, su_cell = 0.0f, sd_cell = 0.0f;
                  float td0 = 0.0f, rd0 = 0.0f, su0 = 0.0f, sd0 = 0.0f;
                  if (k < k_first) {{
                      #pragma clang loop unroll(full)
                      for (int p = 0; p < NP; ++p) {{
                          if (IS_BASE[p]) {{
                              bool uc = USE_CLD[p] && m_on;
                              bool ua = USE_AER[p] && (ta > 0.0f || (uc && tc * sc < 1e-6f && tc * sc > 0.0f));
                              int st = (int(uc) << 1) | int(ua);
                              if (st == 0 && has_st0) {{
                                  td = td0; rd = rd0; su_cell = su0; sd_cell = sd0;
                                  last_st = 0;
                              }} else if (st != last_st) {{
                                  eval_lw_cell(tg, lsb, lst, tc, sc, gc, ta, sa, ga, uc, ua, true,
                                               td, rd, su_cell, sd_cell);
                                  last_st = st;
                                  if (st == 0) {{
                                      td0 = td; rd0 = rd; su0 = su_cell; sd0 = sd_cell;
                                      has_st0 = true;
                                  }}
                              }}
                              float albb = cur_alb[p];
                              float emb  = cur_em[p];
                              float beta = (rd == 0.0f) ? 1.0f : (1.0f / (1.0f - rd * albb));
                              float t_eff = td * beta;
                              float s_eff = (rd * emb + sd_cell) * beta;
                              ws_buf[ws_off(4 * p + 0, k)] = albb;
                              ws_buf[ws_off(4 * p + 1, k)] = emb;
                              ws_buf[ws_off(4 * p + 2, k)] = t_eff;
                              ws_buf[ws_off(4 * p + 3, k)] = s_eff;
                              cur_em[p]  = su_cell + t_eff * (emb + sd_cell * albb);
                              cur_alb[p] = rd + td * t_eff * albb;
                          }}
                      }}
                  }} else {{
                      #pragma clang loop unroll(full)
                      for (int p = 0; p < NP; ++p) {{
                          bool uc = USE_CLD[p] && m_on;
                          bool ua = USE_AER[p] && (ta > 0.0f || (uc && tc * sc < 1e-6f && tc * sc > 0.0f));
                          int st = (int(uc) << 1) | int(ua);
                          if (st == 0 && has_st0) {{
                              td = td0; rd = rd0; su_cell = su0; sd_cell = sd0;
                              last_st = 0;
                          }} else if (st != last_st) {{
                              eval_lw_cell(tg, lsb, lst, tc, sc, gc, ta, sa, ga, uc, ua, true,
                                           td, rd, su_cell, sd_cell);
                              last_st = st;
                              if (st == 0) {{
                                  td0 = td; rd0 = rd; su0 = su_cell; sd0 = sd_cell;
                                  has_st0 = true;
                              }}
                          }}
                          float albb = cur_alb[p];
                          float emb  = cur_em[p];
                          float beta = (rd == 0.0f) ? 1.0f : (1.0f / (1.0f - rd * albb));
                          float t_eff = td * beta;
                          float s_eff = (rd * emb + sd_cell) * beta;
                          ws_buf[ws_off(4 * p + 0, k)] = albb;
                          ws_buf[ws_off(4 * p + 1, k)] = emb;
                          ws_buf[ws_off(4 * p + 2, k)] = t_eff;
                          ws_buf[ws_off(4 * p + 3, k)] = s_eff;
                          cur_em[p]  = su_cell + t_eff * (emb + sd_cell * albb);
                          cur_alb[p] = rd + td * t_eff * albb;
                      }}
                  }}
              }}
              if (k_first == NZ) {{
                  #pragma clang loop unroll(full)
                  for (int p = 0; p < NP; ++p) {{
                      if (!IS_BASE[p]) {{
                          int q = CLR_IDX[p];
                          cur_alb[p] = cur_alb[q];
                          cur_em[p]  = cur_em[q];
                      }}
                  }}
              }}
          }}

          float fd[NP];
          #pragma clang loop unroll(full)
          for (int p = 0; p < NP; ++p) {{
              fd[p] = toa_d;
              sh[0][ty][2 * p + 0][tx] = valid ? (toa_d * cur_alb[p] + cur_em[p]) : 0.0f;
              sh[0][ty][2 * p + 1][tx] = valid ? toa_d : 0.0f;
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (int(c) < NC) {{
              for (int m = int(ty); m < 2 * NP; m += G_BLOCK) {{
                  float acc = 0.0f;
                  #pragma clang loop unroll(full)
                  for (int j = 0; j < G_BLOCK; ++j) acc += sh[0][j][m][tx];
                  int out_idx = (m * (NZ + 1) + NZ) * NC + int(c);
                  if (cg == 0) flux_tot[out_idx] = acc;
                  else flux_tot[out_idx] += acc;
              }}
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (int k_base = NZ - 1; k_base >= 0; k_base -= K_TILE) {{
              int tile_len = metal::min(K_TILE, k_base + 1);
              for (int kt = 0; kt < tile_len; ++kt) {{
                  int k = k_base - kt;
                  if (valid) {{
                      if (k_first == NZ) {{
                          float fu_b[NP];
                          float fd_b[NP];
                          #pragma clang loop unroll(full)
                          for (int p = 0; p < NP; ++p) {{
                              if (IS_BASE[p]) {{
                                  float albb  = ws_buf[ws_off(4 * p + 0, k)];
                                  float emb   = ws_buf[ws_off(4 * p + 1, k)];
                                  float t_eff = ws_buf[ws_off(4 * p + 2, k)];
                                  float s_eff = ws_buf[ws_off(4 * p + 3, k)];
                                  fd[p] = metal::fma(t_eff, fd[p], s_eff);
                                  fu_b[p] = metal::fma(fd[p], albb, emb);
                                  fd_b[p] = fd[p];
                              }} else {{
                                  fu_b[p] = 0.0f;
                                  fd_b[p] = 0.0f;
                              }}
                          }}
                          #pragma clang loop unroll(full)
                          for (int p = 0; p < NP; ++p) {{
                              int q = CLR_IDX[p];
                              sh[kt][ty][2 * p + 0][tx] = fu_b[q];
                              sh[kt][ty][2 * p + 1][tx] = fd_b[q];
                          }}
                      }} else if (k < k_first) {{
                          float albb_b[NP];
                          float emb_b[NP];
                          float teff_b[NP];
                          float seff_b[NP];
                          #pragma clang loop unroll(full)
                          for (int p = 0; p < NP; ++p) {{
                              if (IS_BASE[p]) {{
                                  albb_b[p] = ws_buf[ws_off(4 * p + 0, k)];
                                  emb_b[p]  = ws_buf[ws_off(4 * p + 1, k)];
                                  teff_b[p] = ws_buf[ws_off(4 * p + 2, k)];
                                  seff_b[p] = ws_buf[ws_off(4 * p + 3, k)];
                              }} else {{
                                  albb_b[p] = 0.0f;
                                  emb_b[p]  = 0.0f;
                                  teff_b[p] = 0.0f;
                                  seff_b[p] = 0.0f;
                              }}
                          }}
                          #pragma clang loop unroll(full)
                          for (int p = 0; p < NP; ++p) {{
                              int q = CLR_IDX[p];
                              fd[p] = metal::fma(teff_b[q], fd[p], seff_b[q]);
                              sh[kt][ty][2 * p + 0][tx] = metal::fma(fd[p], albb_b[q], emb_b[q]);
                              sh[kt][ty][2 * p + 1][tx] = fd[p];
                          }}
                      }} else {{
                          #pragma clang loop unroll(full)
                          for (int p = 0; p < NP; ++p) {{
                              float albb  = ws_buf[ws_off(4 * p + 0, k)];
                              float emb   = ws_buf[ws_off(4 * p + 1, k)];
                              float t_eff = ws_buf[ws_off(4 * p + 2, k)];
                              float s_eff = ws_buf[ws_off(4 * p + 3, k)];
                              fd[p] = metal::fma(t_eff, fd[p], s_eff);
                              sh[kt][ty][2 * p + 0][tx] = metal::fma(fd[p], albb, emb);
                              sh[kt][ty][2 * p + 1][tx] = fd[p];
                          }}
                      }}
                  }} else {{
                      #pragma clang loop unroll(full)
                      for (int p = 0; p < NP; ++p) {{
                          sh[kt][ty][2 * p + 0][tx] = 0.0f;
                          sh[kt][ty][2 * p + 1][tx] = 0.0f;
                      }}
                  }}
              }}
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (int(c) < NC) {{
                  for (int kt = 0; kt < tile_len; ++kt) {{
                      int k = k_base - kt;
                      for (int m = int(ty); m < 2 * NP; m += G_BLOCK) {{
                          float acc = 0.0f;
                          #pragma clang loop unroll(full)
                          for (int j = 0; j < G_BLOCK; ++j) acc += sh[kt][j][m][tx];
                          int out_idx = (m * (NZ + 1) + k) * NC + int(c);
                          if (cg == 0) flux_tot[out_idx] = acc;
                          else flux_tot[out_idx] += acc;
                      }}
                  }}
              }}
              threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
      }}
      }}
  """

  ps_tag = abs(hash(prob_specs)) & 0xFFFFF
  kern = mx.fast.metal_kernel(
      name=f"rrtmgp_lw_zc_v8_{nz}_{n_gpt}_{n_probs}_{has_mask}_{int(any_cld)}_{int(any_aer)}_{ps_tag}",
      input_names=[
          "nc_arr", "cell_ints", "cell_flts", "gas_tables", "meta_ints",
          "b_face", "b_sfc", "cld_props", "aer_od", "aer_ssa", "aer_asy",
          "mask_lw", "bc_cols",
      ],
      output_names=["flux_tot", "ws_buf"],
      header=lw_hdr,
      source=src,
  )
  _COMPILED_KERNELS[key] = kern
  return kern


def _get_sw_kernel(
    plan: dict[str, Any], nz: int, has_mask: int, prob_specs: tuple[tuple[bool, bool], ...]
):
  """Compile (or fetch cached) coalesced-workspace fused SW Metal kernel."""
  n_gpt = plan["n_gpt"]
  n_bnd = plan["n_bnd"]
  n_t, n_p, n_eta, n_grp = plan["n_t"], plan["n_p"], plan["n_eta"], plan["n_grp"]
  table_offs = plan["table_offs"]
  meta_offs = plan["meta_offs"]
  g_block = 8
  n_probs = len(prob_specs)
  k_tile = 1 if n_probs > 2 else 2
  n_gchunks = (n_gpt + g_block - 1) // g_block
  key = (
      "sw_ws_v8", nz, n_gpt, n_bnd, n_t, n_p, n_eta, n_grp,
      has_mask, prob_specs, table_offs, meta_offs, g_block, k_tile,
  )
  if key in _COMPILED_KERNELS:
    return _COMPILED_KERNELS[key]
  clr_indices = tuple(
      prob_specs.index((False, u[1])) if (False, u[1]) in prob_specs else idx
      for idx, u in enumerate(prob_specs)
  )
  use_cld_arr = "{" + ", ".join("true" if u[0] else "false" for u in prob_specs) + "}"
  use_aer_arr = "{" + ", ".join("true" if u[1] else "false" for u in prob_specs) + "}"
  clr_idx_arr = "{" + ", ".join(str(idx) for idx in clr_indices) + "}"
  is_base_arr = "{" + ", ".join(
      "true" if clr_indices[idx] == idx else "false" for idx in range(n_probs)
  ) + "}"
  off_kmaj, off_sec, off_kmlo, off_kmup = table_offs
  (
      m_g2b, m_g2grp, m_los, m_loc, m_ups, m_upc,
      m_locol, m_losi, m_upcol, m_upsi,
  ) = meta_offs
  any_cld = any(u[0] for u in prob_specs)
  any_aer = any(u[1] for u in prob_specs)

  sw_hdr = f"""
      constant bool USE_CLD[{n_probs}] = {use_cld_arr};
      constant bool USE_AER[{n_probs}] = {use_aer_arr};
      constant int CLR_IDX[{n_probs}] = {clr_idx_arr};
      constant bool IS_BASE[{n_probs}] = {is_base_arr};
  """

  src = f"""
      uint gid_x = thread_position_in_grid.x;
      uint tx = thread_position_in_threadgroup.x;
      uint ty = thread_position_in_threadgroup.y;

      const int NZ = {nz};
      const int NG = {n_gpt};
      const int NB = {n_bnd};
      const int NP = {n_probs};
      const int G_BLOCK = {g_block};
      const int N_GCHUNKS = {n_gchunks};
      const int K_TILE = {k_tile};
      const int N_P = {n_p};
      const int N_ETA = {n_eta};
      const int N_TPE = {n_t * n_p * n_eta};
      const int N_TE = {n_t * n_eta};
      const int N_GRP = {n_grp};
      const bool HAS_MASK = {"true" if has_mask else "false"};
      const bool HAS_CLD_BUF = {"true" if any_cld else "false"};
      const bool HAS_AER_BUF = {"true" if any_aer else "false"};

      int NC = nc_arr[0];
      int GRID_COLS = nc_arr[1];
      int N_DAY = nc_arr[2];
      int ncell = NZ * NC;
      int ws_k_stride = GRID_COLS;
      int ws_slot_stride = G_BLOCK * NZ * GRID_COLS;

      auto ws_off = [&](int slot, int k) -> int {{
          return slot * ws_slot_stride + (int(ty) * NZ + k) * ws_k_stride + int(gid_x);
      }};

      auto expm1_neg_poly6 = [](float z) -> float {{
          return z * (1.0f + z * (0.5f + z * (0.16666667f + z * (
              0.041666668f + z * (0.0083333338f + z * 0.0013888889f)))));
      }};

      auto eval_sw_gas = [&](int k, int grp, int g_idx, uint col,
                             thread float& out_tau_abs, thread float& out_rayl) {{
          int cell = k * NC + int(col);
          int tropo = cell_ints[0 * ncell + cell];
          int ti0   = cell_ints[1 * ncell + cell];
          int pi0   = cell_ints[2 * ncell + cell];
          int ei_t0 = cell_ints[(3 + grp * 2 + 0) * ncell + cell];
          int ei_t1 = cell_ints[(3 + grp * 2 + 1) * ncell + cell];

          float tw1  = cell_flts[0 * ncell + cell];
          float pw1  = cell_flts[1 * ncell + cell];
          float mcm  = cell_flts[2 * ncell + cell];
          float rmul = cell_flts[3 * ncell + cell];
          int f_eta = 4 + grp * 4;
          float ew1_t0 = cell_flts[(f_eta + 0) * ncell + cell];
          float cm_t0  = cell_flts[(f_eta + 1) * ncell + cell];
          float ew1_t1 = cell_flts[(f_eta + 2) * ncell + cell];
          float cm_t1  = cell_flts[(f_eta + 3) * ncell + cell];

          float tw0 = 1.0f - tw1, pw0 = 1.0f - pw1;
          float ew0_t0 = 1.0f - ew1_t0, ew0_t1 = 1.0f - ew1_t1;

          int base_kmaj = {off_kmaj} + g_idx * N_TPE;
          float maj_acc = 0.0f;
          #pragma clang loop unroll(full)
          for (int es = 0; es < 2; ++es) {{
              int de = (es == 0) ? 1 : 0;
              float eu_t1 = (es == 0) ? ew1_t1 : ew0_t1;
              float eu_t0 = (es == 0) ? ew1_t0 : ew0_t0;
              #pragma clang loop unroll(full)
              for (int ps = 0; ps < 2; ++ps) {{
                  int pi = pi0 + ((ps == 0) ? 1 : 0);
                  float pw = (ps == 0) ? pw1 : pw0;
                  {{
                      int fidx = ((ti0 + 1) * N_P + pi) * N_ETA + (ei_t1 + de);
                      maj_acc += gas_tables[base_kmaj + fidx] * ((tw1 * pw) * (eu_t1 * cm_t1));
                  }}
                  {{
                      int fidx = (ti0 * N_P + pi) * N_ETA + (ei_t0 + de);
                      maj_acc += gas_tables[base_kmaj + fidx] * ((tw0 * pw) * (eu_t0 * cm_t0));
                  }}
              }}
          }}
          float tau_tot = mcm * (maj_acc < 0.0f ? 0.0f : maj_acc);

          int i_11 = (ti0 + 1) * N_ETA + (ei_t1 + 1);
          int i_01 = ti0 * N_ETA + (ei_t0 + 1);
          int i_10 = (ti0 + 1) * N_ETA + ei_t1;
          int i_00 = ti0 * N_ETA + ei_t0;
          float w_11 = tw1 * ew1_t1, w_01 = tw0 * ew1_t0, w_10 = tw1 * ew0_t1, w_00 = tw0 * ew0_t0;

          int f_sc_base = 4 + N_GRP * 4;
          float min_acc = 0.0f;
          if (tropo == 0) {{
              int ms = meta_ints[{m_los} + g_idx];
              int mc = meta_ints[{m_loc} + g_idx];
              for (int m = 0; m < mc; ++m) {{
                  int mcol = {off_kmlo} + meta_ints[{m_locol} + ms + m] * N_TE;
                  int sidx = meta_ints[{m_losi} + ms + m];
                  float kv = gas_tables[mcol + i_11] * w_11 + gas_tables[mcol + i_01] * w_01
                           + gas_tables[mcol + i_10] * w_10 + gas_tables[mcol + i_00] * w_00;
                  if (kv > 0.0f) min_acc += kv * cell_flts[(f_sc_base + sidx) * ncell + cell];
              }}
          }} else {{
              int ms = meta_ints[{m_ups} + g_idx];
              int mc = meta_ints[{m_upc} + g_idx];
              for (int m = 0; m < mc; ++m) {{
                  int mcol = {off_kmup} + meta_ints[{m_upcol} + ms + m] * N_TE;
                  int sidx = meta_ints[{m_upsi} + ms + m];
                  float kv = gas_tables[mcol + i_11] * w_11 + gas_tables[mcol + i_01] * w_01
                           + gas_tables[mcol + i_10] * w_10 + gas_tables[mcol + i_00] * w_00;
                  if (kv > 0.0f) min_acc += kv * cell_flts[(f_sc_base + sidx) * ncell + cell];
              }}
          }}
          out_tau_abs = min_acc + tau_tot;

          int base_rayl = {off_sec} + g_idx * (2 * N_TE) + tropo * N_TE;
          float rv = gas_tables[base_rayl + i_11] * w_11 + gas_tables[base_rayl + i_01] * w_01
                   + gas_tables[base_rayl + i_10] * w_10 + gas_tables[base_rayl + i_00] * w_00;
          out_rayl = rmul * (rv < 0.0f ? 0.0f : rv);
      }};

      auto eval_sw_cell = [&](float tg_sw, float rayl, float mu0_v, float inv_mu0_v,
                              float tc, float sc, float gc,
                              float ta, float sa, float ga,
                              bool use_c, bool use_a, bool want_rdir,
                              thread float& td, thread float& rd,
                              thread float& r_dir, thread float& t_dir) {{
          float tau = tg_sw;
          float ssa = (tg_sw > 0.0f) ? (rayl / tg_sw) : 0.0f;
          float asy = 0.0f;
          if (use_c) {{
              float t_tot = tau + tc;
              float su1 = tau * ssa, su2 = tc * sc;
              float su = su1 + su2;
              asy = (su2 * gc) / metal::max(su, 1e-6f);
              ssa = su / metal::max(t_tot, 1e-6f);
              tau = t_tot;
          }}
          if (use_a) {{
              float t_tot = tau + ta;
              float su1 = tau * ssa, su2 = ta * sa;
              float su = su1 + su2;
              asy = (su1 * asy + su2 * ga) / metal::max(su, 1e-6f);
              ssa = su / metal::max(t_tot, 1e-6f);
              tau = t_tot;
          }}
          tau = metal::max(tau, 0.0f);

          float g1 = 0.25f * (8.0f - ssa * (5.0f + 3.0f * asy));
          float g2 = 0.75f * ssa * (1.0f - asy);
          float g3 = 0.25f * (2.0f - 3.0f * mu0_v * asy);
          float g4 = 1.0f - g3;
          float a1 = g1 * g4 + g2 * g3;
          float a2_raw = g1 * g3 + g2 * g4;

          float k2 = metal::max((g1 + g2) * (g1 - g2), 0.0f);
          float x2 = k2 * tau * tau;
          if (x2 < 1.0f) {{
              float shc = 1.0f + x2 * (0.16666667f + x2 * (0.0083333338f + x2 * (
                  0.00019841270f + x2 * (2.7557319e-6f + x2 * 2.5052108e-8f))));
              float ch = 1.0f + x2 * (0.5f + x2 * (0.041666668f + x2 * (
                  0.0013888889f + x2 * (2.4801587e-5f + x2 * 2.7557319e-7f))));
              float inv_c = 1.0f / (ch + g1 * tau * shc);
              rd = (g2 * tau * shc) * inv_c;
              td = inv_c;
          }} else {{
              float k_big = metal::sqrt(k2);
              float e1_b = metal::exp(-k_big * tau);
              float e2_b = e1_b * e1_b;
              float a_b = 1.0f - e2_b;
              float inv_d = 1.0f / (k_big * (1.0f + e2_b) + g1 * a_b);
              rd = (g2 * a_b) * inv_d;
              td = (2.0f * k_big * e1_b) * inv_d;
          }}

          float k_dir = metal::sqrt(metal::max(k2, 1.1920929e-7f));
          float x_dir = k_dir * tau;
          float e_kt = metal::exp(-x_dir);
          float tau_mu0 = tau * inv_mu0_v;
          float t0 = metal::exp(-tau_mu0);
          float k_mu = k_dir * mu0_v;
          float opk = 1.0f + k_mu;
          float y2 = -2.0f * x_dir;
          float e2m1 = (y2 > -0.25f) ? expm1_neg_poly6(y2) : (e_kt * e_kt - 1.0f);
          float denom = k_dir * (2.0f + e2m1) - g1 * e2m1;
          float yt = -(x_dir + tau_mu0);
          float etm1 = (yt > -0.25f) ? expm1_neg_poly6(yt) : (e_kt * t0 - 1.0f);
          float e_ktmu = 1.0f + etm1;

          float eta = 1.0f - k_mu * k_mu;
          float tau_p = tau_mu0 / opk;
          float xr = eta * tau_p;
          bool factored = metal::abs(xr) < 1.0f;
          float xf = factored ? xr : 0.0f;
          float phi = 1.0f + xf * (0.5f + xf * (0.16666667f + xf * (0.041666668f + xf * (
              0.0083333338f + xf * (0.0013888889f + xf * (0.00019841270f + xf * (
              2.4801587e-5f + xf * (2.7557319e-6f + xf * 2.7557319e-7f))))))));
          float phi_neg = phi / (1.0f + xf * phi);
          float pair_r = factored ? (tau_p * e_ktmu * phi) : (((1.0f + e2m1) - e_ktmu) / eta);
          float pair_t = factored ? (-e_kt * tau_p * phi_neg) : ((t0 - e_kt) / eta);

          float a2 = a2_raw - k_dir * g3;
          float r_dir_u = (ssa / denom) * (-a2 * (e2m1 / opk + 2.0f * k_mu * pair_r) - 2.0f * k_dir * g3 * etm1 / opk);
          float om_t0 = 1.0f - t0;
          float dr = r_dir_u - om_t0;
          r_dir = metal::max(0.5f * (r_dir_u + om_t0 - metal::sqrt(dr * dr + 1e-10f)), 0.0f);
          float c_coef = a1 + k_dir * g4;
          float d_coef = a1 - k_dir * g4;
          float t_dir_u = (ssa / denom) * (-c_coef * opk * pair_t + d_coef * e_kt * etm1 / opk);
          float cap_t = om_t0 - r_dir;
          float dt = t_dir_u - cap_t;
          t_dir = metal::max(0.5f * (t_dir_u + cap_t - metal::sqrt(dt * dt + 1e-10f)), 0.0f);
          if (!want_rdir) r_dir = 0.0f;
      }};

      for (int ni = N_DAY + int(gid_x); ni < NC; ni += GRID_COLS) {{
          int nc_i = col_perm[ni];
          for (int m = int(ty); m < 2 * NP; m += G_BLOCK) {{
              for (int kf = 0; kf <= NZ; ++kf) {{
                  flux_tot[(m * (NZ + 1) + kf) * NC + nc_i] = 0.0f;
              }}
          }}
          for (int p = int(ty); p < NP; p += G_BLOCK) {{
              dir_sfc_tot[p * NC + nc_i] = 0.0f;
          }}
      }}

      threadgroup float sh[K_TILE][G_BLOCK][2 * NP][33];
      for (int d_base = 0; d_base < N_DAY; d_base += GRID_COLS) {{
      int d_idx = d_base + int(gid_x);
      bool has_col = (d_idx < N_DAY);
      uint c = has_col ? uint(col_perm[d_idx]) : 0u;
      float mu0 = has_col ? bc_cols[0 * NC + int(c)] : 1.0f;
      float irr = has_col ? bc_cols[1 * NC + int(c)] : 0.0f;
      float inv_mu0 = 1.0f / mu0;

      float dir_sfc_acc[NP];
      #pragma clang loop unroll(full)
      for (int p = 0; p < NP; ++p) dir_sfc_acc[p] = 0.0f;

      for (int cg = 0; cg < N_GCHUNKS; ++cg) {{
          int g = cg * G_BLOCK + int(ty);
          bool valid = has_col && (g < NG);
          int bnd0 = valid ? meta_ints[{m_g2b} + g] : 0;
          int grp0 = valid ? meta_ints[{m_g2grp} + g] : 0;
          float sfrac = valid ? solar_frac[g] : 0.0f;
          float f_dir_toa = irr * sfrac * mu0;

          float f_dir[NP];
          float cur_alb[NP];
          float cur_em[NP];
          #pragma clang loop unroll(full)
          for (int p = 0; p < NP; ++p) {{
              f_dir[p] = f_dir_toa;
              cur_alb[p] = 0.0f;
              cur_em[p] = 0.0f;
          }}

          bool sub_cld = false;
          // Pass 1 (downward k = NZ-1 .. 0): evaluate gas optics once + direct beam
          if (valid) {{
              for (int k = NZ - 1; k >= 0; --k) {{
                  float tau_abs = 0.0f, rayl = 0.0f;
                  eval_sw_gas(k, grp0, g, c, tau_abs, rayl);
                  float tg_sw = tau_abs + rayl;
                  ws_buf[ws_off(NP + 0, k)] = tg_sw;
                  ws_buf[ws_off(NP + 1, k)] = rayl;

                  int idx_kbc = (k * NB + bnd0) * NC + int(c);
                  int idx_bkc = (bnd0 * NZ + k) * NC + int(c);
                  int idx_kgc = (k * NG + g) * NC + int(c);
                  bool m_on = (!HAS_MASK) || (mask_sw[idx_kgc] != 0);
                  if (m_on) sub_cld = true;
                  float tc = (HAS_CLD_BUF && m_on) ? cld_props[idx_kbc] : 0.0f;
                  float ta = HAS_AER_BUF ? aer_od[idx_bkc] : 0.0f;

                  int last_st = -1;
                  bool has_t0_0 = false;
                  float t0 = 1.0f, t0_0 = 1.0f;
                  #pragma clang loop unroll(full)
                  for (int p = 0; p < NP; ++p) {{
                      bool uc = USE_CLD[p] && m_on;
                      bool ua = USE_AER[p] && (ta > 0.0f);
                      int st = (int(uc) << 1) | int(ua);
                      if (st == 0 && has_t0_0) {{
                          t0 = t0_0;
                          last_st = 0;
                      }} else if (st != last_st) {{
                          float tau = metal::max(tg_sw + (uc ? tc : 0.0f) + (ua ? ta : 0.0f), 0.0f);
                          t0 = metal::exp(-tau * inv_mu0);
                          last_st = st;
                          if (st == 0) {{ t0_0 = t0; has_t0_0 = true; }}
                      }}
                      ws_buf[ws_off(p, k)] = f_dir[p];
                      f_dir[p] = t0 * f_dir[p];
                  }}
              }}

              #pragma clang loop unroll(full)
              for (int p = 0; p < NP; ++p) {{
                  dir_sfc_acc[p] += f_dir[p];
              }}

              // Pass 2 (upward k = 0 .. NZ-1): Shonk-Hogan albedo & upward emission
              float adir = sfc_alb_bnd[(0 * NB + bnd0) * NC + int(c)];
              float adif = sfc_alb_bnd[(1 * NB + bnd0) * NC + int(c)];
              #pragma clang loop unroll(full)
              for (int p = 0; p < NP; ++p) {{
                  cur_alb[p] = adif;
                  cur_em[p]  = adir * f_dir[p];
              }}
              if (!sub_cld) {{
                  for (int k = 0; k < NZ; ++k) {{
                      int idx_bkc = (bnd0 * NZ + k) * NC + int(c);
                      float ta = 0.0f, sa = 0.0f, ga = 0.0f;
                      if (HAS_AER_BUF) {{
                          ta = aer_od[idx_bkc];
                          sa = aer_ssa[idx_bkc];
                          ga = aer_asy[idx_bkc];
                      }}
                      float tg_sw = ws_buf[ws_off(NP + 0, k)];
                      float rayl  = ws_buf[ws_off(NP + 1, k)];
                      int last_st = -1;
                      bool has_st0 = false;
                      float td = 0.0f, rd = 0.0f, r_dir = 0.0f, t_dir = 0.0f;
                      float td0 = 0.0f, rd0 = 0.0f, rdir0 = 0.0f, tdir0 = 0.0f;
                      #pragma clang loop unroll(full)
                      for (int p = 0; p < NP; ++p) {{
                          if (IS_BASE[p]) {{
                              bool ua = USE_AER[p] && (ta > 0.0f || (tg_sw < 1e-6f && tg_sw > 0.0f));
                              int st = int(ua);
                              if (st == 0 && has_st0) {{
                                  td = td0; rd = rd0; r_dir = rdir0; t_dir = tdir0;
                                  last_st = 0;
                              }} else if (st != last_st) {{
                                  eval_sw_cell(tg_sw, rayl, mu0, inv_mu0, 0.0f, 0.0f, 0.0f, ta, sa, ga, false, ua, true,
                                               td, rd, r_dir, t_dir);
                                  last_st = st;
                                  if (st == 0) {{
                                      td0 = td; rd0 = rd; rdir0 = r_dir; tdir0 = t_dir;
                                      has_st0 = true;
                                  }}
                              }}
                              float albb  = cur_alb[p];
                              float emb   = cur_em[p];
                              float f_top = ws_buf[ws_off(p, k)];
                              float su    = r_dir * f_top;
                              float sd    = t_dir * f_top;
                              float beta  = 1.0f / (1.0f - rd * albb);
                              float t_eff = td * beta;
                              float s_eff = (rd * emb + sd) * beta;
                              ws_buf[ws_off(NP + 4 * p + 0, k)] = albb;
                              ws_buf[ws_off(NP + 4 * p + 1, k)] = emb;
                              ws_buf[ws_off(NP + 4 * p + 2, k)] = t_eff;
                              ws_buf[ws_off(NP + 4 * p + 3, k)] = s_eff;
                              cur_em[p]  = su + t_eff * (emb + sd * albb);
                              cur_alb[p] = rd + td * t_eff * albb;
                          }}
                      }}
                  }}
                  #pragma clang loop unroll(full)
                  for (int p = 0; p < NP; ++p) {{
                      if (!IS_BASE[p]) {{
                          int q = CLR_IDX[p];
                          cur_alb[p] = cur_alb[q];
                          cur_em[p]  = cur_em[q];
                      }}
                  }}
              }} else {{
                  for (int k = 0; k < NZ; ++k) {{
                      int idx_kbc = (k * NB + bnd0) * NC + int(c);
                      int idx_kgc = (k * NG + g) * NC + int(c);
                      bool m_on = (!HAS_MASK) || (mask_sw[idx_kgc] != 0);
                      float tc = 0.0f, sc = 0.0f, gc = 0.0f;
                      if (HAS_CLD_BUF && m_on) {{
                          tc = cld_props[idx_kbc];
                          sc = cld_props[idx_kbc + NZ * NB * NC];
                          gc = cld_props[idx_kbc + 2 * NZ * NB * NC];
                      }}
                      float ta = 0.0f, sa = 0.0f, ga = 0.0f;
                      if (HAS_AER_BUF) {{
                          int idx_bkc = (bnd0 * NZ + k) * NC + int(c);
                          ta = aer_od[idx_bkc];
                          sa = aer_ssa[idx_bkc];
                          ga = aer_asy[idx_bkc];
                      }}
                      float tg_sw = ws_buf[ws_off(NP + 0, k)];
                      float rayl  = ws_buf[ws_off(NP + 1, k)];
                      int last_st = -1;
                      bool has_st0 = false;
                      float td = 0.0f, rd = 0.0f, r_dir = 0.0f, t_dir = 0.0f;
                      float td0 = 0.0f, rd0 = 0.0f, rdir0 = 0.0f, tdir0 = 0.0f;
                      #pragma clang loop unroll(full)
                      for (int p = 0; p < NP; ++p) {{
                          bool uc = USE_CLD[p] && m_on;
                          bool ua = USE_AER[p] && (
                              ta > 0.0f
                              || (uc ? (tc * sc < 1e-6f && tc * sc > 0.0f) : (tg_sw < 1e-6f && tg_sw > 0.0f))
                          );
                          int st = (int(uc) << 1) | int(ua);
                          if (st == 0 && has_st0) {{
                              td = td0; rd = rd0; r_dir = rdir0; t_dir = tdir0;
                              last_st = 0;
                          }} else if (st != last_st) {{
                              eval_sw_cell(tg_sw, rayl, mu0, inv_mu0, tc, sc, gc, ta, sa, ga, uc, ua, true,
                                           td, rd, r_dir, t_dir);
                              last_st = st;
                              if (st == 0) {{
                                  td0 = td; rd0 = rd; rdir0 = r_dir; tdir0 = t_dir;
                                  has_st0 = true;
                              }}
                          }}
                          float albb  = cur_alb[p];
                          float emb   = cur_em[p];
                          float f_top = ws_buf[ws_off(p, k)];
                          float su    = r_dir * f_top;
                          float sd    = t_dir * f_top;
                          float beta  = 1.0f / (1.0f - rd * albb);
                          float t_eff = td * beta;
                          float s_eff = (rd * emb + sd) * beta;
                          ws_buf[ws_off(NP + 4 * p + 0, k)] = albb;
                          ws_buf[ws_off(NP + 4 * p + 1, k)] = emb;
                          ws_buf[ws_off(NP + 4 * p + 2, k)] = t_eff;
                          ws_buf[ws_off(NP + 4 * p + 3, k)] = s_eff;
                          cur_em[p]  = su + t_eff * (emb + sd * albb);
                          cur_alb[p] = rd + td * t_eff * albb;
                      }}
                  }}
              }}
          }}

          // Pass 3 (downward k = NZ .. 0): diffuse downward + direct beam + spectral sum
          float fd[NP];
          #pragma clang loop unroll(full)
          for (int p = 0; p < NP; ++p) {{
              fd[p] = 0.0f;
              sh[0][ty][2 * p + 0][tx] = valid ? cur_em[p] : 0.0f;
              sh[0][ty][2 * p + 1][tx] = valid ? f_dir_toa : 0.0f;
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (has_col) {{
              for (int m = int(ty); m < 2 * NP; m += G_BLOCK) {{
                  float acc = 0.0f;
                  #pragma clang loop unroll(full)
                  for (int j = 0; j < G_BLOCK; ++j) acc += sh[0][j][m][tx];
                  int out_idx = (m * (NZ + 1) + NZ) * NC + int(c);
                  if (cg == 0) flux_tot[out_idx] = acc;
                  else flux_tot[out_idx] += acc;
              }}
          }}
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (int k_base = NZ - 1; k_base >= 0; k_base -= K_TILE) {{
              int tile_len = metal::min(K_TILE, k_base + 1);
              for (int kt = 0; kt < tile_len; ++kt) {{
                  int k = k_base - kt;
                  if (valid) {{
                      if (!sub_cld) {{
                          float fu_b[NP];
                          float fd_b[NP];
                          #pragma clang loop unroll(full)
                          for (int p = 0; p < NP; ++p) {{
                              if (IS_BASE[p]) {{
                                  float f_bot = (k > 0) ? ws_buf[ws_off(p, k - 1)] : f_dir[p];
                                  float albb  = ws_buf[ws_off(NP + 4 * p + 0, k)];
                                  float emb   = ws_buf[ws_off(NP + 4 * p + 1, k)];
                                  float t_eff = ws_buf[ws_off(NP + 4 * p + 2, k)];
                                  float s_eff = ws_buf[ws_off(NP + 4 * p + 3, k)];
                                  fd[p] = metal::fma(t_eff, fd[p], s_eff);
                                  fu_b[p] = metal::fma(fd[p], albb, emb);
                                  fd_b[p] = fd[p] + f_bot;
                              }} else {{
                                  fu_b[p] = 0.0f;
                                  fd_b[p] = 0.0f;
                              }}
                          }}
                          #pragma clang loop unroll(full)
                          for (int p = 0; p < NP; ++p) {{
                              int q = CLR_IDX[p];
                              sh[kt][ty][2 * p + 0][tx] = fu_b[q];
                              sh[kt][ty][2 * p + 1][tx] = fd_b[q];
                          }}
                      }} else {{
                          #pragma clang loop unroll(full)
                          for (int p = 0; p < NP; ++p) {{
                              float f_bot = (k > 0) ? ws_buf[ws_off(p, k - 1)] : f_dir[p];
                              float albb  = ws_buf[ws_off(NP + 4 * p + 0, k)];
                              float emb   = ws_buf[ws_off(NP + 4 * p + 1, k)];
                              float t_eff = ws_buf[ws_off(NP + 4 * p + 2, k)];
                              float s_eff = ws_buf[ws_off(NP + 4 * p + 3, k)];
                              fd[p] = metal::fma(t_eff, fd[p], s_eff);
                              sh[kt][ty][2 * p + 0][tx] = metal::fma(fd[p], albb, emb);
                              sh[kt][ty][2 * p + 1][tx] = fd[p] + f_bot;
                          }}
                      }}
                  }} else {{
                      #pragma clang loop unroll(full)
                      for (int p = 0; p < NP; ++p) {{
                          sh[kt][ty][2 * p + 0][tx] = 0.0f;
                          sh[kt][ty][2 * p + 1][tx] = 0.0f;
                      }}
                  }}
              }}
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (has_col) {{
                  for (int kt = 0; kt < tile_len; ++kt) {{
                      int k = k_base - kt;
                      for (int m = int(ty); m < 2 * NP; m += G_BLOCK) {{
                          float acc = 0.0f;
                          #pragma clang loop unroll(full)
                          for (int j = 0; j < G_BLOCK; ++j) acc += sh[kt][j][m][tx];
                          int out_idx = (m * (NZ + 1) + k) * NC + int(c);
                          if (cg == 0) flux_tot[out_idx] = acc;
                          else flux_tot[out_idx] += acc;
                      }}
                  }}
              }}
              threadgroup_barrier(mem_flags::mem_threadgroup);
          }}
      }}

      // Final reduction of register-accumulated direct surface flux across ty = 0..G_BLOCK-1
      #pragma clang loop unroll(full)
      for (int p = 0; p < NP; ++p) {{
          sh[0][ty][p][tx] = dir_sfc_acc[p];
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (has_col) {{
          for (int p = int(ty); p < NP; p += G_BLOCK) {{
              float acc = 0.0f;
              #pragma clang loop unroll(full)
              for (int j = 0; j < G_BLOCK; ++j) acc += sh[0][j][p][tx];
              dir_sfc_tot[p * NC + int(c)] = acc;
          }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
  """
  ps_tag = abs(hash(prob_specs)) & 0xFFFFF
  kern = mx.fast.metal_kernel(
      name=f"rrtmgp_sw_zc_v8_{nz}_{n_gpt}_{n_probs}_{has_mask}_{int(any_cld)}_{int(any_aer)}_{ps_tag}",
      input_names=[
          "nc_arr", "cell_ints", "cell_flts", "gas_tables", "meta_ints",
          "solar_frac", "sfc_alb_bnd", "cld_props", "aer_od", "aer_ssa", "aer_asy",
          "mask_sw", "bc_cols", "col_perm",
      ],
      output_names=["flux_tot", "dir_sfc_tot", "ws_buf"],
      header=sw_hdr,
      source=src,
  )
  _COMPILED_KERNELS[key] = kern
  return kern


def _get_planck_table(lkp: Any):
  key = id(lkp)
  cached = _PLANCK_TABLE_CACHE.get(key)
  if cached is not None and cached[0] is lkp:
    return cached[1:]
  tot_np = np.ascontiguousarray(np.asarray(lkp.totplnk, dtype=np.float32))
  tp_np = np.asarray(lkp.t_planck, dtype=np.float32)
  n_bnd, n_tp = tot_np.shape
  tp0 = float(tp_np[0])
  tp_delta = float(tp_np[1] - tp_np[0])
  tot_mx = mx.array(tot_np)
  mx.eval(tot_mx)
  res = (lkp, tot_mx, tp0, tp_delta, int(n_tp), int(n_bnd))
  _PLANCK_TABLE_CACHE[key] = res
  return res[1:]


def _eval_planck_metal(lkp: Any, t_face_mx: Any, sfc_temp_mx: Any, nz: int, nc: int):
  tot_mx, tp0, tp_delta, n_tp, n_bnd = _get_planck_table(lkp)
  key = ("planck_kern", nz, n_bnd, n_tp, tp0, tp_delta)
  kern = _COMPILED_KERNELS.get(key)
  if kern is None:
    src = f"""
        uint idx = thread_position_in_grid.x;
        uint nc = uint(meta_p[0]);
        uint n_faces = uint({nz + 1});
        uint total = (n_faces + 1u) * nc;
        if (idx >= total) return;

        uint kf = idx / nc;
        uint c = idx % nc;
        float tv = (kf < n_faces) ? t_face[idx] : sfc_t[c];
        int ti = metal::clamp(int(metal::floor((tv - {tp0:.9e}f) / {tp_delta:.9e}f)), 0, {n_tp - 2});
        float whi = (tv - ({tp0:.9e}f + {tp_delta:.9e}f * float(ti))) / {tp_delta:.9e}f;
        float wlo = 1.0f - whi;

        if (kf < n_faces) {{
            #pragma clang loop unroll(full)
            for (int b = 0; b < {n_bnd}; ++b) {{
                float v = totplnk[b * {n_tp} + ti] * wlo + totplnk[b * {n_tp} + ti + 1] * whi;
                b_face_out[(kf * uint({n_bnd}) + uint(b)) * nc + c] = (v < 0.0f) ? 0.0f : v;
            }}
        }} else {{
            #pragma clang loop unroll(full)
            for (int b = 0; b < {n_bnd}; ++b) {{
                float v = totplnk[b * {n_tp} + ti] * wlo + totplnk[b * {n_tp} + ti + 1] * whi;
                b_sfc_out[uint(b) * nc + c] = (v < 0.0f) ? 0.0f : v;
            }}
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"rrtmgp_planck_{nz}_{n_bnd}",
        input_names=["meta_p", "t_face", "sfc_t", "totplnk"],
        output_names=["b_face_out", "b_sfc_out"],
        source=src,
    )
    _COMPILED_KERNELS[key] = kern

  total = (nz + 2) * nc
  gx = ((total + 255) // 256) * 256
  meta_p = mx.array([nc], dtype=mx.int32)
  return kern(
      inputs=[meta_p, t_face_mx, sfc_temp_mx, tot_mx],
      grid=(gx, 1, 1),
      threadgroup=(256, 1, 1),
      output_shapes=[(nz + 1, n_bnd, nc), (n_bnd, nc)],
      output_dtypes=[mx.float32, mx.float32],
  )


def _get_cloud_tables(optics_lib: Any, is_lw: bool):
  key = (id(optics_lib), is_lw)
  cached = _CLOUD_TABLE_CACHE.get(key)
  if cached is not None and cached[0] is optics_lib:
    return cached[1:]
  lookup = optics_lib.cloud_optics_lw if is_lw else optics_lib.cloud_optics_sw
  rough = lookup.ice_roughness.value
  liq_np = np.ascontiguousarray(
      np.stack([lookup.ext_liq, lookup.ssa_liq, lookup.asy_liq], axis=0),
      dtype=np.float32,
  )
  ice_np = np.ascontiguousarray(
      np.stack(
          [lookup.ext_ice[rough], lookup.ssa_ice[rough], lookup.asy_ice[rough]],
          axis=0,
      ),
      dtype=np.float32,
  )
  n_bnd, n_rl = liq_np.shape[1], liq_np.shape[2]
  n_di = ice_np.shape[2]
  rl_lo = float(lookup.radius_liq_lower)
  rl_hi = float(lookup.radius_liq_upper)
  di_lo = float(lookup.diameter_ice_lower)
  di_hi = float(lookup.diameter_ice_upper)
  rl_step = (rl_hi - rl_lo) / float(n_rl - 1)
  di_step = (di_hi - di_lo) / float(n_di - 1)
  liq_mx = mx.array(liq_np)
  ice_mx = mx.array(ice_np)
  mx.eval(liq_mx, ice_mx)
  bounds = (rl_lo, rl_hi, rl_step, di_lo, di_hi, di_step)
  res = (optics_lib, liq_mx, ice_mx, bounds, int(n_bnd), int(n_rl), int(n_di))
  _CLOUD_TABLE_CACHE[key] = res
  return res[1:]


def _scale_to_mx_and_mode(scale: Any, nz: int, nc: int) -> tuple[Any, int]:
  if scale is None:
    return mx.zeros((1,), dtype=mx.float32), 0
  if isinstance(scale, (int, float, np.number)):
    return mx.array([float(scale)], dtype=mx.float32), 1
  if isinstance(scale, mx.array):
    v = scale if scale.dtype == mx.float32 else scale.astype(mx.float32)
    if v.ndim == 0 or v.size == 1:
      return mx.contiguous(v.reshape(1)), 1
    if v.shape == (nc,) or v.shape == (1, nc):
      return mx.contiguous(v.reshape(nc)), 2
    if v.shape[0] != nz:
      v = v[1 : nz + 1]
    return mx.contiguous(v), 3
  arr = np.asarray(scale)
  if arr.ndim == 0 or arr.size == 1:
    return mx.array(np.asarray(arr, dtype=np.float32).reshape(1)), 1
  if arr.shape == (nc,) or arr.shape == (1, nc):
    if arr.dtype == np.float32 and arr.flags.c_contiguous:
      return mx.from_dlpack(arr).reshape(nc), 2
    return mx.array(np.ascontiguousarray(arr, dtype=np.float32).reshape(nc)), 2
  if arr.shape[0] != nz:
    arr = arr[1 : nz + 1]
  if arr.dtype == np.float32 and arr.flags.c_contiguous:
    return mx.from_dlpack(arr), 3
  return mx.array(np.ascontiguousarray(arr, dtype=np.float32)), 3


def _interior_2d_mx(x: Any, nz: int) -> Any:
  if isinstance(x, mx.array):
    v = x if x.shape[0] == nz else mx.contiguous(x[1 : nz + 1])
    return v if v.dtype == mx.float32 else v.astype(mx.float32)
  arr = np.asarray(x)
  if arr.shape[0] != nz:
    arr = arr[1 : nz + 1]
  if arr.dtype == np.float32 and arr.flags.c_contiguous:
    return mx.from_dlpack(arr)
  arr = np.ascontiguousarray(arr, dtype=np.float32)
  return mx.array(arr)


def _eval_cloud_by_band_metal(
    optics_lib: Any,
    is_lw: bool,
    nz: int,
    nc: int,
    r_eff_liq: Any,
    path_liq: Any,
    r_eff_ice: Any,
    path_ice: Any,
    tau_scale_liq: Any,
    tau_scale_ice: Any,
) -> Any:
  """Compute `(3, nz, n_bnd, nc)` band cloud optical properties directly in MLX."""
  liq_mx, ice_mx, bounds, n_bnd, n_rl, n_di = _get_cloud_tables(optics_lib, is_lw)
  rl_lo, rl_hi, rl_step, di_lo, di_hi, di_step = bounds
  has_l = path_liq is not None
  has_i = path_ice is not None
  scl_mx, mode_l = _scale_to_mx_and_mode(tau_scale_liq, nz, nc)
  sci_mx, mode_i = _scale_to_mx_and_mode(tau_scale_ice, nz, nc)

  key = (
      "cld_by_band_kern", is_lw, nz, n_bnd, n_rl, n_di,
      has_l, has_i, mode_l, mode_i, bounds,
  )
  kern = _COMPILED_KERNELS.get(key)
  if kern is None:
    def sc_expr(m: int, name: str) -> str:
      if m == 0:
        return "1.0f"
      if m == 1:
        return f"{name}[0]"
      if m == 2:
        return f"{name}[c]"
      return f"{name}[cell]"

    has_scale = (mode_l != 0) or (mode_i != 0)
    src = f"""
        uint cell = thread_position_in_grid.x;
        uint nc = uint(meta_cld[0]);
        uint ncell = uint({nz}) * nc;
        if (cell >= ncell) return;
        uint k = cell / nc;
        uint c = cell % nc;
        uint plane = uint({nz * n_bnd}) * nc;

        float eff_l = 0.0f;
        int il = 0;
        float wl0 = 1.0f, wl1 = 0.0f;
        if ({"true" if has_l else "false"}) {{
            float pg = p_liq[cell] * 1000.0f;
            float s = metal::clamp(pg * 5.0e5f, 0.0f, 1.0f);
            eff_l = pg * (s * s * (3.0f - 2.0f * s));
            if (eff_l > 0.0f) {{
                float sz = metal::clamp(r_liq[cell] * 1.0e6f, {rl_lo:.9e}f, {rl_hi:.9e}f);
                il = metal::clamp(int(metal::floor((sz - {rl_lo:.9e}f) / {rl_step:.9e}f)), 0, {n_rl - 2});
                wl1 = (sz - ({rl_lo:.9e}f + {rl_step:.9e}f * float(il))) / {rl_step:.9e}f;
                wl0 = 1.0f - wl1;
            }}
        }}

        float eff_i = 0.0f;
        int ii = 0;
        float wi0 = 1.0f, wi1 = 0.0f;
        if ({"true" if has_i else "false"}) {{
            float pg = p_ice[cell] * 1000.0f;
            float s = metal::clamp(pg * 5.0e5f, 0.0f, 1.0f);
            eff_i = pg * (s * s * (3.0f - 2.0f * s));
            if (eff_i > 0.0f) {{
                float sz = metal::clamp(r_ice[cell] * 2.0e6f, {di_lo:.9e}f, {di_hi:.9e}f);
                ii = metal::clamp(int(metal::floor((sz - {di_lo:.9e}f) / {di_step:.9e}f)), 0, {n_di - 2});
                wi1 = (sz - ({di_lo:.9e}f + {di_step:.9e}f * float(ii))) / {di_step:.9e}f;
                wi0 = 1.0f - wi1;
            }}
        }}

        if (eff_l == 0.0f && eff_i == 0.0f) {{
            #pragma clang loop unroll(full)
            for (int b = 0; b < {n_bnd}; ++b) {{
                uint idx_kbc = (k * uint({n_bnd}) + uint(b)) * nc + c;
                cld_out[idx_kbc] = 0.0f;
                cld_out[idx_kbc + plane] = 0.0f;
                cld_out[idx_kbc + 2u * plane] = 0.0f;
            }}
            return;
        }}

        float scl_v = {sc_expr(mode_l, "sc_liq")};
        float sci_v = {sc_expr(mode_i, "sc_ice")};
        #pragma clang loop unroll(full)
        for (int b = 0; b < {n_bnd}; ++b) {{
            float tau_l = 0.0f, tssa_l = 0.0f, tssag_l = 0.0f;
            if (eff_l > 0.0f) {{
                int bl = b * {n_rl} + il;
                float ext = liq_tab[0 * {n_bnd * n_rl} + bl] * wl0 + liq_tab[0 * {n_bnd * n_rl} + bl + 1] * wl1;
                float ssa = liq_tab[1 * {n_bnd * n_rl} + bl] * wl0 + liq_tab[1 * {n_bnd * n_rl} + bl + 1] * wl1;
                float asy = liq_tab[2 * {n_bnd * n_rl} + bl] * wl0 + liq_tab[2 * {n_bnd * n_rl} + bl + 1] * wl1;
                tau_l = ext * eff_l;
                tssa_l = ssa * tau_l;
                tssag_l = asy * tssa_l;
            }}
            float tau_i = 0.0f, tssa_i = 0.0f, tssag_i = 0.0f;
            if (eff_i > 0.0f) {{
                int bi = b * {n_di} + ii;
                float ext = ice_tab[0 * {n_bnd * n_di} + bi] * wi0 + ice_tab[0 * {n_bnd * n_di} + bi + 1] * wi1;
                float ssa = ice_tab[1 * {n_bnd * n_di} + bi] * wi0 + ice_tab[1 * {n_bnd * n_di} + bi + 1] * wi1;
                float asy = ice_tab[2 * {n_bnd * n_di} + bi] * wi0 + ice_tab[2 * {n_bnd * n_di} + bi + 1] * wi1;
                tau_i = ext * eff_i;
                tssa_i = ssa * tau_i;
                tssag_i = asy * tssa_i;
            }}
            float tau = tau_l + tau_i;
            float tssa = tssa_l + tssa_i;
            float tssag = tssag_l + tssag_i;
            float od = {"(scl_v * tau_l + sci_v * tau_i)" if has_scale else "tau"};
            float ssa_c = (tau != 0.0f) ? (tssa / tau) : 0.0f;
            float asy_c = (tssa != 0.0f) ? (tssag / tssa) : 0.0f;
            if ({"false" if is_lw else "true"}) {{
                float g2 = asy_c * asy_c;
                float wf = ssa_c * g2;
                od = (1.0f - wf) * od;
                ssa_c = (ssa_c - wf) / metal::max(1.0f - wf, 1.0e-6f);
                asy_c = (asy_c - g2) / metal::max(1.0f - g2, 1.0e-6f);
            }}
            uint idx_kbc = (k * uint({n_bnd}) + uint(b)) * nc + c;
            cld_out[idx_kbc] = od;
            cld_out[idx_kbc + plane] = ssa_c;
            cld_out[idx_kbc + 2u * plane] = asy_c;
        }}
    """
    kern = mx.fast.metal_kernel(
        name=f"rrtmgp_cld_by_band_{int(is_lw)}_{nz}_{n_bnd}",
        input_names=[
            "meta_cld", "r_liq", "p_liq", "r_ice", "p_ice",
            "sc_liq", "sc_ice", "liq_tab", "ice_tab",
        ],
        output_names=["cld_out"],
        source=src,
    )
    _COMPILED_KERNELS[key] = kern

  dummy = mx.zeros((1,), dtype=mx.float32)
  rl_in = _interior_2d_mx(r_eff_liq, nz) if (has_l and r_eff_liq is not None) else (
      mx.zeros((nz, nc), dtype=mx.float32) if has_l else dummy
  )
  pl_in = _interior_2d_mx(path_liq, nz) if has_l else dummy
  ri_in = _interior_2d_mx(r_eff_ice, nz) if (has_i and r_eff_ice is not None) else (
      mx.zeros((nz, nc), dtype=mx.float32) if has_i else dummy
  )
  pi_in = _interior_2d_mx(path_ice, nz) if has_i else dummy
  gx = ((nz * nc + 255) // 256) * 256
  meta_cld = mx.array([nc], dtype=mx.int32)
  (cld_out,) = kern(
      inputs=[meta_cld, rl_in, pl_in, ri_in, pi_in, scl_mx, sci_mx, liq_mx, ice_mx],
      grid=(gx, 1, 1),
      threadgroup=(256, 1, 1),
      output_shapes=[(3, nz, n_bnd, nc)],
      output_dtypes=[mx.float32],
  )
  return cld_out


def _aer_to_mx_triple(aerosol_optics: Mapping[str, Any] | None, nz: int):
  if aerosol_optics is None:
    d = mx.zeros((1,), dtype=mx.float32)
    return d, d, d
  outs = []
  for k in ("optical_depth", "ssa", "asymmetry_factor"):
    v = aerosol_optics[k]
    if isinstance(v, mx.array):
      v_mx = v if v.shape[1] == nz else mx.contiguous(v[:, 1 : nz + 1, :])
      outs.append(v_mx)
    else:
      arr = np.asarray(v)
      if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
      if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
      v_mx = mx.from_dlpack(arr)
      if v_mx.shape[1] != nz:
        v_mx = mx.contiguous(v_mx[:, 1 : nz + 1, :])
      outs.append(v_mx)
  return outs[0], outs[1], outs[2]


def _problem_plan(
    prefixes: list[str], has_cloud: bool, has_aer: bool
) -> tuple[tuple[tuple[bool, bool], ...], dict[str, int]]:
  """Deduplicate requested flux problems in Gray-code order `(F,F)->(F,T)->(T,T)->(T,F)`."""
  gray_rank = {
      (False, False): 0,
      (False, True): 1,
      (True, True): 2,
      (True, False): 3,
  }
  specs_set: set[tuple[bool, bool]] = set()
  pref_sp: dict[str, tuple[bool, bool]] = {}
  for pref in prefixes:
    use_cld = has_cloud and not pref.endswith("clear_")
    use_aer = has_aer and not pref.startswith("aerosol_free_")
    sp = (use_cld, use_aer)
    specs_set.add(sp)
    pref_sp[pref] = sp
  specs = tuple(sorted(specs_set, key=lambda s: gray_rank[s]))
  pref_to_idx = {pref: specs.index(sp) for pref, sp in pref_sp.items()}
  return specs, pref_to_idx


def _interior_jnp(a: jax.Array, nz: int, axis: int = 0) -> jax.Array:
  if a.shape[axis] == nz:
    return a
  return jax.lax.slice_in_dim(a, 1, nz + 1, axis=axis)


def _as_mx(x_jax: jax.Array) -> Any:
  a = np.array(x_jax, copy=False)
  if a.flags.c_contiguous and a.dtype in (np.float32, np.int32, np.uint8):
    return mx.from_dlpack(a)
  return mx.array(a)


def _stage_cloud_mask(
    mask: Any,
    mask_j: jax.Array,
    nz: int,
    n_gpt: int,
    nc: int,
    per_gpt_axis: int,
) -> Any:
  """The cloud mask a solve kernel reads: `(nz, n_gpt, nc)` uint8, in MLX.

  Args:
    mask: The caller's `cloud_mask_per_gpt`. A JAX mask has already been
      brought to the kernel layout by the prep jit, as `mask_j`. An MLX mask
      (staged by the caller to skip that copy) gets the same halo slice,
      g-point axis swap and cast here.
    mask_j: The prep jit's mask, used when `mask` is not an MLX array.
    nz: The number of layers.
    n_gpt: The number of g-points of the solve.
    nc: The number of columns.
    per_gpt_axis: The g-point axis of `mask` (`0` or `1`).

  Returns:
    The mask in the kernel layout.

  Raises:
    ValueError: If the mask is not `(nz [+ 2], n_gpt, nc)` with its g-point
      axis moved to `per_gpt_axis`: the kernels read it unchecked.
  """
  if not isinstance(mask, mx.array):
    m = _as_mx(mask_j)
  else:
    m = mask
    z_axis = 1 - per_gpt_axis
    if m.ndim == 3 and m.shape[z_axis] != nz:
      m = m[1 : nz + 1] if z_axis == 0 else m[:, 1 : nz + 1]
    if per_gpt_axis == 0:
      m = mx.swapaxes(m, 0, 1)
    if m.dtype != mx.uint8:
      m = m.astype(mx.uint8)
  if tuple(m.shape) != (nz, n_gpt, nc):
    raise ValueError(
        f"cloud_mask_per_gpt of shape {tuple(mask.shape)} (per_gpt_axis="
        f"{per_gpt_axis}) does not hold {n_gpt} g-points on {nz} layers of "
        f"{nc} columns."
    )
  return m


def _get_lw_prep_jit(
    nz: int,
    n_gpt: int,
    has_mask: int,
    per_gpt_axis: int,
    vmr_keys: tuple[int, ...],
):
  key = (nz, n_gpt, has_mask, per_gpt_axis, vmr_keys)
  cached = _LW_PREP_CACHE.get(key)
  if cached is not None:
    return cached

  @jax.jit
  def _prep(
      pressure,
      temperature,
      molecules,
      sfc_temperature,
      sfc_emis,
      toa_flux_lw,
      cloud_mask_per_gpt,
      vmr_tuple,
  ):
    nc = temperature.shape[1]
    t_f32 = jnp.asarray(temperature, jnp.float32)
    p_f32 = jnp.asarray(pressure, jnp.float32)
    m_f32 = jnp.asarray(molecules, jnp.float32)

    sfc_temp = jnp.broadcast_to(jnp.asarray(sfc_temperature, jnp.float32), (nc,))
    t_face = optics_base.reconstruct_face_values(t_f32, sfc_temp, axis=0)[0][1:]

    emis_1d = jnp.broadcast_to(
        jnp.asarray(sfc_emis, jnp.float32).reshape(-1), (nc,)
    )
    toa_1d = jnp.broadcast_to(
        (jnp.asarray(toa_flux_lw, jnp.float32) / jnp.float32(n_gpt)).reshape(-1),
        (nc,),
    )
    bc_cols = jnp.stack([emis_1d, toa_1d], axis=0)

    if has_mask:
      m_sub = _interior_jnp(cloud_mask_per_gpt, nz, axis=1 - per_gpt_axis)
      if per_gpt_axis == 0:
        m_sub = jnp.swapaxes(m_sub, 0, 1)
      mask_j = m_sub.astype(jnp.uint8)
    else:
      mask_j = jnp.zeros((1,), dtype=jnp.uint8)

    vmr_f32 = tuple(jnp.asarray(v, jnp.float32) for v in vmr_tuple)
    return p_f32, t_f32, m_f32, t_face, sfc_temp, bc_cols, mask_j, vmr_f32

  _LW_PREP_CACHE[key] = _prep
  return _prep


def _get_sw_prep_jit(
    nz: int,
    has_mask: int,
    per_gpt_axis: int,
    vmr_keys: tuple[int, ...],
):
  key = (nz, has_mask, per_gpt_axis, vmr_keys)
  cached = _SW_PREP_CACHE.get(key)
  if cached is not None:
    return cached

  @jax.jit
  def _prep(
      pressure,
      temperature,
      molecules,
      zenith,
      irrad,
      cloud_mask_per_gpt,
      vmr_tuple,
  ):
    nc = temperature.shape[1]
    p_int = jnp.asarray(pressure[1:-1], jnp.float32)
    t_int = jnp.asarray(temperature[1:-1], jnp.float32)
    m_int = jnp.asarray(molecules[1:-1], jnp.float32)

    zen_1d = jnp.broadcast_to(jnp.asarray(zenith, jnp.float32).reshape(-1), (nc,))
    night = zen_1d >= jnp.float32(0.5 * np.pi)
    mu0 = jnp.cos(jnp.where(night, jnp.float32(0.0), zen_1d))
    irr_1d = jnp.broadcast_to(jnp.asarray(irrad, jnp.float32).reshape(-1), (nc,))
    bc_cols = jnp.stack([mu0, irr_1d, night.astype(jnp.float32)], axis=0)

    if has_mask:
      m_sub = _interior_jnp(cloud_mask_per_gpt, nz, axis=1 - per_gpt_axis)
      if per_gpt_axis == 0:
        m_sub = jnp.swapaxes(m_sub, 0, 1)
      mask_j = m_sub.astype(jnp.uint8)
    else:
      mask_j = jnp.zeros((1,), dtype=jnp.uint8)

    vmr_int = tuple(
        _interior_jnp(jnp.asarray(v, jnp.float32), nz, axis=0)
        if jnp.ndim(v) > 0
        else jnp.asarray(v, jnp.float32)
        for v in vmr_tuple
    )
    return p_int, t_int, m_int, bc_cols, mask_j, vmr_int

  _SW_PREP_CACHE[key] = _prep
  return _prep


def solve_lw_zc_metal(
    pressure: Any,
    temperature: Any,
    molecules: Any,
    optics_lib: Any,
    atmos_state: Any,
    vmr_fields: Mapping[str | int, Any] | None,
    sfc_temperature: Any,
    cloud_r_eff_liq: Any,
    cloud_path_liq: Any,
    cloud_r_eff_ice: Any,
    cloud_path_ice: Any,
    aerosol_optics: Mapping[str, Any] | None,
    cloud_tau_scale_liq: Any,
    cloud_tau_scale_ice: Any,
    per_gpt_axis: int,
    cloud_mask_per_gpt: Any,
    prefixes: list[str],
    reindex_vmr_fn: Any,
) -> dict[str, jax.Array]:
  """Fused Metal `two_stream.solve_lw_zc` (`lw_solver='two_stream'`).

  `prefixes` and `reindex_vmr_fn` are `two_stream`'s `_problem_prefixes(...)`
  and `_reindex_vmr_fields`, passed in because `two_stream` imports this
  module. A `cloud_mask_per_gpt` may be pre-staged as an MLX array, in any
  layout `two_stream` accepts.
  """
  nzh, nc = temperature.shape
  nz = nzh - 2
  out_dtype = temperature.dtype
  lkp = optics_lib.gas_optics_lw
  plan = _get_metal_gas_tables(lkp, optics_lib.vmr_lib, True)
  n_gpt = plan["n_gpt"]

  has_cloud = cloud_path_liq is not None or cloud_path_ice is not None
  has_aer = aerosol_optics is not None
  has_mask = int(has_cloud and cloud_mask_per_gpt is not None)
  mask_is_mx = bool(has_mask and isinstance(cloud_mask_per_gpt, mx.array))
  prob_specs, pref_to_idx = _problem_plan(prefixes, has_cloud, has_aer)
  n_probs = len(prob_specs)

  reindexed = reindex_vmr_fn(vmr_fields, lkp) if vmr_fields is not None else {}
  vmr_keys = tuple(sorted(reindexed.keys()))
  vmr_tuple = tuple(reindexed[k] for k in vmr_keys)

  prep_fn = _get_lw_prep_jit(
      nz, n_gpt, 0 if mask_is_mx else has_mask, per_gpt_axis, vmr_keys,
  )
  (
      p_j, t_j, m_j, tface_j, sfct_j, bc_j, mask_j, vmr_j,
  ) = prep_fn(
      pressure, temperature, molecules, sfc_temperature,
      atmos_state.sfc_emis, atmos_state.toa_flux_lw,
      None if mask_is_mx else cloud_mask_per_gpt, vmr_tuple,
  )
  p_mx = _as_mx(p_j)
  t_mx = _as_mx(t_j)
  m_mx = _as_mx(m_j)
  bf_mx, bs_mx = _eval_planck_metal(lkp, _as_mx(tface_j), _as_mx(sfct_j), nz, nc)
  bc_mx = _as_mx(bc_j)
  cld_mx = (
      _eval_cloud_by_band_metal(
          optics_lib, True, nz, nc,
          cloud_r_eff_liq, cloud_path_liq, cloud_r_eff_ice, cloud_path_ice,
          cloud_tau_scale_liq, cloud_tau_scale_ice,
      )
      if has_cloud
      else mx.zeros((1,), dtype=mx.float32)
  )
  aer_od_mx, aer_ssa_mx, aer_asy_mx = _aer_to_mx_triple(
      aerosol_optics if has_aer else None, nz
  )
  mask_mx = (
      _stage_cloud_mask(
          cloud_mask_per_gpt, mask_j, nz, n_gpt, nc, per_gpt_axis
      )
      if has_mask
      else _as_mx(mask_j)
  )
  v_mx = {k: _as_mx(v) for k, v in zip(vmr_keys, vmr_j, strict=True)}

  cell_ints, cell_flts = _eval_cell_interp_compiled(plan, p_mx, t_mx, m_mx, v_mx)
  kern = _get_lw_kernel(plan, nz, has_mask, prob_specs)
  g_block = 8
  gx = min(((nc + 31) // 32) * 32, 960)
  nc_arr = mx.array([nc, gx], dtype=mx.int32)

  flux_tot, ws_lw = kern(
      inputs=[
          nc_arr, cell_ints, cell_flts, plan["gas_tables_mx"], plan["meta_ints_mx"],
          bf_mx, bs_mx, cld_mx, aer_od_mx, aer_ssa_mx, aer_asy_mx, mask_mx, bc_mx,
      ],
      grid=(gx, g_block, 1),
      threadgroup=(32, g_block, 1),
      output_shapes=[
          (2 * n_probs, nz + 1, nc),
          ((4 * n_probs) * g_block, nz, gx),
      ],
      output_dtypes=[mx.float32, mx.float32],
  )
  del ws_lw
  mx.eval(flux_tot)
  mps_dev = jax.devices("mps")[0]
  summed_j = jax.device_put(np.array(flux_tot, copy=False), mps_dev)
  solved_jax = _get_flux_unpack_jit(True, n_probs, out_dtype)(summed_j)

  out: dict[str, jax.Array] = {}
  for pref in prefixes:
    fu, fd, fn = solved_jax[pref_to_idx[pref]]
    out[f"{pref}flux_up"] = fu
    out[f"{pref}flux_down"] = fd
    out[f"{pref}flux_net"] = fn
  return out


def _sw_albedo_band_np(
    albedo: Any, fallback: Any, nc: int, n_bnd: int, name: str
) -> np.ndarray:
  """Normalize SW direct/diffuse surface albedo to `(n_bnd, nc)` float32."""
  val = fallback if albedo is None else albedo
  arr = _as_f32_np(val)
  shape = arr.shape
  if len(shape) == 0 or shape in ((nc,), (1,)):
    return np.broadcast_to(arr.reshape(1, -1), (n_bnd, nc))
  if len(shape) == 2 and shape[0] == n_bnd and shape[1] in (1, nc):
    return np.broadcast_to(arr, (n_bnd, nc))
  if (
      len(shape) >= 1
      and shape[-1] == n_bnd
      and np.broadcast_shapes(shape[:-1], (nc,)) == (nc,)
  ):
    return np.broadcast_to(arr, (nc, n_bnd)).T
  raise ValueError(
      f"{name} has shape {shape}, incompatible with nc={nc}, n_bnd_sw={n_bnd}."
  )


def solve_sw_zc_metal(
    pressure: Any,
    temperature: Any,
    molecules: Any,
    optics_lib: Any,
    atmos_state: Any,
    vmr_fields: Mapping[str | int, Any] | None,
    cloud_r_eff_liq: Any,
    cloud_path_liq: Any,
    cloud_r_eff_ice: Any,
    cloud_path_ice: Any,
    aerosol_optics: Mapping[str, Any] | None,
    cloud_tau_scale_liq: Any,
    cloud_tau_scale_ice: Any,
    sfc_alb_dir: Any,
    sfc_alb_dif: Any,
    per_gpt_axis: int,
    cloud_mask_per_gpt: Any,
    prefixes: list[str],
    reindex_vmr_fn: Any,
) -> dict[str, jax.Array]:
  """Fused Metal implementation of `two_stream.solve_sw_zc`.

  `prefixes` and `reindex_vmr_fn` are `two_stream`'s `_problem_prefixes(...)`
  and `_reindex_vmr_fields`, passed in because `two_stream` imports this
  module. A `cloud_mask_per_gpt` may be pre-staged as an MLX array, in any
  layout `two_stream` accepts.
  """
  nzh, nc = temperature.shape
  nz = nzh - 2
  out_dtype = temperature.dtype
  lkp = optics_lib.gas_optics_sw
  plan = _get_metal_gas_tables(lkp, optics_lib.vmr_lib, False)
  n_bnd = plan["n_bnd"]

  has_cloud = cloud_path_liq is not None or cloud_path_ice is not None
  has_aer = aerosol_optics is not None
  has_mask = int(has_cloud and cloud_mask_per_gpt is not None)
  mask_is_mx = bool(has_mask and isinstance(cloud_mask_per_gpt, mx.array))
  prob_specs, pref_to_idx = _problem_plan(prefixes, has_cloud, has_aer)
  n_probs = len(prob_specs)

  solar_frac_mx = _get_solar_frac_mx(optics_lib)

  if (
      isinstance(sfc_alb_dir, jax.Array)
      and isinstance(sfc_alb_dif, jax.Array)
      and sfc_alb_dir.shape == (n_bnd, nc)
      and sfc_alb_dif.shape == (n_bnd, nc)
      and sfc_alb_dir.dtype == jnp.float32
      and sfc_alb_dif.dtype == jnp.float32
  ):
    alb_bnd_mx = mx.stack([_as_mx(sfc_alb_dir), _as_mx(sfc_alb_dif)], axis=0)
  else:
    adir_np = _sw_albedo_band_np(
        sfc_alb_dir, atmos_state.sfc_alb, nc, n_bnd, "sfc_alb_dir"
    )
    adif_np = _sw_albedo_band_np(
        sfc_alb_dif, atmos_state.sfc_alb, nc, n_bnd, "sfc_alb_dif"
    )
    alb_bnd_mx = mx.array(np.ascontiguousarray(np.stack([adir_np, adif_np], axis=0)))

  reindexed = reindex_vmr_fn(vmr_fields, lkp) if vmr_fields is not None else {}
  vmr_keys = tuple(sorted(reindexed.keys()))
  vmr_tuple = tuple(reindexed[k] for k in vmr_keys)

  prep_fn = _get_sw_prep_jit(
      nz, 0 if mask_is_mx else has_mask, per_gpt_axis, vmr_keys,
  )
  p_j, t_j, m_j, bc_j, mask_j, vmr_j = prep_fn(
      pressure, temperature, molecules,
      atmos_state.zenith, atmos_state.irrad,
      None if mask_is_mx else cloud_mask_per_gpt, vmr_tuple,
  )
  bc_np = np.array(bc_j, copy=False)
  is_night_np = bc_np[2] > 0.5
  day_cols_np = np.flatnonzero(~is_night_np).astype(np.int32)
  n_day = int(day_cols_np.size)
  mps_dev = jax.devices("mps")[0]
  if n_day == 0:
    flux_j = jax.device_put(
        np.zeros((2 * n_probs, nz + 1, nc), dtype=np.float32), mps_dev
    )
    dir_j = jax.device_put(np.zeros((n_probs, nc), dtype=np.float32), mps_dev)
    solved_jax = _get_flux_unpack_jit(False, n_probs, out_dtype)(flux_j, dir_j)
    out_zero: dict[str, jax.Array] = {}
    for pref in prefixes:
      fu, fd, fn, fdir = solved_jax[pref_to_idx[pref]]
      out_zero[f"{pref}flux_up"] = fu
      out_zero[f"{pref}flux_down"] = fd
      out_zero[f"{pref}flux_net"] = fn
      out_zero[f"{pref}flux_down_dir_sfc"] = fdir
    return out_zero

  night_cols_np = np.flatnonzero(is_night_np).astype(np.int32)
  col_perm_mx = mx.array(np.concatenate([day_cols_np, night_cols_np]))
  p_mx = _as_mx(p_j)
  t_mx = _as_mx(t_j)
  m_mx = _as_mx(m_j)
  bc_mx = _as_mx(bc_j)
  cld_mx = (
      _eval_cloud_by_band_metal(
          optics_lib, False, nz, nc,
          cloud_r_eff_liq, cloud_path_liq, cloud_r_eff_ice, cloud_path_ice,
          cloud_tau_scale_liq, cloud_tau_scale_ice,
      )
      if has_cloud
      else mx.zeros((1,), dtype=mx.float32)
  )
  aer_od_mx, aer_ssa_mx, aer_asy_mx = _aer_to_mx_triple(
      aerosol_optics if has_aer else None, nz
  )
  mask_mx = (
      _stage_cloud_mask(
          cloud_mask_per_gpt, mask_j, nz, plan["n_gpt"], nc, per_gpt_axis
      )
      if has_mask
      else _as_mx(mask_j)
  )
  v_mx = {k: _as_mx(v) for k, v in zip(vmr_keys, vmr_j, strict=True)}

  cell_ints, cell_flts = _eval_cell_interp_compiled(
      plan, p_mx, t_mx, m_mx, v_mx, col_perm_mx=col_perm_mx, n_active=n_day
  )
  kern = _get_sw_kernel(plan, nz, has_mask, prob_specs)
  g_block = 8
  gx = min(((n_day + 31) // 32) * 32, 960)
  nc_arr = mx.array([nc, gx, n_day], dtype=mx.int32)
  sw_ws_slots = max(n_probs + 2, 5 * n_probs)

  flux_tot, dir_tot, ws_sw = kern(
      inputs=[
          nc_arr, cell_ints, cell_flts, plan["gas_tables_mx"], plan["meta_ints_mx"],
          solar_frac_mx, alb_bnd_mx, cld_mx, aer_od_mx, aer_ssa_mx, aer_asy_mx,
          mask_mx, bc_mx, col_perm_mx,
      ],
      grid=(gx, g_block, 1),
      threadgroup=(32, g_block, 1),
      output_shapes=[
          (2 * n_probs, nz + 1, nc),
          (n_probs, nc),
          (sw_ws_slots * g_block, nz, gx),
      ],
      output_dtypes=[mx.float32, mx.float32, mx.float32],
  )
  del ws_sw
  mx.eval(flux_tot, dir_tot)
  flux_j = jax.device_put(np.array(flux_tot, copy=False), mps_dev)
  dir_j = jax.device_put(np.array(dir_tot, copy=False), mps_dev)
  solved_jax = _get_flux_unpack_jit(False, n_probs, out_dtype)(flux_j, dir_j)

  out: dict[str, jax.Array] = {}
  for pref in prefixes:
    fu, fd, fn, fdir = solved_jax[pref_to_idx[pref]]
    out[f"{pref}flux_up"] = fu
    out[f"{pref}flux_down"] = fd
    out[f"{pref}flux_net"] = fn
    out[f"{pref}flux_down_dir_sfc"] = fdir
  return out


def _get_lw_sw_prep_jit(
    nz: int,
    n_gpt_lw: int,
    has_mask_lw_j: int,
    has_mask_sw_j: int,
    per_gpt_axis: int,
    n_vmr: int,
):
  key = (nz, n_gpt_lw, has_mask_lw_j, has_mask_sw_j, per_gpt_axis, n_vmr)
  cached = _LWSW_PREP_CACHE.get(key)
  if cached is not None:
    return cached

  @jax.jit
  def _prep(
      pressure,
      temperature,
      molecules,
      sfc_temperature,
      sfc_emis,
      toa_flux_lw,
      zenith,
      irrad,
      cloud_mask_lw,
      cloud_mask_sw,
      vmr_tuple,
  ):
    nc = temperature.shape[1]
    t_f32 = jnp.asarray(temperature, jnp.float32)
    p_f32 = jnp.asarray(pressure, jnp.float32)
    m_f32 = jnp.asarray(molecules, jnp.float32)

    sfc_temp = jnp.broadcast_to(jnp.asarray(sfc_temperature, jnp.float32), (nc,))
    t_face = optics_base.reconstruct_face_values(t_f32, sfc_temp, axis=0)[0][1:]

    emis_1d = jnp.broadcast_to(
        jnp.asarray(sfc_emis, jnp.float32).reshape(-1), (nc,)
    )
    toa_1d = jnp.broadcast_to(
        (jnp.asarray(toa_flux_lw, jnp.float32) / jnp.float32(n_gpt_lw)).reshape(-1),
        (nc,),
    )
    lw_bc_cols = jnp.stack([emis_1d, toa_1d], axis=0)

    zen_1d = jnp.broadcast_to(jnp.asarray(zenith, jnp.float32).reshape(-1), (nc,))
    night = zen_1d >= jnp.float32(0.5 * np.pi)
    mu0 = jnp.cos(jnp.where(night, jnp.float32(0.0), zen_1d))
    irr_1d = jnp.broadcast_to(jnp.asarray(irrad, jnp.float32).reshape(-1), (nc,))
    sw_bc_cols = jnp.stack([mu0, irr_1d, night.astype(jnp.float32)], axis=0)

    if has_mask_lw_j:
      ml_sub = _interior_jnp(cloud_mask_lw, nz, axis=1 - per_gpt_axis)
      if per_gpt_axis == 0:
        ml_sub = jnp.swapaxes(ml_sub, 0, 1)
      mask_lw_j = ml_sub.astype(jnp.uint8)
    else:
      mask_lw_j = jnp.zeros((1,), dtype=jnp.uint8)

    if has_mask_sw_j:
      ms_sub = _interior_jnp(cloud_mask_sw, nz, axis=1 - per_gpt_axis)
      if per_gpt_axis == 0:
        ms_sub = jnp.swapaxes(ms_sub, 0, 1)
      mask_sw_j = ms_sub.astype(jnp.uint8)
    else:
      mask_sw_j = jnp.zeros((1,), dtype=jnp.uint8)

    vmr_f32 = tuple(jnp.asarray(v, jnp.float32) for v in vmr_tuple)
    return (
        p_f32, t_f32, m_f32, t_face, sfc_temp,
        lw_bc_cols, sw_bc_cols, mask_lw_j, mask_sw_j, vmr_f32,
    )

  _LWSW_PREP_CACHE[key] = _prep
  return _prep


def solve_lw_sw_zc_metal(
    pressure: Any,
    temperature: Any,
    molecules: Any,
    optics_lib: Any,
    atmos_state: Any,
    vmr_fields: Mapping[str | int, Any] | None,
    sfc_temperature: Any,
    cloud_r_eff_liq: Any,
    cloud_path_liq: Any,
    cloud_r_eff_ice: Any,
    cloud_path_ice: Any,
    aerosol_optics_lw: Mapping[str, Any] | None,
    aerosol_optics_sw: Mapping[str, Any] | None,
    cloud_tau_scale_liq: Any,
    cloud_tau_scale_ice: Any,
    sfc_alb_dir: Any,
    sfc_alb_dif: Any,
    per_gpt_axis: int,
    cloud_mask_lw_per_gpt: Any,
    cloud_mask_sw_per_gpt: Any,
    prefixes: list[str],
    reindex_vmr_fn: Any,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
  """Single-queue fused LW + SW Metal solve with shared gas prep and one sync.

  `prefixes` and `reindex_vmr_fn` are `two_stream`'s `_problem_prefixes(...)`
  and `_reindex_vmr_fields`, passed in because `two_stream` imports this
  module. The cloud masks may be pre-staged as MLX arrays, in any layout
  `two_stream` accepts.
  """
  nzh, nc = temperature.shape
  nz = nzh - 2
  out_dtype = temperature.dtype
  lkp_lw = optics_lib.gas_optics_lw
  lkp_sw = optics_lib.gas_optics_sw
  plan_lw = _get_metal_gas_tables(lkp_lw, optics_lib.vmr_lib, True)
  plan_sw = _get_metal_gas_tables(lkp_sw, optics_lib.vmr_lib, False)
  n_gpt_lw = plan_lw["n_gpt"]
  n_bnd_sw = plan_sw["n_bnd"]

  has_cloud = cloud_path_liq is not None or cloud_path_ice is not None
  has_aer_lw = aerosol_optics_lw is not None
  has_aer_sw = aerosol_optics_sw is not None
  has_mask_lw = int(has_cloud and cloud_mask_lw_per_gpt is not None)
  has_mask_sw = int(has_cloud and cloud_mask_sw_per_gpt is not None)
  mask_lw_is_mx = bool(has_mask_lw and isinstance(cloud_mask_lw_per_gpt, mx.array))
  mask_sw_is_mx = bool(has_mask_sw and isinstance(cloud_mask_sw_per_gpt, mx.array))

  prob_lw, pref_to_idx_lw = _problem_plan(prefixes, has_cloud, has_aer_lw)
  prob_sw, pref_to_idx_sw = _problem_plan(prefixes, has_cloud, has_aer_sw)
  n_probs_lw = len(prob_lw)
  n_probs_sw = len(prob_sw)

  reindexed_lw = reindex_vmr_fn(vmr_fields, lkp_lw) if vmr_fields is not None else {}
  reindexed_sw = reindex_vmr_fn(vmr_fields, lkp_sw) if vmr_fields is not None else {}

  uniq_vmr_list: list[Any] = []
  id_to_slot: dict[int, int] = {}
  lw_vmr_slots: dict[int, int] = {}
  sw_vmr_slots: dict[int, int] = {}
  for k in sorted(reindexed_lw.keys()):
    arr = reindexed_lw[k]
    slot = id_to_slot.get(id(arr))
    if slot is None:
      slot = len(uniq_vmr_list)
      uniq_vmr_list.append(arr)
      id_to_slot[id(arr)] = slot
    lw_vmr_slots[k] = slot
  for k in sorted(reindexed_sw.keys()):
    arr = reindexed_sw[k]
    slot = id_to_slot.get(id(arr))
    if slot is None:
      slot = len(uniq_vmr_list)
      uniq_vmr_list.append(arr)
      id_to_slot[id(arr)] = slot
    sw_vmr_slots[k] = slot

  prep_fn = _get_lw_sw_prep_jit(
      nz, n_gpt_lw,
      0 if mask_lw_is_mx else has_mask_lw,
      0 if mask_sw_is_mx else has_mask_sw,
      per_gpt_axis,
      len(uniq_vmr_list),
  )
  (
      p_j, t_j, m_j, tface_j, sfct_j,
      lw_bc_j, sw_bc_j, mask_lw_j, mask_sw_j, vmr_j,
  ) = prep_fn(
      pressure, temperature, molecules, sfc_temperature,
      atmos_state.sfc_emis, atmos_state.toa_flux_lw,
      atmos_state.zenith, atmos_state.irrad,
      None if mask_lw_is_mx else cloud_mask_lw_per_gpt,
      None if mask_sw_is_mx else cloud_mask_sw_per_gpt,
      tuple(uniq_vmr_list),
  )

  sw_bc_np = np.array(sw_bc_j, copy=False)
  is_night_np = sw_bc_np[2] > 0.5
  day_cols_np = np.flatnonzero(~is_night_np).astype(np.int32)
  n_day = int(day_cols_np.size)

  p_mx = _as_mx(p_j)
  t_mx = _as_mx(t_j)
  m_mx = _as_mx(m_j)
  vmr_mx_list = [_as_mx(v) for v in vmr_j]

  # --- Enqueue LW kernels onto MLX stream (no mx.eval barrier!) ---
  bf_mx, bs_mx = _eval_planck_metal(lkp_lw, _as_mx(tface_j), _as_mx(sfct_j), nz, nc)
  lw_bc_mx = _as_mx(lw_bc_j)
  cld_lw_mx = (
      _eval_cloud_by_band_metal(
          optics_lib, True, nz, nc,
          cloud_r_eff_liq, cloud_path_liq, cloud_r_eff_ice, cloud_path_ice,
          cloud_tau_scale_liq, cloud_tau_scale_ice,
      )
      if has_cloud
      else mx.zeros((1,), dtype=mx.float32)
  )
  aer_lw_od, aer_lw_ssa, aer_lw_asy = _aer_to_mx_triple(
      aerosol_optics_lw if has_aer_lw else None, nz
  )
  mask_lw_mx = (
      _stage_cloud_mask(
          cloud_mask_lw_per_gpt, mask_lw_j, nz, n_gpt_lw, nc, per_gpt_axis
      )
      if has_mask_lw
      else _as_mx(mask_lw_j)
  )
  v_lw_mx = {k: vmr_mx_list[slot] for k, slot in lw_vmr_slots.items()}
  lw_ci, lw_cf = _eval_cell_interp_compiled(plan_lw, p_mx, t_mx, m_mx, v_lw_mx)
  lw_kern = _get_lw_kernel(plan_lw, nz, has_mask_lw, prob_lw)
  g_block = 8
  gx_lw = min(((nc + 31) // 32) * 32, 960)
  nc_lw_arr = mx.array([nc, gx_lw], dtype=mx.int32)
  lw_flux_tot, ws_lw = lw_kern(
      inputs=[
          nc_lw_arr, lw_ci, lw_cf, plan_lw["gas_tables_mx"], plan_lw["meta_ints_mx"],
          bf_mx, bs_mx, cld_lw_mx, aer_lw_od, aer_lw_ssa, aer_lw_asy,
          mask_lw_mx, lw_bc_mx,
      ],
      grid=(gx_lw, g_block, 1),
      threadgroup=(32, g_block, 1),
      output_shapes=[
          (2 * n_probs_lw, nz + 1, nc),
          ((4 * n_probs_lw) * g_block, nz, gx_lw),
      ],
      output_dtypes=[mx.float32, mx.float32],
  )
  del ws_lw

  mps_dev = jax.devices("mps")[0]
  if n_day == 0:
    mx.eval(lw_flux_tot)
    lw_j = jax.device_put(np.array(lw_flux_tot, copy=False), mps_dev)
    sw_j = jax.device_put(
        np.zeros((2 * n_probs_sw, nz + 1, nc), dtype=np.float32), mps_dev
    )
    dir_j = jax.device_put(np.zeros((n_probs_sw, nc), dtype=np.float32), mps_dev)
  else:
    # --- Enqueue SW kernels onto same MLX stream back-to-back ---
    solar_frac_mx = _get_solar_frac_mx(optics_lib)
    if (
        isinstance(sfc_alb_dir, jax.Array)
        and isinstance(sfc_alb_dif, jax.Array)
        and sfc_alb_dir.shape == (n_bnd_sw, nc)
        and sfc_alb_dif.shape == (n_bnd_sw, nc)
        and sfc_alb_dir.dtype == jnp.float32
        and sfc_alb_dif.dtype == jnp.float32
    ):
      alb_bnd_mx = mx.stack([_as_mx(sfc_alb_dir), _as_mx(sfc_alb_dif)], axis=0)
    else:
      adir_np = _sw_albedo_band_np(
          sfc_alb_dir, atmos_state.sfc_alb, nc, n_bnd_sw, "sfc_alb_dir"
      )
      adif_np = _sw_albedo_band_np(
          sfc_alb_dif, atmos_state.sfc_alb, nc, n_bnd_sw, "sfc_alb_dif"
      )
      alb_bnd_mx = mx.array(
          np.ascontiguousarray(np.stack([adir_np, adif_np], axis=0))
      )
    night_cols_np = np.flatnonzero(is_night_np).astype(np.int32)
    col_perm_mx = mx.array(np.concatenate([day_cols_np, night_cols_np]))
    p_int_mx = mx.contiguous(p_mx[1 : nz + 1])
    t_int_mx = mx.contiguous(t_mx[1 : nz + 1])
    m_int_mx = mx.contiguous(m_mx[1 : nz + 1])
    sw_bc_mx = _as_mx(sw_bc_j)
    cld_sw_mx = (
        _eval_cloud_by_band_metal(
            optics_lib, False, nz, nc,
            cloud_r_eff_liq, cloud_path_liq, cloud_r_eff_ice, cloud_path_ice,
            cloud_tau_scale_liq, cloud_tau_scale_ice,
        )
        if has_cloud
        else mx.zeros((1,), dtype=mx.float32)
    )
    aer_sw_od, aer_sw_ssa, aer_sw_asy = _aer_to_mx_triple(
        aerosol_optics_sw if has_aer_sw else None, nz
    )
    mask_sw_mx = (
        _stage_cloud_mask(
            cloud_mask_sw_per_gpt, mask_sw_j, nz, plan_sw["n_gpt"], nc,
            per_gpt_axis,
        )
        if has_mask_sw
        else _as_mx(mask_sw_j)
    )
    v_sw_mx = {
        k: (
            mx.contiguous(vmr_mx_list[slot][1 : nz + 1])
            if vmr_mx_list[slot].ndim > 0 and vmr_mx_list[slot].shape[0] != nz
            else vmr_mx_list[slot]
        )
        for k, slot in sw_vmr_slots.items()
    }
    sw_ci, sw_cf = _eval_cell_interp_compiled(
        plan_sw, p_int_mx, t_int_mx, m_int_mx, v_sw_mx,
        col_perm_mx=col_perm_mx, n_active=n_day,
    )
    sw_kern = _get_sw_kernel(plan_sw, nz, has_mask_sw, prob_sw)
    gx_sw = min(((n_day + 31) // 32) * 32, 960)
    nc_sw_arr = mx.array([nc, gx_sw, n_day], dtype=mx.int32)
    sw_ws_slots = max(n_probs_sw + 2, 5 * n_probs_sw)
    sw_flux_tot, sw_dir_tot, ws_sw = sw_kern(
        inputs=[
            nc_sw_arr, sw_ci, sw_cf, plan_sw["gas_tables_mx"], plan_sw["meta_ints_mx"],
            solar_frac_mx, alb_bnd_mx, cld_sw_mx, aer_sw_od, aer_sw_ssa, aer_sw_asy,
            mask_sw_mx, sw_bc_mx, col_perm_mx,
        ],
        grid=(gx_sw, g_block, 1),
        threadgroup=(32, g_block, 1),
        output_shapes=[
            (2 * n_probs_sw, nz + 1, nc),
            (n_probs_sw, nc),
            (sw_ws_slots * g_block, nz, gx_sw),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    del ws_sw
    mx.eval(lw_flux_tot, sw_flux_tot, sw_dir_tot)
    lw_j = jax.device_put(np.array(lw_flux_tot, copy=False), mps_dev)
    sw_j = jax.device_put(np.array(sw_flux_tot, copy=False), mps_dev)
    dir_j = jax.device_put(np.array(sw_dir_tot, copy=False), mps_dev)

  solved_lw, solved_sw = _get_lw_sw_flux_unpack_jit(
      n_probs_lw, n_probs_sw, out_dtype
  )(lw_j, sw_j, dir_j)

  lw_out: dict[str, jax.Array] = {}
  for pref in prefixes:
    fu, fd, fn = solved_lw[pref_to_idx_lw[pref]]
    lw_out[f"{pref}flux_up"] = fu
    lw_out[f"{pref}flux_down"] = fd
    lw_out[f"{pref}flux_net"] = fn

  sw_out: dict[str, jax.Array] = {}
  for pref in prefixes:
    fu, fd, fn, fdir = solved_sw[pref_to_idx_sw[pref]]
    sw_out[f"{pref}flux_up"] = fu
    sw_out[f"{pref}flux_down"] = fd
    sw_out[f"{pref}flux_net"] = fn
    sw_out[f"{pref}flux_down_dir_sfc"] = fdir
  return lw_out, sw_out
