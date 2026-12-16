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

"""The Apple Silicon (`mps`) paths of the column-minor solve.

The fused Metal kernels of `metal_kernels` run only on `mps` with MLX, so
their parity with the pure-JAX solve is checked there alone. The dispatch
helpers run everywhere; the MLX staging of cloud masks wherever MLX imports
(its CPU build included); and the pure-JAX `mps` forms of the solve on any
backend, with the backend's name faked.
"""

import dataclasses
from pathlib import Path
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from rrtmgp import rrtmgp
from rrtmgp.config import radiative_transfer
from rrtmgp.rte import metal_kernels

_ROOT = Path(rrtmgp.__file__).resolve().parent
_N_GPT_LW = 128
_N_GPT_SW = 112


def _solver() -> rrtmgp.RRTMGP:
  data_dir = _ROOT / 'optics' / 'rrtmgp_data'
  cfg = radiative_transfer.RadiativeTransfer(
      optics=radiative_transfer.OpticsParameters(
          optics=radiative_transfer.RRTMOptics(
              longwave_nc_filepath=str(data_dir / 'rrtmgp-gas-lw-g128.nc'),
              shortwave_nc_filepath=str(data_dir / 'rrtmgp-gas-sw-g112.nc'),
              cloud_longwave_nc_filepath=str(data_dir / 'cloudysky_lw.nc'),
              cloud_shortwave_nc_filepath=str(data_dir / 'cloudysky_sw.nc'),
          )
      ),
      atmospheric_state_cfg=radiative_transfer.AtmosphericStateCfg(
          vmr_global_mean_filepath=str(
              _ROOT / 'optics' / 'test_data' / 'vmr_global_means.json'
          ),
      ),
      do_clear_sky=True,
      save_lw_sw_heating_rates=True,
  )
  return rrtmgp.RRTMGP(radiative_transfer_cfg=cfg, dz=100.0)


def _call(nz: int, nc: int, seed: int = 7) -> dict:
  """`compute_heating_rate_zc` arguments with clouds, aerosols and masks.

  The zenith angles span day and night columns; the McICA masks are
  `(nz, n_gpt, nc)` booleans (`mask_lw`, `mask_sw`, outside the arguments).
  """
  rng = np.random.default_rng(seed)
  nzh = nz + 2

  def uniform(lo, hi, shape):
    return jnp.asarray(rng.uniform(lo, hi, shape).astype(np.float32))

  def aerosol(n_bnd, od, ssa, asy):
    return {
        'optical_depth': uniform(0.0, od, (n_bnd, nzh, nc)),
        'ssa': uniform(*ssa, (n_bnd, nzh, nc)),
        'asymmetry_factor': uniform(*asy, (n_bnd, nzh, nc)),
    }

  p = np.geomspace(101300.0, 50.0, nzh, dtype=np.float32)[:, None]
  return dict(
      q_t=uniform(1e-5, 1.5e-2, (nzh, nc)),
      temperature=uniform(210.0, 295.0, (nzh, nc)),
      sfc_temperature=uniform(275.0, 305.0, (nc,)),
      p_ref_zc=jnp.asarray(np.broadcast_to(p, (nzh, nc))),
      cloud_r_eff_liq=uniform(5e-6, 18e-6, (nz, nc)),
      cloud_path_liq=uniform(0.0, 0.08, (nz, nc)),
      cloud_r_eff_ice=uniform(15e-6, 60e-6, (nz, nc)),
      cloud_path_ice=uniform(0.0, 0.03, (nz, nc)),
      cloud_tau_scale_liq=uniform(0.7, 1.0, (nc,)),
      cloud_tau_scale_ice=0.85,
      aerosol_optics_lw=aerosol(16, 0.02, (0.1, 0.6), (0.1, 0.7)),
      aerosol_optics_sw=aerosol(14, 0.05, (0.6, 0.98), (0.4, 0.75)),
      zenith=jnp.asarray(np.linspace(0.2, 1.9, nc, dtype=np.float32)),
      irrad=1361.0,
      sfc_alb=0.15,
      sfc_emis=0.97,
      clear_sky_fluxes=True,
      aerosol_free_fluxes=True,
      mask_lw=rng.random((nz, _N_GPT_LW, nc)) > 0.4,
      mask_sw=rng.random((nz, _N_GPT_SW, nc)) > 0.4,
  )


def _g_leading_with_halos(mask: np.ndarray) -> np.ndarray:
  """`(nz, n_gpt, nc)` -> the `per_gpt_axis=0` layout `(n_gpt, nz + 2, nc)`."""
  return np.swapaxes(np.pad(mask, ((1, 1), (0, 0), (0, 0))), 0, 1)


def _assert_outputs_close(test, got, want, rtol, atol, label=''):
  test.assertEqual(set(got), set(want))
  for k in want:
    np.testing.assert_allclose(
        np.asarray(got[k]), np.asarray(want[k]), rtol=rtol, atol=atol,
        err_msg=f'{label}{k}',
    )


class DispatchTest(unittest.TestCase):
  """The choice between the Metal kernels and the pure-JAX solve."""

  def test_problem_plan_gray_code_order_and_deduplication(self):
    plan_fn = metal_kernels._problem_plan  # pylint: disable=protected-access
    prefixes = ['', 'clear_', 'aerosol_free_', 'aerosol_free_clear_']
    specs, idx = plan_fn(prefixes, has_cloud=True, has_aer=True)
    # Consecutive problems must differ in at most one flag:
    # (False, False) -> (False, True) -> (True, True) -> (True, False).
    self.assertEqual(
        specs,
        ((False, False), (False, True), (True, True), (True, False)),
    )
    self.assertEqual(idx['aerosol_free_clear_'], 0)
    self.assertEqual(idx['clear_'], 1)
    self.assertEqual(idx[''], 2)
    self.assertEqual(idx['aerosol_free_'], 3)

    # Without aerosol, `aerosol_free_` aliases all-sky and `aerosol_free_clear_`
    # aliases `clear_`, reducing 4 prefixes to 2 unique problems.
    specs_no_aer, idx_no_aer = plan_fn(prefixes, has_cloud=True, has_aer=False)
    self.assertEqual(specs_no_aer, ((False, False), (True, False)))
    self.assertEqual(idx_no_aer['clear_'], idx_no_aer['aerosol_free_clear_'])
    self.assertEqual(idx_no_aer[''], idx_no_aer['aerosol_free_'])

  def test_has_tracer_detects_jitted_tracer_leaves(self):
    x = jnp.ones((3, 4), dtype=jnp.float32)
    self.assertFalse(metal_kernels.has_tracer(x, {'a': x}, None))
    seen = []

    @jax.jit
    def _traced(arr):
      seen.append(metal_kernels.has_tracer({'nested': (arr, None)}))
      return arr + 1.0

    _ = _traced(x)
    self.assertEqual(seen, [True])

  def test_has_tracer_searches_dataclass_fields(self):
    # `AtmosphericState` is a plain dataclass, not a pytree: a solve traced
    # through `zenith` alone must still stay on the pure-JAX path.
    atm_state = _solver().atmospheric_state
    self.assertFalse(metal_kernels.has_tracer(atm_state))
    seen = []

    @jax.jit
    def _traced(zenith):
      seen.append(
          metal_kernels.has_tracer(
              None, dataclasses.replace(atm_state, zenith=zenith)
          )
      )
      return zenith

    _ = _traced(jnp.float32(0.3))
    self.assertEqual(seen, [True])

  def test_can_solve_needs_mps_and_mlx(self):
    t = jnp.ones((10, 4), dtype=jnp.float32)
    with mock.patch.object(metal_kernels, '_MLX_AVAILABLE', True):
      self.assertEqual(
          metal_kernels.can_solve(t), jax.default_backend() == 'mps'
      )
      with mock.patch.object(jax, 'default_backend', lambda: 'mps'):
        self.assertTrue(metal_kernels.can_solve(t))
        too_deep = jnp.ones((metal_kernels._MAX_NZ + 3, 4))  # pylint: disable=protected-access
        self.assertFalse(metal_kernels.can_solve(too_deep))
    with mock.patch.object(metal_kernels, '_MLX_AVAILABLE', False):
      with mock.patch.object(jax, 'default_backend', lambda: 'mps'):
        self.assertFalse(metal_kernels.can_solve(t))


@unittest.skipIf(metal_kernels.mx is None, 'MLX is not installed.')
class StageCloudMaskTest(unittest.TestCase):
  """A pre-staged MLX cloud mask reaches the kernels in their layout."""

  def test_every_accepted_layout_reaches_the_kernel_layout(self):
    mx = metal_kernels.mx
    nz, n_gpt, nc = 5, 7, 3
    mask = np.random.default_rng(0).random((nz, n_gpt, nc)) > 0.5
    want = mask.astype(np.uint8)
    with_halos = np.pad(mask, ((1, 1), (0, 0), (0, 0)))
    for name, arr, per_gpt_axis in (
        ('(nz, n_gpt, nc)', mask, 1),
        ('(nz + 2, n_gpt, nc)', with_halos, 1),
        ('(n_gpt, nz, nc)', np.swapaxes(mask, 0, 1), 0),
        ('(n_gpt, nz + 2, nc)', np.swapaxes(with_halos, 0, 1), 0),
    ):
      for dtype in (np.bool_, np.uint8):
        staged = metal_kernels._stage_cloud_mask(  # pylint: disable=protected-access
            mx.array(arr.astype(dtype)), None, nz, n_gpt, nc, per_gpt_axis
        )
        self.assertEqual(staged.dtype, mx.uint8, name)
        np.testing.assert_array_equal(np.array(staged), want, err_msg=name)

  def test_a_mask_of_the_wrong_shape_is_refused(self):
    mx = metal_kernels.mx
    with self.assertRaisesRegex(ValueError, 'g-points'):
      metal_kernels._stage_cloud_mask(  # pylint: disable=protected-access
          mx.zeros((5, 6, 3), dtype=mx.uint8), None, 5, 7, 3, 1
      )


class PureJaxMpsTest(unittest.TestCase):
  """The pure-JAX `mps` forms of the solve (MPS without MLX, or traced)."""

  def test_matches_the_default_solve(self):
    call = _call(nz=4, nc=8)
    mask_lw, mask_sw = call.pop('mask_lw'), call.pop('mask_sw')
    # The g-point-leading layout with halos: the most reshaping on the way.
    call.update(
        cloud_mask_lw_per_gpt=jnp.asarray(_g_leading_with_halos(mask_lw)),
        cloud_mask_sw_per_gpt=jnp.asarray(_g_leading_with_halos(mask_sw)),
        per_gpt_axis=0,
    )
    t = call.pop('temperature')

    def solve(t_in):
      # Jitted (much faster to run here than op by op), the call takes the
      # pure-JAX path on `mps` whether or not MLX is installed.
      solver = _solver()
      return jax.jit(
          lambda t: solver.compute_heating_rate_zc(temperature=t, **call)
      )(t_in)

    want = solve(t)
    jax.clear_caches()
    try:
      with mock.patch.object(jax, 'default_backend', lambda: 'mps'):
        got = solve(t)
    finally:
      # Nothing traced as `mps` may outlive the patch.
      jax.clear_caches()
    _assert_outputs_close(self, got, want, rtol=2e-4, atol=5e-3)


@unittest.skipUnless(
    jax.default_backend() == 'mps' and metal_kernels.is_available(),
    'The Metal kernels need the `mps` backend and MLX.',
)
class MetalParityTest(unittest.TestCase):
  """The Metal kernels against the pure-JAX solve, on Apple Silicon."""

  def test_matches_pure_jax(self):
    # pylint: disable=protected-access
    from rrtmgp.rte import two_stream  # pylint: disable=g-import-not-at-top

    mx = metal_kernels.mx
    solver = _solver()
    call = _call(nz=12, nc=40)
    mask_lw, mask_sw = call.pop('mask_lw'), call.pop('mask_sw')
    call.update(
        cloud_mask_lw_per_gpt=jnp.asarray(mask_lw),
        cloud_mask_sw_per_gpt=jnp.asarray(mask_sw),
    )
    t = call.pop('temperature')
    got_metal = solver.compute_heating_rate_zc(temperature=t, **call)
    # Traced, the call takes the pure-JAX path (`has_tracer`).
    got_jax = jax.jit(
        lambda t_in: solver.compute_heating_rate_zc(temperature=t_in, **call)
    )(t)
    _assert_outputs_close(self, got_metal, got_jax, rtol=2e-4, atol=5e-3)

    # Pre-staged MLX uint8 masks, in the kernel layout and in the
    # g-point-leading layout with halos, give the same fluxes bit for bit.
    layouts = ((1, lambda m: m), (0, _g_leading_with_halos))
    for per_gpt_axis, to_layout in layouts:
      got_mx_mask = solver.compute_heating_rate_zc(
          temperature=t,
          **{
              **call,
              'cloud_mask_lw_per_gpt': mx.array(
                  to_layout(mask_lw).astype(np.uint8)
              ),
              'cloud_mask_sw_per_gpt': mx.array(
                  to_layout(mask_sw).astype(np.uint8)
              ),
              'per_gpt_axis': per_gpt_axis,
          },
      )
      _assert_outputs_close(
          self, got_mx_mask, got_metal, rtol=1e-6, atol=1e-6,
          label=f'mx mask, per_gpt_axis={per_gpt_axis}: ',
      )

    # The standalone `solve_lw_zc` (`solve_lw_zc_metal`) and `solve_sw_zc`
    # (`solve_sw_zc_metal`).
    p, q_t = call['p_ref_zc'], call['q_t']
    atm_state = solver._atmospheric_state(
        call['zenith'], call['irrad'], call['sfc_alb'], call['sfc_emis']
    )
    vmr = solver._vmr_fields(atm_state, p, None, q_t, jnp.zeros_like(q_t))
    mol = rrtmgp._air_molecules_per_area(p, vmr['h2o'], 0)
    clouds = dict(
        cloud_r_eff_liq=call['cloud_r_eff_liq'],
        cloud_path_liq=call['cloud_path_liq'],
        cloud_r_eff_ice=call['cloud_r_eff_ice'],
        cloud_path_ice=call['cloud_path_ice'],
        with_clear_sky=True,
        with_aerosol_free=True,
    )

    def lw(t_in):
      return two_stream.solve_lw_zc(
          p, t_in, mol, solver.optics_lib, atm_state, vmr,
          call['sfc_temperature'], aerosol_optics=call['aerosol_optics_lw'],
          cloud_mask_per_gpt=jnp.asarray(mask_lw), **clouds,
      )

    def sw(t_in):
      return two_stream.solve_sw_zc(
          p, t_in, mol, solver.optics_lib, atm_state, vmr,
          aerosol_optics=call['aerosol_optics_sw'],
          cloud_mask_per_gpt=jnp.asarray(mask_sw), **clouds,
      )

    _assert_outputs_close(
        self, lw(t), jax.jit(lw)(t), rtol=2e-4, atol=5e-3, label='lw_zc: '
    )
    # `flux_net = flux_up - flux_down` subtracts ~900 W/m^2 fluxes where
    # MPSGraph's float32 reassociation in the traced solve shifts `flux_up` by
    # ~0.08.
    _assert_outputs_close(
        self, sw(t), jax.jit(sw)(t), rtol=2e-4, atol=0.1, label='sw_zc: '
    )


if __name__ == '__main__':
  unittest.main()
