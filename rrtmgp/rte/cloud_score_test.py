"""First-order cloud-sampling score and spectral-reduction checks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rrtmgp.rte.two_stream import _cloud_score_fluxes, _spectral_sum_zc


def test_recovers_missing_cloud_area_response_without_changing_values():
    masks = jnp.array([[[False], [True]]])
    load = 0.7

    def outcomes(c):
        return masks[0].astype(c.dtype) * (-jnp.expm1(-load / c[0, 0]))

    def estimate(c, correct):
        logp = jnp.log(jnp.concatenate([1 - c, c], axis=0))
        weights = jax.lax.stop_gradient(jnp.exp(logp))
        f = outcomes(c)
        if correct:
            corrected = _cloud_score_fluxes(
                {"flux_up": f, "clear_flux_up": jnp.zeros_like(f)}, logp
            )
            f = corrected["flux_up"]
        return jnp.sum(weights * f)

    cf = jnp.array([[0.3]])
    def expected(c):
        return c[0, 0] * (-jnp.expm1(-load / c[0, 0]))
    assert jax.grad(lambda c: estimate(c, False))(cf)[0, 0] < 0
    assert jax.grad(expected)(cf)[0, 0] > 0
    np.testing.assert_allclose(
        jax.grad(lambda c: estimate(c, True))(cf), jax.grad(expected)(cf), rtol=1e-6
    )
    logp = jnp.log(jnp.concatenate([1 - cf, cf], axis=0))
    f = outcomes(cf)
    corrected = _cloud_score_fluxes(
        {"flux_up": f, "clear_flux_up": jnp.zeros_like(f)}, logp
    )
    np.testing.assert_array_equal(corrected["flux_up"], f)


def test_clear_sky_and_aerosol_free_control_variates():
    p = jnp.array([[0.25], [0.75]])
    fields = {
        "flux_up": jnp.array([[4.0], [6.0]]),
        "clear_flux_up": jnp.array([[1.0], [2.0]]),
        "aerosol_free_flux_up": jnp.array([[3.0], [5.0]]),
        "aerosol_free_clear_flux_up": jnp.array([[0.5], [1.0]]),
    }
    actual = _cloud_score_fluxes(fields, jnp.log(p))
    for k in fields:
        np.testing.assert_array_equal(actual[k], fields[k])
    tangent = jax.jvp(
        lambda lp: _cloud_score_fluxes(fields, lp), (jnp.log(p),), (jnp.ones_like(p),)
    )[1]
    np.testing.assert_array_equal(tangent["clear_flux_up"], 0.0)
    np.testing.assert_array_equal(tangent["aerosol_free_clear_flux_up"], 0.0)
    np.testing.assert_array_equal(
        tangent["flux_up"], fields["flux_up"] - fields["clear_flux_up"]
    )
    np.testing.assert_array_equal(
        tangent["aerosol_free_flux_up"],
        fields["aerosol_free_flux_up"] - fields["aerosol_free_clear_flux_up"],
    )


def test_spectral_padding_excludes_nonexistent_gpoints():
    selector = jnp.zeros((2, 3), dtype=jnp.int32)
    init = {"flux_up": jnp.zeros((1,)), "clear_flux_up": jnp.zeros((1,))}

    def solve(i, sel):
        del i, sel
        return {"flux_up": jnp.ones((3, 1)) * 2, "clear_flux_up": jnp.ones((3, 1))}

    def summed(lp):
        return _spectral_sum_zc(solve, selector, 5, 2, 3, True, init, lp)[
            "flux_up"
        ].sum()

    lp = jnp.zeros((5, 1))
    np.testing.assert_array_equal(summed(lp), 10.0)
    np.testing.assert_array_equal(jax.grad(summed)(lp), jnp.ones_like(lp))


def test_rejects_log_probability_with_wrong_shape():
    init = {"flux_up": jnp.zeros((2,))}
    with pytest.raises(ValueError, match="shape"):
        _spectral_sum_zc(
            lambda i, sel: {},
            jnp.zeros((1, 2)),
            2,
            1,
            2,
            False,
            init,
            jnp.zeros((2, 3)),
        )
