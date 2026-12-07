import chex
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array, Float, PRNGKeyArray

from differt.em import materials
from differt.em._fresnel import (
    fresnel_coefficients,
    reflection_coefficients,
    refraction_coefficients,
    refractive_index,
    slab_coefficients,
)


@pytest.mark.parametrize(
    ("mat_name", "expected"),
    [
        ("Vacuum", 1.0),
        ("Glass", 2.511971),
    ],
)
@jax.enable_x64()
def test_refractive_index(mat_name: str, expected: float) -> None:
    frequency = 1e9  # Hz
    mat = materials[mat_name]
    eta = mat.relative_permittivity(frequency)
    got = refractive_index(eta)
    chex.assert_trees_all_close(got, expected)


def test_fresnel_coefficients(key: PRNGKeyArray) -> None:
    key_n_1, key_n_2 = jax.random.split(key, 2)

    n_1 = jax.random.uniform(key_n_1, (100,), minval=0.01, maxval=2.0)
    n_2 = jax.random.uniform(key_n_2, (100,), minval=0.01, maxval=2.0)

    n_r = (n_2 / n_1).astype(jnp.complex64)
    theta_i = jnp.linspace(0, jnp.pi / 2)
    cos_theta_i = jnp.cos(theta_i)
    n_r = n_r[..., None]
    cos_theta_i = cos_theta_i[None, ...]

    (r_s, r_p), (t_s, t_p) = fresnel_coefficients(n_r, cos_theta_i)

    theta_c = jnp.arcsin(jnp.minimum(n_r, 1.0))

    for array in (r_s, r_p, t_s, t_p):
        chex.assert_tree_all_finite(jnp.where(theta_i <= theta_c, array, 0.0))

    chex.assert_trees_all_equal((r_s, r_p), reflection_coefficients(n_r, cos_theta_i))

    chex.assert_trees_all_equal((t_s, t_p), refraction_coefficients(n_r, cos_theta_i))

    chex.assert_trees_all_close(t_s, r_s + 1, atol=1e-6)
    chex.assert_trees_all_close(n_r * t_p, r_p + 1, atol=1e-6)


def test_reflection_coefficients() -> None:
    n_r = jnp.array(1.5)  # Glass

    # 1. Normal incidence
    cos_theta_i = jnp.array(1.0)

    got_r_s, got_r_p = reflection_coefficients(n_r, cos_theta_i)

    chex.assert_trees_all_equal(got_r_s, -got_r_p)

    # 2. 45-degree incidence
    cos_theta_i = jnp.cos(jnp.pi / 2)

    got_r_s, got_r_p = reflection_coefficients(n_r, cos_theta_i)
    chex.assert_trees_all_close(got_r_s**2, -got_r_p)

    # 3. Brewster's angle
    theta_b = jnp.arctan(n_r)
    cos_theta_i = jnp.cos(theta_b)

    _, got_r_p = reflection_coefficients(n_r, cos_theta_i)

    chex.assert_trees_all_equal(got_r_p, 0 + 0j)

    # 4. Total reflection
    n_r = 1 / jnp.array(1.5)
    theta_i = jnp.arcsin(n_r / 1.0)

    cos_theta_i = jnp.cos(theta_i)

    got_r_s, got_r_p = reflection_coefficients(n_r, cos_theta_i)

    chex.assert_trees_all_equal(got_r_s, 1 + 0j)
    chex.assert_trees_all_equal(got_r_p, 1 + 0j)


@jax.enable_x64()
def test_fresnel_coefficients_complex128() -> None:
    n_r = jnp.array(1.5 + 0.1j, dtype=jnp.complex128)
    cos_theta_i = jnp.array(0.5, dtype=jnp.float64)
    (r_s, r_p), (t_s, t_p) = fresnel_coefficients(n_r, cos_theta_i)

    assert r_s.dtype == jnp.complex128
    assert r_p.dtype == jnp.complex128
    assert t_s.dtype == jnp.complex128
    assert t_p.dtype == jnp.complex128


def test_slab_coefficients_real_tir_thick_lossy_and_critical_grad() -> None:
    # Real glass-to-air TIR must be finite with evanescent decay |T| <= 1
    n_r = jnp.asarray(1.0 / 1.5)
    cos_i = jnp.asarray(0.2)  # past critical angle
    (r_s, r_p), (t_s, t_p) = slab_coefficients(n_r, cos_i, 0.5, 0.1)
    for arr in (r_s, r_p, t_s, t_p):
        assert jnp.isfinite(arr)
    assert float(jnp.abs(t_s)) <= 1.0 + 1e-5
    assert float(jnp.abs(t_p)) <= 1.0 + 1e-5

    # Thick lossy slab in complex64 must not overflow
    (r_sl, r_pl), (t_sl, t_pl) = slab_coefficients(
        jnp.asarray(2.3 - 0.2j, dtype=jnp.complex64),
        jnp.asarray(0.8, dtype=jnp.float32),
        jnp.asarray(5.0, dtype=jnp.float32),
        jnp.asarray(0.01, dtype=jnp.float32),
    )
    for arr in (r_sl, r_pl, t_sl, t_pl):
        assert jnp.isfinite(arr)

    # Finite gradient at critical angle where radicand == 0
    cos_crit = jnp.sqrt(1.0 - n_r * n_r)

    def rs_mag(c: Float[Array, ""]) -> Float[Array, ""]:
        (rs, _), _ = fresnel_coefficients(n_r, c)
        return jnp.real(rs)

    assert jnp.isfinite(jax.grad(rs_mag)(cos_crit))
