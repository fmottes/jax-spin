"""Tests for anchored local-field potentials."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from jax_spin.models import (
    IdentityPotential,
    PerSitePotential,
    PiecewiseLinearPotential,
    Potential,
)


def test_piecewise_interpolation_anchor_and_clamping():
    potential = PiecewiseLinearPotential(
        jnp.array([-2.0, -0.5, 1.0]), jnp.array([1.0, 3.0, 7.0])
    )
    x = jnp.array([-3.0, -0.5, 0.0, 0.25, 2.0])
    raw = jnp.interp(x, potential.knots, potential.values)
    anchor = jnp.interp(0.0, potential.knots, potential.values)
    assert jnp.allclose(potential(x), raw - anchor)
    assert potential(jnp.asarray(0.0)) == 0


def test_gradient_wrt_values_matches_finite_difference():
    knots = jnp.array([-1.0, 0.2, 2.0])
    values = jnp.array([0.5, -0.3, 1.2])

    def objective(v):
        return PiecewiseLinearPotential(knots, v)(jnp.asarray(0.7))

    grad = jax.grad(objective)(values)
    eps = 1e-3
    finite = jnp.stack(
        [
            (objective(values.at[i].add(eps)) - objective(values.at[i].add(-eps)))
            / (2 * eps)
            for i in range(values.size)
        ]
    )
    assert jnp.allclose(grad, finite, atol=2e-4)


def test_per_site_matches_rowwise_reference_for_matrix_input():
    knots = jnp.array([[-2.0, 0.0, 2.0], [-1.0, 0.5, 3.0]])
    values = jnp.array([[1.0, 0.0, 2.0], [-2.0, 1.0, 4.0]])
    x = jnp.array([[-1.0, 0.5], [-0.5, 2.0]])
    potential = PerSitePotential(knots, values)
    expected = jnp.stack(
        [PiecewiseLinearPotential(knots[i], values[i])(x[i]) for i in range(2)]
    )
    assert jnp.allclose(potential(x), expected)
    with pytest.raises(ValueError, match='leading dimension'):
        potential(jnp.zeros((3, 2)))


def test_identity_has_no_parameters_and_is_passthrough():
    identity = IdentityPotential()
    assert isinstance(identity, Potential)
    x = jnp.array([-2.0, 0.0, 3.0])
    assert jnp.array_equal(identity(x), x)
    assert eqx.filter(identity, eqx.is_inexact_array) == IdentityPotential()


def test_potential_abc_hierarchy():
    assert issubclass(IdentityPotential, Potential)
    assert issubclass(PiecewiseLinearPotential, Potential)
    assert issubclass(PerSitePotential, Potential)
    with pytest.raises(TypeError):
        Potential()  # type: ignore[abstract]


def test_frozen_knots_convention_and_uniform_constructor():
    potential = PiecewiseLinearPotential.uniform(4, 2.0)
    assert PiecewiseLinearPotential.frozen_fields == ('knots',)
    assert potential.knots.shape == (5,)
    assert jnp.array_equal(potential.values, jnp.zeros(5))
    assert repr(IdentityPotential()) == 'IdentityPotential()'
    assert 'PiecewiseLinearPotential' in repr(potential)

    per_site = PerSitePotential.uniform(3, 4, 2.0)
    assert PerSitePotential.frozen_fields == ('knots',)
    assert per_site.n_spins == 3
    assert per_site.knots.shape == (3, 5)
    assert jnp.array_equal(per_site.values, jnp.zeros((3, 5)))
    assert jnp.array_equal(per_site.knots[0], potential.knots)
    assert 'PerSitePotential' in repr(per_site)

    # Plain Python sequences are converted via jnp.asarray
    p_list = PiecewiseLinearPotential([-1.0, 1.0], [0.0, 2.0])
    assert isinstance(p_list.knots, jax.Array)
    ps_list = PerSitePotential([[-1.0, 1.0], [-2.0, 2.0]], [[0.0, 1.0], [0.0, 2.0]])
    assert isinstance(ps_list.knots, jax.Array)

    for bad_int in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match='n_segments'):
            PiecewiseLinearPotential.uniform(bad_int, 2.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='n_spins'):
            PerSitePotential.uniform(bad_int, 4, 2.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='n_segments'):
            PerSitePotential.uniform(2, bad_int, 2.0)  # type: ignore[arg-type]
    for bad_h_max in (0.0, -1.0, True, float('inf'), float('nan')):
        with pytest.raises(ValueError, match='h_max'):
            PiecewiseLinearPotential.uniform(4, bad_h_max)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='h_max'):
            PerSitePotential.uniform(2, 4, bad_h_max)  # type: ignore[arg-type]


def test_uniform_potentials_respect_dtype():
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update('jax_enable_x64', True)
        p_auto64 = PiecewiseLinearPotential.uniform(4, 2.0)
        ps_auto64 = PerSitePotential.uniform(3, 4, 2.0)
        assert p_auto64.knots.dtype == jnp.float64
        assert p_auto64.values.dtype == jnp.float64
        assert ps_auto64.knots.dtype == jnp.float64
        assert ps_auto64.values.dtype == jnp.float64

        p64 = PiecewiseLinearPotential.uniform(4, 2.0, dtype=jnp.float64)
        ps64 = PerSitePotential.uniform(3, 4, 2.0, dtype=jnp.float64)
        assert p64.knots.dtype == jnp.float64
        assert p64.values.dtype == jnp.float64
        assert ps64.knots.dtype == jnp.float64
        assert ps64.values.dtype == jnp.float64

        p32 = PiecewiseLinearPotential.uniform(4, 2.0, dtype=jnp.float32)
        ps32 = PerSitePotential.uniform(3, 4, 2.0, dtype=jnp.float32)
        assert p32.knots.dtype == jnp.float32
        assert ps32.knots.dtype == jnp.float32

        jax.config.update('jax_enable_x64', False)
        p_auto32 = PiecewiseLinearPotential.uniform(4, 2.0)
        ps_auto32 = PerSitePotential.uniform(3, 4, 2.0)
        assert p_auto32.knots.dtype == jnp.float32
        assert ps_auto32.knots.dtype == jnp.float32
    finally:
        jax.config.update('jax_enable_x64', prev_x64)
