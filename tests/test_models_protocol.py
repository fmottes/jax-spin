"""Tests for the generic conditional-logit model protocol."""

import equinox as eqx
import jax
import jax.numpy as jnp
from model_conformance import OracleIsingModel, assert_model_conforms

from jax_spin.estimation import rao_blackwell_moments
from jax_spin.models import Independent, Interpolated, Ising, default_filter_spec


def _couplings() -> jnp.ndarray:
    return jnp.array([[0.0, 0.3, -0.1], [0.3, 0.0, 0.2], [-0.1, 0.2, 0.0]])


def test_default_and_optimized_protocols_conform():
    J = _couplings()
    h = jnp.array([0.1, -0.2, 0.05])
    states = jnp.array([[1, -1, 1], [-1, -1, 1], [1, 1, -1]])
    assert_model_conforms(OracleIsingModel(J, h), states)
    assert_model_conforms(Ising(J, h), states)


def test_scalar_logit_is_exact_local_field_expression():
    model = Ising(_couplings(), jnp.array([0.1, -0.2, 0.05]))
    state = jnp.array([1, -1, 1])
    for idx in range(model.n_spins):
        assert jnp.array_equal(
            model.conditional_logit(state, idx), 2.0 * model.local_field(state, idx)
        )


def test_pseudolikelihood_conditional_identity():
    J = _couplings()
    h = jnp.array([0.1, -0.2, 0.05])
    model = Ising(J, h)
    oracle = OracleIsingModel(J, h)
    state = jnp.array([1, -1, 1])
    expected = jnp.sum(jax.nn.softplus(-state * model.conditional_logits(state)))
    assert jnp.array_equal(model.neg_log_pseudolikelihood(state), expected)
    assert jnp.allclose(oracle.neg_log_pseudolikelihood(state), expected, atol=1e-6)
    assert oracle.project_invariants() is oracle
    assert oracle.project_gradient(oracle) is oracle


def test_rao_blackwell_matches_previous_ising_expression():
    model = Ising(_couplings(), jnp.array([0.1, -0.2, 0.05]))
    X = jnp.array([[1, -1, 1], [-1, -1, 1], [1, 1, -1]], dtype=jnp.float32)
    m, corr = rao_blackwell_moments(model, X)
    cond_mean = jnp.tanh(X @ model.J + model.h)
    expected_m = jnp.mean(cond_mean, axis=0)
    cross = (X / X.shape[0]).T @ cond_mean
    expected_corr = (cross + cross.T) / 2
    expected_corr = expected_corr.at[jnp.diag_indices(model.n_spins)].set(1)
    assert jnp.allclose(m, expected_m, atol=1e-7)
    assert jnp.allclose(corr, expected_corr, atol=1e-7)


def test_jitted_construction_skips_eager_value_validation():
    state = jnp.ones(3)

    @jax.jit
    def energy(J, h):
        return Ising(J, h).energy(state)

    assert jnp.isfinite(energy(_couplings(), jnp.zeros(3)))


def test_interpolated_repr_on_partitioned_equinox_tree():
    interp = Interpolated(
        Independent(jnp.array([0.1, -0.2, 0.3])),
        Ising(_couplings(), jnp.array([0.1, -0.2, 0.05])),
        beta=0.5,
    )
    assert 'Interpolated' in repr(interp)
    assert 'n_spins=3' in repr(interp)

    dyn, static = eqx.partition(interp, eqx.is_array)
    assert isinstance(repr(dyn), str)
    assert isinstance(repr(static), str)

    dyn_spec, static_spec = eqx.partition(interp, default_filter_spec(interp))
    assert isinstance(repr(dyn_spec), str)
    assert isinstance(repr(static_spec), str)

    partial = eqx.tree_at(lambda m: m.model_a, interp, None)
    assert isinstance(repr(partial), str)
