"""Tests for the exactly normalized independent-spin model."""

import jax
import jax.numpy as jnp
import pytest
from model_conformance import assert_model_conforms

from jax_spin.estimation import all_states, log_partition, moments
from jax_spin.models import Independent


def test_conditionals_and_protocol_conformance():
    model = Independent([0.2, -0.4, 0.7])
    state = jnp.array([1, -1, 1])
    assert jnp.array_equal(model.conditional_logits(state), 2 * model.h)
    for idx in range(model.n_spins):
        assert model.local_field(state, idx) == model.h[idx]
        assert model.local_field(state, jnp.asarray(idx)) == model.h[idx]
        assert model.conditional_logit(state, idx) == 2 * model.h[idx]
    assert_model_conforms(model, all_states(model.n_spins))
    expected_nlpl = jnp.sum(jax.nn.softplus(-state * model.conditional_logits(state)))
    assert jnp.allclose(model.neg_log_pseudolikelihood(state), expected_nlpl)
    assert 'Independent' in repr(model)
    assert 'n_spins=3' in repr(model)


def test_log_prob_normalizes_and_log_partition_matches_enumeration():
    model = Independent(jnp.array([0.2, -0.4, 0.7]))
    states = all_states(model.n_spins)
    probabilities = jnp.exp(model.log_prob(states))
    assert jnp.allclose(jnp.sum(probabilities), 1.0, atol=1e-6)
    expected = jnp.sum(jnp.log(2 * jnp.cosh(model.h)))
    assert jnp.allclose(model.exact_log_partition(), expected, atol=1e-6)
    assert jnp.allclose(log_partition(model).log_z, expected, atol=1e-6)


def test_exact_samples_have_analytic_moments():
    model = Independent(jnp.array([0.2, -0.4, 0.7]))
    samples = model.sample(50_000, key=jax.random.PRNGKey(0))
    assert samples.shape == (50_000, 3)
    assert jnp.max(jnp.abs(jnp.mean(samples, axis=0) - jnp.tanh(model.h))) < 0.015
    exact_m, _ = moments(model)
    assert jnp.allclose(exact_m, jnp.tanh(model.h), atol=1e-6)


def test_from_data_uses_per_outcome_pseudocount_and_full_support():
    X = jnp.array([[1, -1], [1, -1], [-1, -1], [1, -1]])
    alpha = 2.0
    model = Independent.from_data(X, pseudocount=alpha)
    n_plus = jnp.array([3.0, 0.0])
    p_plus = (n_plus + alpha) / (X.shape[0] + 2 * alpha)
    expected_h = 0.5 * jnp.log(p_plus / (1 - p_plus))
    assert jnp.allclose(model.h, expected_h)
    assert jnp.all(jnp.isfinite(model.log_prob(all_states(2))))


def test_from_data_zero_pseudocount_and_saturation():
    X = jnp.array([[1, -1], [1, 1], [-1, 1], [1, -1]])
    model = Independent.from_data(X, pseudocount=0.0)
    p_plus = jnp.array([0.75, 0.5])
    expected_h = 0.5 * jnp.log(p_plus / (1.0 - p_plus))
    assert jnp.allclose(model.h, expected_h, atol=1e-6)

    # Saturated spins with pseudocount=0.0 produce infinite fields and are rejected
    with pytest.raises(ValueError, match='saturated'):
        Independent.from_data(jnp.array([[1, -1], [1, 1]]), pseudocount=0.0)
    with pytest.raises(ValueError, match='saturated'):
        Independent.from_data(jnp.ones((2, 2)), pseudocount=0)


def test_validation():
    with pytest.raises(ValueError, match='1D'):
        Independent(jnp.zeros((2, 1)))
    valid_X = jnp.array([[1, -1], [-1, 1]])
    for bad_pc in (-0.5, True, False, float('inf'), float('nan')):
        with pytest.raises(ValueError, match='pseudocount'):
            Independent.from_data(valid_X, pseudocount=bad_pc)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='real numeric'):
        Independent.from_data(jnp.array([[True, False], [False, True]]))
    with pytest.raises(ValueError, match='real numeric'):
        Independent.from_data(jnp.array([[1 + 0j, -1 + 0j], [-1 + 0j, 1 + 0j]]))
    with pytest.raises(ValueError, match='n_samples'):
        Independent(jnp.zeros(2)).sample(0, key=jax.random.PRNGKey(0))
    # Float spins within validate_spin_data tolerance (1e-6) are accepted
    near_binary = jnp.array([[1.0 - 1e-7, -1.0 + 1e-7], [-1.0, 1.0]], dtype=jnp.float32)
    m_tol = Independent.from_data(near_binary, validate=True)
    assert jnp.allclose(m_tol.h, jnp.zeros(2), atol=1e-6)
    # Non-binary data rejected when validate=True, allowed when validate=False
    bad = jnp.array([[0.5, -0.5], [-0.5, 0.5]])
    with pytest.raises(ValueError, match='binary spins'):
        Independent.from_data(bad, validate=True)
    m_skip = Independent.from_data(bad, validate=False)
    assert m_skip.n_spins == 2


def test_factories_respect_x64_dtype():
    prev_x64 = jax.config.jax_enable_x64
    key = jax.random.PRNGKey(0)
    try:
        jax.config.update('jax_enable_x64', True)
        assert Independent.zeros(3).h.dtype == jnp.float64
        assert Independent.random(3, key=key).h.dtype == jnp.float64
        assert Independent.zeros(3, dtype=jnp.float32).h.dtype == jnp.float32

        jax.config.update('jax_enable_x64', False)
        assert Independent.zeros(3).h.dtype == jnp.float32
        assert Independent.random(3, key=key).h.dtype == jnp.float32
    finally:
        jax.config.update('jax_enable_x64', prev_x64)
