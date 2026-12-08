"""Tests for Interpolated thermodynamic tempering."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from model_conformance import assert_model_conforms

from jax_spin.estimation import all_states, moments
from jax_spin.models import (
    Independent,
    Interpolated,
    Ising,
    NonlinearIsing,
    PiecewiseLinearPotential,
)
from jax_spin.sampling import Gibbs, sample


def _make_ising(n_spins: int = 4, seed: int = 0) -> Ising:
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    raw = 0.25 * jax.random.normal(k1, (n_spins, n_spins))
    J = 0.5 * (raw + raw.T)
    J = J.at[jnp.diag_indices(n_spins)].set(0.0)
    h = 0.2 * jax.random.normal(k2, (n_spins,))
    return Ising(J=J, h=h)


def _make_custom(n_spins: int = 4, seed: int = 1) -> NonlinearIsing:
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    J = 0.2 * jax.random.normal(k1, (n_spins, n_spins))
    J = J.at[jnp.diag_indices(n_spins)].set(0.0)
    h = 0.15 * jax.random.normal(k2, (n_spins,))
    potential = PiecewiseLinearPotential(
        jnp.array([-2.0, -0.5, 0.5, 2.0]),
        jnp.array([-0.3, 0.4, -0.2, 0.5]),
    )
    return NonlinearIsing(J=J, h=h, potential=potential)


def _all_single_logits(model, states: jnp.ndarray, idxs: jnp.ndarray) -> jnp.ndarray:
    return eqx.filter_vmap(
        lambda s: jax.vmap(lambda i: model.conditional_logit(s, i))(idxs)
    )(states)


def test_exact_endpoints_beta_zero_and_one():
    base = Independent(jnp.array([0.2, -0.3, 0.1, -0.15]))
    targets = [_make_ising(4, seed=10), _make_custom(4, seed=11)]
    states = all_states(4)
    idxs = jnp.arange(base.n_spins)

    for target in targets:
        at_zero = Interpolated(base, target, beta=0.0)
        at_one = Interpolated(base, target, beta=1.0)
        assert at_zero.n_spins == base.n_spins
        assert at_one.n_spins == target.n_spins

        assert jnp.allclose(
            eqx.filter_vmap(at_zero.energy)(states),
            eqx.filter_vmap(base.energy)(states),
            atol=1e-6,
        )
        assert jnp.allclose(
            eqx.filter_vmap(at_one.energy)(states),
            eqx.filter_vmap(target.energy)(states),
            atol=1e-6,
        )
        assert jnp.allclose(
            eqx.filter_vmap(at_zero.conditional_logits)(states),
            eqx.filter_vmap(base.conditional_logits)(states),
            atol=1e-6,
        )
        assert jnp.allclose(
            eqx.filter_vmap(at_one.conditional_logits)(states),
            eqx.filter_vmap(target.conditional_logits)(states),
            atol=1e-6,
        )
        assert jnp.allclose(
            _all_single_logits(at_zero, states, idxs),
            _all_single_logits(base, states, idxs),
            atol=1e-6,
        )
        assert jnp.allclose(
            _all_single_logits(at_one, states, idxs),
            _all_single_logits(target, states, idxs),
            atol=1e-6,
        )


def test_protocol_conformance_ising_and_custom():
    base = Independent(jnp.array([0.1, -0.2, 0.3, -0.1]))
    states = all_states(4)

    interp_ising = Interpolated(base, _make_ising(4, seed=2), beta=0.37)
    assert_model_conforms(interp_ising, states)
    assert 'Interpolated' in repr(interp_ising)
    assert 'Ising' in repr(interp_ising)
    assert jnp.isfinite(interp_ising.neg_log_pseudolikelihood(states[0]))

    interp_custom = Interpolated(base, _make_custom(4, seed=3), beta=0.37)
    assert_model_conforms(interp_custom, states)


def test_validation_errors():
    model_3 = Independent(jnp.zeros(3))
    model_4 = Independent(jnp.zeros(4))
    with pytest.raises(ValueError, match='same number of spins'):
        Interpolated(model_3, model_4, beta=0.5)
    with pytest.raises(ValueError, match='scalar'):
        Interpolated(model_3, model_3, beta=jnp.array([0.2, 0.5]))


def test_traced_beta_in_lax_scan():
    base = Independent(jnp.array([0.1, -0.1, 0.2]))
    target = _make_ising(3, seed=4)
    state = jnp.array([1.0, -1.0, 1.0])
    betas = jnp.linspace(0.0, 1.0, 5)

    def scan_body(
        carry: jnp.ndarray, beta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        interp = Interpolated(base, target, beta)
        e = interp.energy(state)
        return carry + e, e

    _, energies = jax.lax.scan(scan_body, jnp.asarray(0.0), betas)
    expected = (1.0 - betas) * base.energy(state) + betas * target.energy(state)
    assert jnp.allclose(energies, expected, atol=1e-6)


def test_gibbs_stationarity_matches_exact_moments():
    n_spins = 5
    base = Independent(jnp.array([0.15, -0.2, 0.05, 0.1, -0.15]))
    target = _make_ising(n_spins, seed=7)
    interp = Interpolated(base, target, beta=0.6)

    exact_m, exact_corr = moments(interp)
    samples = sample(
        interp,
        Gibbs(n_samples=1200, burn_in=100, thinning=5, n_chains=4, sweep_units=False),
        key=jax.random.PRNGKey(42),
    )
    est_m = jnp.mean(samples, axis=0)
    samples_f = samples.astype(jnp.float32)
    est_corr = samples_f.T @ samples_f / samples.shape[0]

    assert jnp.max(jnp.abs(est_m - exact_m)) < 0.07
    assert jnp.max(jnp.abs(est_corr - exact_corr)) < 0.08
