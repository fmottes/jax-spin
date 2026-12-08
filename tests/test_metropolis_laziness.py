"""Numerical and stationarity regressions for the lazy Metropolis update."""

import jax
import jax.numpy as jnp
import pytest

import jax_spin as jxs
from jax_spin import models
from jax_spin import sampling as smp
from jax_spin.sampling.metropolis import _metropolis_decision


def test_lazy_metropolis_transition_and_proposal_probabilities():
    u = (jnp.arange(10_000) + 0.5) / 10_000
    stay_prob = jnp.asarray(0.2)
    beta = jnp.asarray(0.5)
    delta_e = jnp.array([-2.0, 0.0, 2.0, 2.0])
    clamps = jnp.array([False, False, False, True])
    accepted, eligible = _metropolis_decision(
        delta_e[:, None], beta, u[None, :], clamps[:, None], stay_prob
    )
    expected_accepted = jnp.array([0.8, 0.8, 0.8 * jnp.exp(-1.0), 0.0])
    assert jnp.allclose(accepted.mean(1), expected_accepted, atol=1e-4)
    assert jnp.allclose(eligible.mean(1), jnp.array([0.8, 0.8, 0.8, 0.0]))


@pytest.mark.parametrize('sweep_units', [True, False])
def test_uniform_metropolis_explores_from_fixed_state_with_clamping(sweep_units):
    model = jxs.models.Ising.zeros(3)
    initial_state = jnp.ones(3)
    samples = jxs.sample(
        model,
        smp.Metropolis(n_samples=2_000, thinning=2, sweep_units=sweep_units),
        initial_state=initial_state,
        clamp_spins={0: -1},
        key=jax.random.key(55),
    )
    assert jnp.all(samples[:, 0] == -1)
    assert jnp.unique(samples[:, 1:], axis=0).shape[0] == 4

    options = {
        'n_steps': 200,
        'initial_state': initial_state,
        'sweep_units': sweep_units,
        'key': jax.random.key(10),
    }
    assert smp.acceptance_rate(model, clamp_spins={0: -1}, **options) == 1.0
    assert smp.acceptance_rate(model, clamp_spins={0: -1, 1: 1, 2: 1}, **options) == 0.0


@pytest.mark.parametrize('sweep_units', [True, False])
def test_standard_metropolis_stay_prob_zero_is_supported(sweep_units):
    model = jxs.models.Ising(
        J=jnp.array([[0.0, 0.4, 0.1], [0.4, 0.0, -0.2], [0.1, -0.2, 0.0]]),
        h=jnp.array([0.25, 0.15, -0.1]),
    )
    key = jax.random.key(77)
    samples = jxs.sample(
        model,
        smp.Metropolis(
            n_samples=6_000,
            burn_in=100,
            thinning=3,
            sweep_units=sweep_units,
            stay_prob=0.0,
        ),
        key=key,
    )
    expected_mean, expected_second = jxs.estimation.moments(model)
    mean, second = jxs.stats.moments(samples)
    assert jnp.allclose(mean, expected_mean, atol=0.05)
    assert jnp.allclose(second, expected_second, atol=0.05)

    # Zero-energy model with stay_prob=0.0 accepts every eligible proposal
    zero_model = jxs.models.Ising.zeros(3)
    rate = smp.acceptance_rate(
        zero_model, n_steps=50, sweep_units=sweep_units, stay_prob=0.0, key=key
    )
    assert float(rate) == 1.0
    # One sweep of standard Metropolis on zero-energy model flips every spin once
    init = jnp.ones(3, dtype=jnp.int8)
    stepped = smp.advance_chain(
        zero_model,
        n_steps=1,
        initial_state=init,
        kernel=smp.MetropolisKernel(sweep_units=True, stay_prob=0.0),
        key=key,
    )
    assert jnp.array_equal(stepped, -init)


@pytest.mark.parametrize('sweep_units', [True, False])
@pytest.mark.parametrize('n_chains', [1, 4])
def test_lazy_metropolis_matches_exact_coupled_moments(sweep_units, n_chains):
    model = jxs.models.Ising(
        J=jnp.array([[0.0, 0.4, 0.1], [0.4, 0.0, -0.2], [0.1, -0.2, 0.0]]),
        h=jnp.array([0.25, 0.15, -0.1]),
    )
    samples = jxs.sample(
        model,
        smp.Metropolis(
            n_samples=8_000,
            burn_in=100,
            thinning=3,
            n_chains=n_chains,
            sweep_units=sweep_units,
        ),
        initial_state=jnp.ones(3),
        key=jax.random.key(391),
    )
    expected_mean, expected_second = jxs.estimation.moments(model)
    mean, second = jxs.stats.moments(samples)
    assert jnp.allclose(mean, expected_mean, atol=0.045)
    assert jnp.allclose(second, expected_second, atol=0.045)


@pytest.mark.parametrize('stay_prob', [1, -0.1, 1.1, float('nan'), float('inf')])
def test_metropolis_rejects_invalid_stay_probability(stay_prob):
    with pytest.raises(ValueError, match='stay_prob'):
        smp.Metropolis(stay_prob=stay_prob)
    with pytest.raises(ValueError, match='stay_prob'):
        smp.MetropolisKernel(stay_prob=stay_prob)
    with pytest.raises(ValueError, match='stay_prob'):
        smp.acceptance_rate(
            jxs.models.Ising.zeros(1), key=jax.random.key(0), stay_prob=stay_prob
        )


@pytest.mark.parametrize('stay_prob', [False, True])
def test_metropolis_rejects_bool_stay_probability(stay_prob):
    with pytest.raises(TypeError, match='stay_prob'):
        smp.Metropolis(stay_prob=stay_prob)
    with pytest.raises(TypeError, match='stay_prob'):
        smp.MetropolisKernel(stay_prob=stay_prob)
    with pytest.raises(TypeError, match='stay_prob'):
        smp.acceptance_rate(
            jxs.models.Ising.zeros(1), key=jax.random.key(0), stay_prob=stay_prob
        )


@pytest.mark.parametrize('stay_prob', [1e-8, 2**-24, 1 - 1e-8])
def test_metropolis_checks_uniform_resolution_at_use(stay_prob):
    with jax.enable_x64():
        sampler = smp.Metropolis(stay_prob=stay_prob)
        kernel = smp.MetropolisKernel(stay_prob=stay_prob)
    with jax.enable_x64(False):
        model = models.Ising.zeros(3)
        key = jax.random.key(2)
        for run in (
            lambda: jxs.sample(model, sampler, key=key),
            lambda: smp.advance_chain(model, 1, kernel=kernel, key=key),
            lambda: smp.acceptance_rate(model, 1, stay_prob=stay_prob, key=key),
        ):
            with pytest.raises(ValueError, match='stay_prob.*float32'):
                run()


def test_kernel_and_sampler_normalize_array_scalars_for_static_use():
    assert hash(smp.GibbsKernel(temperature=jnp.array(1.0))) == hash(smp.GibbsKernel())
    assert hash(smp.Gibbs(temperature=jnp.array(1.0))) == hash(smp.Gibbs())
    kernel = smp.MetropolisKernel(temperature=jnp.array(1.0), stay_prob=jnp.array(0.25))
    assert hash(kernel) == hash(smp.MetropolisKernel(stay_prob=0.25))
    metro = smp.Metropolis(temperature=jnp.array(1.0), stay_prob=jnp.array(0.25))
    assert hash(metro) == hash(smp.Metropolis(stay_prob=0.25))
