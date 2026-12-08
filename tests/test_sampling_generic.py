"""Generic-model and sweep-unit sampler tests."""

import jax
import jax.numpy as jnp
import pytest
from model_conformance import OracleIsingModel

import jax_spin as jxs
from jax_spin import sampling as smp
from jax_spin.estimation import moments as exact_moments
from jax_spin.models import Independent, Ising, KineticIsing
from jax_spin.sampling import Gibbs, Metropolis, ParallelTempering, sample
from jax_spin.stats import second_moments


def _model() -> OracleIsingModel:
    J = jnp.array([[0.0, 0.25, -0.1], [0.25, 0.0, 0.2], [-0.1, 0.2, 0.0]])
    return OracleIsingModel(J, jnp.array([0.1, -0.15, 0.05]))


def test_chains_accept_generic_model_in_both_scan_modes():
    initial = jnp.array([1, -1, 1], dtype=jnp.int8)
    for sweep_units in (False, True):
        gibbs_trajectory = smp.advance_chain(
            _model(),
            n_steps=4,
            initial_state=initial,
            return_trajectory=True,
            key=jax.random.PRNGKey(0),
            kernel=smp.GibbsKernel(sweep_units=sweep_units),
        )
        gibbs_final = smp.advance_chain(
            _model(),
            n_steps=4,
            initial_state=initial,
            return_trajectory=False,
            key=jax.random.PRNGKey(0),
            kernel=smp.GibbsKernel(sweep_units=sweep_units),
        )
        metro_trajectory = smp.advance_chain(
            _model(),
            n_steps=4,
            initial_state=initial,
            return_trajectory=True,
            key=jax.random.PRNGKey(1),
            kernel=smp.MetropolisKernel(sweep_units=sweep_units),
        )
        metro_final = smp.advance_chain(
            _model(),
            n_steps=4,
            initial_state=initial,
            return_trajectory=False,
            key=jax.random.PRNGKey(1),
            kernel=smp.MetropolisKernel(sweep_units=sweep_units),
        )
        assert gibbs_final.shape == (3,)
        assert metro_final.shape == (3,)
        assert gibbs_trajectory.shape == (5, 3)
        assert metro_trajectory.shape == (5, 3)
        assert jnp.array_equal(gibbs_trajectory[0], initial)
        assert jnp.array_equal(metro_trajectory[0], initial)
        assert jnp.array_equal(gibbs_trajectory[-1], gibbs_final)
        assert jnp.array_equal(metro_trajectory[-1], metro_final)


@pytest.mark.parametrize(
    'kernel', [smp.GibbsKernel, smp.MetropolisKernel], ids=['gibbs', 'metropolis']
)
@pytest.mark.parametrize('sweep_units', [True, False])
def test_evolve_batched_trajectories_and_parity(kernel, sweep_units):
    model = _model()
    key = jax.random.PRNGKey(17)
    n_steps = 6
    n_trajectories = 4

    traj = smp.advance_chain(
        model,
        n_steps=n_steps,
        n_trajectories=n_trajectories,
        return_trajectory=True,
        key=key,
        kernel=kernel(sweep_units=sweep_units),
    )
    final = smp.advance_chain(
        model,
        n_steps=n_steps,
        n_trajectories=n_trajectories,
        return_trajectory=False,
        key=key,
        kernel=kernel(sweep_units=sweep_units),
    )
    assert traj.shape == (n_trajectories, n_steps + 1, model.n_spins)
    assert final.shape == (n_trajectories, model.n_spins)
    assert jnp.array_equal(traj[:, -1, :], final)


@pytest.mark.parametrize('bad_update', ['sequential', 'block'])
def test_evolve_metropolis_rejects_non_auto_update(bad_update):
    with pytest.raises(TypeError, match='update'):
        smp.advance_chain(
            _model(),
            n_steps=2,
            key=jax.random.PRNGKey(0),
            kernel=smp.MetropolisKernel(update=bad_update),
        )


def test_generic_gibbs_moments_match_exact():
    model = _model()
    exact_m, _ = exact_moments(model)
    samples = sample(
        model,
        Gibbs(n_samples=1500, burn_in=100, thinning=1),
        key=jax.random.PRNGKey(3),
    )
    assert jnp.max(jnp.abs(jnp.mean(samples, axis=0) - exact_m)) < 0.06


def test_sweep_metropolis_moments_match_exact():
    model = _model()
    exact_m, _ = exact_moments(model)
    samples = sample(
        model,
        Metropolis(n_samples=1500, burn_in=100, thinning=1),
        key=jax.random.PRNGKey(4),
    )
    assert jnp.max(jnp.abs(jnp.mean(samples, axis=0) - exact_m)) < 0.06


@pytest.mark.parametrize(
    'kernel', [smp.GibbsKernel, smp.MetropolisKernel], ids=['gibbs', 'metropolis']
)
def test_evolve_rejects_negative_steps(kernel):
    with pytest.raises(ValueError, match='n_steps'):
        smp.advance_chain(_model(), -1, key=jax.random.PRNGKey(0), kernel=kernel())


@pytest.mark.parametrize(
    'kernel', [smp.GibbsKernel, smp.MetropolisKernel], ids=['gibbs', 'metropolis']
)
@pytest.mark.parametrize('temperature', [0.0, -1.0, float('nan'), float('inf')])
def test_evolve_rejects_invalid_temperature(kernel, temperature):
    with pytest.raises(ValueError, match='temperature'):
        smp.advance_chain(
            _model(),
            1,
            key=jax.random.PRNGKey(0),
            kernel=kernel(temperature=temperature),
        )


def test_shared_schedule_multichain_dense_gibbs_and_metropolis_match_exact():
    """Shared-schedule multi-chain dense Gibbs and Metropolis remain exact and unbiased."""
    J = jnp.array(
        [
            [0.0, 0.35, -0.2, 0.15],
            [0.35, 0.0, 0.25, -0.1],
            [-0.2, 0.25, 0.0, 0.3],
            [0.15, -0.1, 0.3, 0.0],
        ],
        dtype=jnp.float32,
    )
    h = jnp.array([0.2, -0.15, 0.1, -0.25], dtype=jnp.float32)
    model = Ising(J=J, h=h)
    m_ex, corr_ex = exact_moments(model)

    for spec in (
        Gibbs(n_samples=2400, burn_in=80, thinning=2, n_chains=12),
        Metropolis(n_samples=2400, burn_in=80, thinning=2, n_chains=12),
    ):
        smp = sample(model, spec, key=jax.random.PRNGKey(77))
        assert smp.dtype == jnp.int8
        assert jnp.max(jnp.abs(jnp.mean(smp, axis=0) - m_ex)) < 0.06
        assert jnp.max(jnp.abs(second_moments(smp) - corr_ex)) < 0.06


def test_int8_spin_outputs_everywhere():
    """Generated binary spin arrays use int8 across samplers and models."""
    model = Ising.random(4, key=jax.random.PRNGKey(0))
    key = jax.random.PRNGKey(1)

    assert (
        sample(model, Gibbs(n_samples=16, burn_in=2, n_chains=4), key=key).dtype
        == jnp.int8
    )
    assert (
        sample(model, Metropolis(n_samples=16, burn_in=2, n_chains=4), key=key).dtype
        == jnp.int8
    )
    assert (
        smp.advance_chain(model, n_steps=2, key=key, kernel=smp.GibbsKernel()).dtype
        == jnp.int8
    )
    assert (
        smp.advance_chain(
            model, n_steps=2, key=key, kernel=smp.MetropolisKernel()
        ).dtype
        == jnp.int8
    )
    pt_res = sample(
        model, ParallelTempering(n_betas=4, n_samples=8, burn_in=2), key=key
    )
    assert pt_res.samples.dtype == jnp.int8
    assert pt_res.final_states.dtype == jnp.int8

    ind = Independent(jnp.zeros(4))
    assert ind.sample(10, key=key).dtype == jnp.int8

    kin = KineticIsing(J=jnp.zeros((4, 4)), h=jnp.zeros(4))
    assert kin.step(jnp.ones(4, dtype=jnp.int8), key=key).dtype == jnp.int8
    final_kin = jxs.evolve(kin, n_steps=5, key=key, return_trajectory=False)
    traj_kin = jxs.evolve(kin, n_steps=5, return_trajectory=True, key=key)
    assert final_kin.dtype == jnp.int8
    assert traj_kin.dtype == jnp.int8
    assert traj_kin.shape == (6, 4)
    assert jnp.array_equal(final_kin, traj_kin[-1])
