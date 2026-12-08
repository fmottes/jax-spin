"""API and transformation regressions for equilibrium and kinetic dynamics."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import jax_spin as jxs
from jax_spin import models
from jax_spin import sampling as smp


@pytest.mark.parametrize('kernel_type', [smp.GibbsKernel, smp.MetropolisKernel])
@pytest.mark.parametrize('sweep_units', [True, False])
def test_advance_chain_recording_and_terminal_agree(kernel_type, sweep_units):
    model = models.Ising.zeros(4)
    kernel = kernel_type(sweep_units=sweep_units, temperature=0.8)
    key = jax.random.key(13)
    opts = {'kernel': kernel, 'n_trajectories': 3, 'clamp_spins': {0: -1}, 'key': key}
    trace = smp.advance_chain(model, n_steps=6, return_trajectory=True, **opts)
    terminal = smp.advance_chain(model, n_steps=6, **opts)
    initial = smp.advance_chain(model, n_steps=0, **opts)
    assert trace.shape == (3, 7, 4)
    assert jnp.array_equal(trace[:, -1, :], terminal)
    assert jnp.array_equal(trace[:, 0, :], initial)
    assert jnp.all(trace[:, :, 0] == -1)


def test_evolve_defaults_to_recording_and_supports_jit():
    model = models.KineticIsing(J=jnp.zeros((3, 3)), h=jnp.array([1.0, -1.0, 1.0]))
    key = jax.random.key(43)
    opts = {
        'n_trajectories': 2,
        'clamp_spins': {2: -1},
        'temperature': 0.001,
        'key': key,
    }
    trace = eqx.filter_jit(lambda m: jxs.evolve(m, n_steps=4, **opts))(model)
    assert trace.shape == (2, 5, 3)
    assert jnp.all(trace[:, 1:, :] == jnp.array([1, -1, -1]))
    terminal = jxs.evolve(model, n_steps=4, return_trajectory=False, **opts)
    assert jnp.array_equal(terminal, trace[:, -1, :])
    assert jnp.array_equal(jxs.evolve(model, n_steps=0, **opts), trace[:, :1, :])


@pytest.mark.parametrize('score', [jxs.log_transition_prob, jxs.transition_nll])
def test_transition_score_inputs(score):
    model = models.KineticIsing.zeros(2)
    trajectory = jnp.array([[1, -1], [-1, 1], [1, 1]])
    with pytest.raises(TypeError, match='positional'):
        score(trajectory[:-1], model, trajectory[1:])
    with pytest.raises(TypeError, match='states'):
        score(model=model, next_states=trajectory[1:])
    with pytest.raises(ValueError, match='identical shapes'):
        score(trajectory, model, next_states=trajectory[1:])
    with pytest.raises(ValueError, match='T >= 2'):
        score(trajectory[:1], model)
    with pytest.raises(TypeError, match='KineticModel'):
        score(trajectory, models.Ising.zeros(2))


def test_batched_transition_fit_and_scoring_agree():
    model = models.KineticIsing(
        J=jnp.array([[0.1, 0.3], [-0.2, -0.1]]), h=jnp.array([0.15, 0.25])
    )
    trajectory = jxs.evolve(model, n_steps=30, n_trajectories=3, key=jax.random.key(1))
    source = trajectory[:, :-1, :].reshape(-1, 2)
    target = trajectory[:, 1:, :].reshape(-1, 2)
    direct = jxs.log_transition_prob(source, model, next_states=target)
    batched = eqx.filter_jit(jxs.log_transition_prob)(trajectory, model, validate=False)
    assert batched.shape == (3, 30)
    assert jnp.allclose(batched.reshape(-1), direct)
    mean = jxs.transition_nll(source, model, next_states=target)
    assert mean == pytest.approx(float(-batched.mean()))
    assert jxs.transition_nll(trajectory, model) == pytest.approx(float(mean))
    spec = jxs.inference.KineticMLE(solver=jxs.inference.LBFGS(max_steps=3))
    fit = jxs.fit(trajectory, spec, init_model=model)
    by_pair = jxs.inference.fit_transitions(source, target, spec, init_model=model)
    assert jnp.allclose(fit.model.J, by_pair.model.J)
    assert jnp.allclose(fit.model.h, by_pair.model.h)
    assert jnp.allclose(fit.final_data_loss, jxs.transition_nll(trajectory, fit.model))


def test_family_and_sampler_option_guards():
    equilibrium = models.Ising.zeros(3)
    kinetic = models.KineticIsing.zeros(3)
    key = jax.random.key(43)
    with pytest.raises(TypeError, match='KineticModel'):
        jxs.evolve(equilibrium, key=key)
    with pytest.raises(TypeError, match='EnergyModel'):
        smp.advance_chain(kinetic, key=key)
    with pytest.raises(TypeError, match='EnergyModel'):
        jxs.log_prob(jnp.ones((2, 3)), kinetic)
    with pytest.raises(TypeError, match='EnergyModel'):
        jxs.nll(jnp.ones((2, 3)), kinetic)
    with pytest.raises(ValueError, match='return_all_replicas'):
        jxs.sample(equilibrium, smp.Gibbs(), return_all_replicas=False, key=key)
    with pytest.raises(ValueError, match='return_chains'):
        jxs.sample(equilibrium, smp.ParallelTempering(), return_chains=False, key=key)


def test_vectorized_rollouts_and_kinetic_gradient():
    keys = jax.random.split(jax.random.key(59), 3)
    equilibrium = models.Ising.zeros(2)
    kinetic = models.KineticIsing.zeros(2)
    terminals = jax.vmap(
        lambda key: smp.advance_chain(equilibrium, n_steps=3, key=key)
    )(keys)
    trajectories = jax.vmap(lambda key: jxs.evolve(kinetic, n_steps=3, key=key))(keys)
    assert terminals.shape == (3, 2)
    assert trajectories.shape == (3, 4, 2)
    derivative = eqx.filter_grad(
        lambda m: jxs.transition_nll(trajectories, m, validate=False)
    )(kinetic)
    assert jnp.allclose(derivative.h, -trajectories[:, 1:, :].mean(axis=(0, 1)))
