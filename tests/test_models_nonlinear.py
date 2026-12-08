"""Tests for the nonlinear local-field EBM."""

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from model_conformance import assert_model_conforms

from jax_spin import sampling as smp
from jax_spin.estimation import AIS, all_states, log_partition, moments
from jax_spin.models import (
    EnergyModel,
    IdentityPotential,
    Ising,
    NonlinearIsing,
    PerSitePotential,
    PiecewiseLinearPotential,
)
from jax_spin.sampling import Gibbs, sample


def _asymmetric_j() -> jnp.ndarray:
    return jnp.array([[0.0, 0.25, -0.1], [0.4, 0.0, 0.15], [-0.2, 0.3, 0.0]])


def test_identity_potential_is_exactly_pairwise_ising():
    J = _asymmetric_j()
    h = jnp.array([0.1, -0.2, 0.05])
    custom = NonlinearIsing(J, h, IdentityPotential())
    assert jnp.array_equal(custom.h, h)
    assert 'NonlinearIsing' in repr(custom)
    assert 'IdentityPotential' in repr(custom)
    ising = Ising(J + J.T, h)
    states = all_states(3)
    assert jnp.allclose(
        jnp.array([custom.energy(s) for s in states]),
        jnp.array([ising.energy(s) for s in states]),
        atol=1e-6,
    )
    assert jnp.allclose(
        log_partition(custom).log_z, log_partition(ising).log_z, atol=1e-6
    )
    m_custom, c_custom = moments(custom)
    m_ising, c_ising = moments(ising)
    assert jnp.allclose(m_custom, m_ising, atol=1e-6)
    assert jnp.allclose(c_custom, c_ising, atol=1e-6)
    assert jnp.allclose(
        custom.neg_log_pseudolikelihood(states[0]),
        ising.neg_log_pseudolikelihood(states[0]),
        atol=1e-6,
    )


def test_asymmetric_nonlinear_model_conforms():
    potential = PiecewiseLinearPotential(
        jnp.array([-2.0, -0.3, 0.8, 2.0]), jnp.array([0.2, 0.9, -0.1, 0.4])
    )
    model = NonlinearIsing(_asymmetric_j(), [0.2, 0.0, -0.3], potential)
    assert_model_conforms(model, all_states(3))


def test_project_invariants_and_gradient():
    model = NonlinearIsing(_asymmetric_j(), jnp.zeros(3), IdentityPotential())
    corrupted = eqx.tree_at(lambda m: m.J, model, model.J + 2.0 * jnp.eye(3))
    assert jnp.array_equal(corrupted.project_invariants().J, model.J)
    proj_grad = model.project_gradient(corrupted)
    assert jnp.array_equal(jnp.diag(proj_grad.J), jnp.zeros(3))
    assert jnp.array_equal(proj_grad.J, model.J)
    none_grad = eqx.tree_at(lambda m: m.J, model, None)
    assert model.project_gradient(none_grad).J is None


def test_custom_model_validates_shapes_and_diagonal():
    with pytest.raises(ValueError, match='zero diagonal'):
        NonlinearIsing(jnp.eye(2), jnp.zeros(2), IdentityPotential())
    with pytest.raises(ValueError, match='dimensions incompatible'):
        NonlinearIsing(jnp.zeros((2, 2)), jnp.zeros(3), IdentityPotential())
    with pytest.raises(ValueError, match='positive'):
        NonlinearIsing(jnp.zeros((0, 0)), jnp.zeros((0,)), IdentityPotential())
    with pytest.raises(ValueError, match='PerSitePotential has 5 spins, expected 3'):
        NonlinearIsing(
            jnp.zeros((3, 3)),
            jnp.zeros(3),
            PerSitePotential.uniform(n_spins=5, n_segments=3, h_max=2.0),
        )
    with pytest.raises(ValueError, match='PerSitePotential has 2 spins, expected 4'):
        NonlinearIsing.zeros(
            4, PerSitePotential.uniform(n_spins=2, n_segments=3, h_max=2.0)
        )

    z = NonlinearIsing.zeros(4, PiecewiseLinearPotential.uniform(5, 2.0))
    assert z.n_spins == 4
    assert jnp.all(z.J == 0.0) and jnp.all(z.h == 0.0)
    z_persite = NonlinearIsing.zeros(4, PerSitePotential.uniform(4, 3, 2.0))
    assert z_persite.n_spins == 4
    with pytest.raises(ValueError, match='positive'):
        NonlinearIsing.zeros(0, IdentityPotential())


def test_nonlinear_gibbs_moments_match_exact():
    n_spins = 4
    raw = 0.12 * jax.random.normal(jax.random.PRNGKey(5), (n_spins, n_spins))
    J = raw.at[jnp.diag_indices(n_spins)].set(0)
    potential = PiecewiseLinearPotential(
        jnp.array([-2.0, -0.7, 0.0, 0.7, 2.0]),
        jnp.array([-0.4, 0.6, 0.0, 0.6, -0.4]),
    )
    model = NonlinearIsing(J, jnp.linspace(-0.1, 0.1, n_spins), potential)
    exact_m, _ = moments(model)
    samples = sample(
        model,
        Gibbs(n_samples=1200, burn_in=100, thinning=4, n_chains=4, sweep_units=False),
        key=jax.random.PRNGKey(6),
    )
    assert jnp.max(jnp.abs(jnp.mean(samples, axis=0) - exact_m)) < 0.08


def test_custom_potential_sampler_cache_matches_uncached():
    """Cached NonlinearIsing matches uncached across potential types and samplers."""

    class _UncachedModel(EnergyModel):
        inner: EnergyModel

        @property
        def n_spins(self) -> int:
            return self.inner.n_spins

        def energy(self, state: jnp.ndarray) -> jnp.ndarray:
            return self.inner.energy(state)

        def conditional_logit(
            self, state: jnp.ndarray, idx: int | jnp.ndarray
        ) -> jnp.ndarray:
            return self.inner.conditional_logit(state, idx)

    J = _asymmetric_j()
    h = jnp.array([0.15, -0.2, 0.05], dtype=jnp.float32)
    pwl = PiecewiseLinearPotential(
        jnp.array([-2.0, -0.3, 0.8, 2.0]), jnp.array([0.2, 0.9, -0.1, 0.4])
    )
    persite = PerSitePotential(
        knots=jnp.tile(jnp.linspace(-2.0, 2.0, 4), (3, 1)),
        values=jnp.array(
            [[-0.3, 0.2, -0.1, 0.4], [0.1, -0.4, 0.3, 0.0], [-0.2, 0.0, 0.5, -0.1]],
            dtype=jnp.float32,
        ),
    )
    init_state = jnp.array([1, -1, 1], dtype=jnp.int32)

    for pot in (IdentityPotential(), pwl, persite, jnp.tanh):
        model = NonlinearIsing(J, h, pot)

        # Direct cache protocol across sequential flips
        s = init_state
        cache = model.init_sampler_cache(s)
        for idx in range(model.n_spins):
            assert jnp.allclose(
                model.conditional_logit_cached(s, cache, idx),
                model.conditional_logit(s, idx),
                atol=1e-5,
            )
            old = s[idx]
            s = s.at[idx].set(-old)
            cache = model.update_sampler_cache(cache, idx, s[idx] - old)

    # Full sampler equivalence (Gibbs, Metropolis, PT, AIS) with PerSitePotential
    model_ps = NonlinearIsing(J, h, persite)
    uncached_ps = _UncachedModel(model_ps)
    k_g = jax.random.PRNGKey(402)
    k_m = jax.random.PRNGKey(502)
    t_c = smp.advance_chain(
        model_ps,
        n_steps=4,
        initial_state=init_state,
        return_trajectory=True,
        key=k_g,
        kernel=smp.GibbsKernel(sweep_units=True),
    )
    t_u = smp.advance_chain(
        uncached_ps,
        n_steps=4,
        initial_state=init_state,
        return_trajectory=True,
        key=k_g,
        kernel=smp.GibbsKernel(sweep_units=True),
    )
    assert t_c.shape == (5, 3)
    assert jnp.array_equal(t_c, t_u)

    mt_c = smp.advance_chain(
        model_ps,
        n_steps=4,
        initial_state=init_state,
        return_trajectory=True,
        key=k_m,
        kernel=smp.MetropolisKernel(sweep_units=True),
    )
    mt_u = smp.advance_chain(
        uncached_ps,
        n_steps=4,
        initial_state=init_state,
        return_trajectory=True,
        key=k_m,
        kernel=smp.MetropolisKernel(sweep_units=True),
    )
    assert mt_c.shape == (5, 3)
    assert jnp.array_equal(mt_c, mt_u)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        ais_spec = AIS(n_betas=4, n_chains=4, n_sweeps_per_beta=1)
        ais_c = log_partition(model_ps, ais_spec, key=jax.random.PRNGKey(602))
        ais_u = log_partition(uncached_ps, ais_spec, key=jax.random.PRNGKey(602))
    assert jnp.allclose(ais_c.log_z, ais_u.log_z, atol=1e-5)
    assert jnp.allclose(ais_c.log_weights, ais_u.log_weights, atol=1e-5)
