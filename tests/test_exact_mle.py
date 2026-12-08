"""Tests for deterministic ExactMLE inference."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin import constraints, stats
from jax_spin import estimation as est
from jax_spin import inference as inf
from jax_spin import models as mdl


def test_exact_mle_recovers_ising_from_exact_moments() -> None:
    """ExactMLE.fit_moments on exact moments recovers the true Ising parameters to high accuracy."""
    key = jax.random.PRNGKey(0)
    true_model = mdl.Ising.random(5, coupling_scale=0.35, field_scale=0.25, key=key)
    m_true, corr_true = est.moments(true_model)
    C_true = corr_true - jnp.outer(m_true, m_true)

    res = jxs.inference.fit_moments(
        inf.ExactMLE(solver=inf.LBFGS(max_steps=100, tol=1e-7)),
        magnetizations=m_true,
        covariance=C_true,
    )
    assert res.metric == 'penalized_nll'
    assert res.converged is True
    assert jnp.allclose(res.model.J, true_model.J, atol=2e-3)
    assert jnp.allclose(res.model.h, true_model.h, atol=2e-3)
    assert jnp.isclose(est.kl_divergence(true_model, res.model), 0.0, atol=1e-5)


def test_exact_mle_fit_matches_empirical_moments_and_chunk_invariance() -> None:
    """ExactMLE.fit satisfies exact moment matching and is invariant to chunk_size."""
    key = jax.random.PRNGKey(1)
    true_model = mdl.Ising.random(4, coupling_scale=0.4, key=key)
    X = jxs.sample(true_model, jxs.sampling.Gibbs(n_samples=400, burn_in=20), key=key)

    res_default = jxs.fit(X, jxs.inference.ExactMLE())
    res_chunked = jxs.fit(X, inf.ExactMLE(chunk_size=5))
    assert res_default.metric == 'penalized_nll'
    assert res_default.converged is True
    assert jnp.allclose(res_default.model.J, res_chunked.model.J, atol=1e-5)
    assert jnp.allclose(res_default.model.h, res_chunked.model.h, atol=1e-5)

    # First-order optimality: exact model moments equal empirical data moments
    m_emp = stats.magnetizations(X)
    corr_emp = stats.second_moments(X)
    m_fit, corr_fit = est.moments(res_default.model)
    assert jnp.allclose(m_fit, m_emp, atol=1e-4)
    assert jnp.allclose(corr_fit, corr_emp, atol=1e-4)

    # Final history matches exact jxs.nll(X, res.model)
    assert res_default.history is not None
    assert jnp.isclose(
        res_default.history[-1], jxs.nll(X, res_default.model), atol=1e-5
    )


def test_exact_mle_fista_l1_optax_and_generic_models() -> None:
    """ExactMLE works with FISTA L1, Optax, SparseIsing, LatticeIsing, Independent, and constraints."""
    key = jax.random.PRNGKey(2)
    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    sp_true = mdl.SparseIsing.from_edges(
        4, edges, edge_weights=jnp.array([0.5, -0.4, 0.6])
    )
    X = jxs.sample(sp_true, jxs.sampling.Gibbs(n_samples=300, burn_in=20), key=key)

    # FISTA exact L1 sparsity on Ising
    res_l1 = jxs.fit(
        X,
        inf.ExactMLE(
            penalty=inf.Penalty(l1=0.08),
            solver=inf.FISTA(max_steps=80, tol=1e-5),
        ),
    )
    off_diag = ~jnp.eye(4, dtype=bool)
    assert bool(jnp.any(res_l1.model.J[off_diag] == 0.0))

    # SparseIsing generic EnergyModel path
    sp_init = mdl.SparseIsing.from_edges(4, edges)
    res_sp = jxs.fit(
        X, inf.ExactMLE(solver=inf.LBFGS(max_steps=60, tol=1e-6)), init_model=sp_init
    )
    assert isinstance(res_sp.model, mdl.SparseIsing)
    assert float(jxs.nll(X, res_sp.model)) < float(jxs.nll(X, sp_init))

    # Optax + filter_spec + constraint on LatticeIsing
    lat_init = mdl.LatticeIsing.grid_1d(4, weights=0.0, h=0.0)
    fspec = eqx.tree_at(lambda m: m.h, mdl.default_filter_spec(lat_init), False)
    res_lat = jxs.fit(
        X,
        inf.ExactMLE(
            solver=inf.Optax.adam(5e-2, max_steps=40),
            filter_spec=fspec,
            constraint=constraints.NonnegativeCouplings(),
        ),
        init_model=lat_init,
    )
    assert jnp.array_equal(res_lat.model.h, lat_init.h)
    assert bool(jnp.all(res_lat.model.weights >= 0.0))

    # Independent closed-form log_partition works for N > 24
    big_ind = mdl.Independent.random(30, field_scale=0.4, key=key)
    X_big = big_ind.sample(200, key=jax.random.PRNGKey(3))
    res_ind = jxs.fit(
        X_big,
        inf.ExactMLE(
            penalty=inf.Penalty(l2=1e-3, penalize_fields=True),
            solver=inf.LBFGS(max_steps=40, tol=1e-6),
        ),
        init_model=mdl.Independent.zeros(30),
    )
    assert res_ind.model.n_spins == 30
    assert float(jxs.nll(X_big, res_ind.model)) < float(
        jxs.nll(X_big, mdl.Independent.zeros(30))
    )


def test_exact_mle_validation_errors() -> None:
    X = jnp.array([[1, -1, 1], [-1, 1, -1]], dtype=jnp.int8)
    with pytest.raises(ValueError, match='FISTA'):
        inf.ExactMLE(penalty=inf.Penalty(l1=0.1), solver=inf.LBFGS())
    with pytest.raises(ValueError, match='minibatching'):
        inf.ExactMLE(solver=inf.Optax.adam(batch_size=2))
    with pytest.raises(ValueError, match='chunk_size'):
        inf.ExactMLE(chunk_size=0)
    # Deterministic ExactMLE accepts and ignores an unused key.
    res_no_key = jxs.fit(X, inf.ExactMLE(solver=inf.LBFGS(max_steps=2)))
    res_with_key = jxs.fit(
        X, inf.ExactMLE(solver=inf.LBFGS(max_steps=2)), key=jax.random.PRNGKey(0)
    )
    assert jnp.array_equal(res_no_key.model.J, res_with_key.model.J)
    assert jnp.array_equal(res_no_key.model.h, res_with_key.model.h)
    with pytest.raises(
        ValueError, match=r'ExactMLE.*limit is 24.*MLE.*Pseudolikelihood'
    ) as exc_info:
        jxs.fit(jnp.ones((2, 25), dtype=jnp.int8), inf.ExactMLE())
    assert 'AIS' not in str(exc_info.value)

    with pytest.raises(
        ValueError, match=r'ExactMLE.*limit is 24.*MLE.*Pseudolikelihood'
    ) as exc_moments:
        jxs.inference.fit_moments(
            inf.ExactMLE(), magnetizations=jnp.zeros(25), covariance=jnp.eye(25)
        )
    assert 'AIS' not in str(exc_moments.value)

    # Moment fitting requires an Ising model when warm-starting.
    m3 = jnp.zeros(3)
    C3 = jnp.eye(3)
    with pytest.raises(TypeError, match='Ising'):
        jxs.inference.fit_moments(
            inf.ExactMLE(),
            magnetizations=m3,
            covariance=C3,
            init_model=mdl.Independent.zeros(3),
        )  # type: ignore[arg-type]

    class _IsingSubclass(mdl.Ising):
        pass

    sub_ising = _IsingSubclass(J=jnp.zeros((3, 3)), h=jnp.zeros(3))
    result = jxs.inference.fit_moments(
        inf.ExactMLE(), magnetizations=m3, covariance=C3, init_model=sub_ising
    )
    assert type(result.model) is _IsingSubclass
