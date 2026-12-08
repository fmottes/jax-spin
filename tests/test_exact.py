"""Tests for exact enumeration utilities."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from model_conformance import OracleIsingModel

import jax_spin as jxs
import jax_spin.estimation as estimation_mod
import jax_spin.estimation._protocols as protocols_mod
from jax_spin.estimation import Exact, all_states, log_partition, moments, nll
from jax_spin.models import (
    Independent,
    Ising,
    KineticIsing,
    NonlinearIsing,
    PiecewiseLinearPotential,
)
from jax_spin.sampling import Gibbs, sample
from jax_spin.stats import second_moments


class TestAllStates:
    def test_shape_and_values(self):
        S = all_states(3)
        assert S.shape == (8, 3)
        assert set(map(tuple, S.tolist())) == set(
            map(tuple, [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
        )

    def test_too_many_spins_raises(self):
        with pytest.raises(ValueError, match='spins'):
            all_states(25)

    @pytest.mark.parametrize('chunk_size', [0, -1, 1.5, True])
    def test_invalid_chunk_size_raises(self, chunk_size):
        with pytest.raises(ValueError, match='chunk_size'):
            Exact(chunk_size=chunk_size)


class TestExactMoments:
    def test_two_spin_hand_computed(self):
        """P(s1,s2) ∝ exp(J s1 s2 + h1 s1 + h2 s2): compare against direct enumeration."""
        J = jnp.array([[0.0, 0.7], [0.7, 0.0]])
        h = jnp.array([0.2, -0.4])
        model = Ising(J=J, h=h)
        m, corr = moments(model)

        # brute force with explicit 4-state table
        states = jnp.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=jnp.float32)
        logits = jnp.array([-model.energy(s) for s in states])
        p = jnp.exp(logits - jax.scipy.special.logsumexp(logits))
        m_ref = p @ states
        corr01_ref = jnp.sum(p * states[:, 0] * states[:, 1])

        assert jnp.allclose(m, m_ref, atol=1e-5)
        assert jnp.allclose(corr[0, 1], corr01_ref, atol=1e-5)
        assert jnp.allclose(jnp.diag(corr), 1.0)

    def test_zero_couplings_factorize(self):
        """With J=0, m_i = tanh(h_i) and corr_ij = m_i m_j exactly."""
        h = jnp.array([0.3, -0.5, 0.1, 0.9])
        model = Ising(J=jnp.zeros((4, 4)), h=h)
        m, corr = moments(model)
        assert jnp.allclose(m, jnp.tanh(h), atol=1e-5)
        off = ~jnp.eye(4, dtype=bool)
        assert jnp.allclose(corr[off], jnp.outer(m, m)[off], atol=1e-5)

    def test_chunking_invariance(self):
        """Moments must not depend on chunk_size (both divisible and remainder chunks)."""
        key = jax.random.PRNGKey(3)
        J = 0.3 * jax.random.normal(key, (5, 5))
        J = (J + J.T) / 2
        J = J.at[jnp.diag_indices(5)].set(0.0)
        model = Ising(J=J, h=0.2 * jnp.ones(5))
        m_ref, c_ref = moments(model, chunk_size=32)  # 1 chunk
        m_div, c_div = moments(model, chunk_size=8)  # 4 equal chunks
        m_odd, c_odd = moments(model, chunk_size=13)  # 13, 13, 6 remainder
        assert jnp.allclose(m_ref, m_div, atol=1e-6)
        assert jnp.allclose(c_ref, c_div, atol=1e-6)
        assert jnp.allclose(m_ref, m_odd, atol=1e-6)
        assert jnp.allclose(c_ref, c_odd, atol=1e-6)
        assert jnp.allclose(
            log_partition(model, Exact(chunk_size=13)).log_z,
            log_partition(model, Exact(chunk_size=32)).log_z,
            atol=1e-6,
        )

    def test_agrees_with_gibbs_sampling(self):
        """Exact moments must match a Gibbs ensemble within MC error."""
        n = 5
        key = jax.random.PRNGKey(1)
        J = (0.5 / jnp.sqrt(n)) * jax.random.normal(key, (n, n))
        J = (J + J.T) / 2
        J = J.at[jnp.diag_indices(n)].set(0.0)
        model = Ising(J=J, h=jnp.zeros(n))
        m, corr = moments(model)
        # Shares JIT signature with TestParallelChains.test_shapes_default_concatenated
        X = sample(
            model,
            Gibbs(n_samples=1200, burn_in=150, thinning=5, n_chains=4),
            key=jax.random.PRNGKey(2),
        )
        assert jnp.max(jnp.abs(m - jnp.mean(X, axis=0))) < 0.08
        assert jnp.max(jnp.abs(corr - second_moments(X))) < 0.08


class TestLogPartition:
    def test_independent_spins_closed_form(self):
        """J=0: Z = prod_i 2 cosh(h_i)."""
        h = jnp.array([0.3, -0.5, 0.1])
        model = Ising(J=jnp.zeros((3, 3)), h=h)
        expected = jnp.sum(jnp.log(2 * jnp.cosh(h)))
        assert jnp.allclose(log_partition(model).log_z, expected, atol=1e-5)

    def test_extreme_couplings_stable(self):
        """Large couplings must not overflow (logsumexp stabilization)."""
        J = 30.0 * (jnp.ones((4, 4)) - jnp.eye(4))
        model = Ising(J=J, h=jnp.zeros(4))
        lz = log_partition(model).log_z
        assert jnp.isfinite(lz)
        # dominated by the two aligned states: log Z ≈ log(2) + 0.5*sum_ij J_ij
        assert jnp.allclose(lz, jnp.log(2.0) + 0.5 * jnp.sum(J), rtol=1e-3)


def test_generic_exact_path_and_nll():
    assert set(estimation_mod.__all__) == {
        'AIS',
        'AISResult',
        'Exact',
        'HasLogZ',
        'LogZMethod',
        'PTLogZResult',
        'ParallelTempering',
        'all_states',
        'bits_per_spin',
        'entropy',
        'kl_divergence',
        'log_partition',
        'log_prob',
        'log_transition_prob',
        'transition_nll',
        'moments',
        'nll',
        'rao_blackwell_moments',
        'log_partition_from_pt',
        'ExactLogZResult',
    }
    assert 'HasLogZ' in estimation_mod.__all__
    assert 'HasNSpins' not in estimation_mod.__all__
    assert not hasattr(protocols_mod, 'HasNSpins')
    assert 'log_prob' in jxs.__all__
    assert jxs.log_prob is estimation_mod.log_prob
    J = jnp.array([[0.0, 0.4], [0.4, 0.0]])
    h = jnp.array([0.2, -0.1])
    ising = Ising(J, h)
    generic = OracleIsingModel(J, h)
    assert jnp.allclose(
        log_partition(generic).log_z, log_partition(ising).log_z, atol=1e-6
    )
    m_generic, c_generic = moments(generic, chunk_size=3)
    m_ising, c_ising = moments(ising, chunk_size=4)
    assert jnp.allclose(m_generic, m_ising, atol=1e-6)
    assert jnp.allclose(c_generic, c_ising, atol=1e-6)
    X = jnp.array([[1.0, -1.0], [-1.0, 1.0]])
    expected = (
        jnp.mean(jnp.array([generic.energy(x) for x in X]))
        + log_partition(generic).log_z
    )
    assert jnp.allclose(nll(X, generic), expected)
    with pytest.raises(ValueError, match='at least one'):
        nll(jnp.empty((0, 2)), generic)
    bad_X = jnp.array([[0.5, -1.0], [-1.0, 1.0]])
    with pytest.raises(ValueError, match='binary spins'):
        nll(bad_X, generic)
    assert jnp.isfinite(nll(bad_X, generic, validate=False))

    # Independent uses exact O(N) closed form even for N > 24
    ind_big = Independent(jnp.linspace(-0.5, 0.5, 40))
    assert jnp.allclose(
        log_partition(ind_big).log_z, ind_big.exact_log_partition(), atol=1e-5
    )
    X_big = ind_big.sample(8, key=jax.random.PRNGKey(0))
    assert jnp.allclose(
        nll(X_big, ind_big),
        nll(X_big, ind_big, log_z=ind_big.exact_log_partition()),
        atol=1e-5,
    )

    # KineticIsing works directly with unified estimation.nll and log_prob
    kin = KineticIsing(J=jnp.array([[0.2, -0.3], [0.1, 0.4]]), h=jnp.array([0.1, -0.2]))
    traj = jxs.evolve(kin, 10, return_trajectory=True, key=jax.random.PRNGKey(1))
    expected_kin_lp = kin.log_transition_prob(traj[:-1], traj[1:])
    assert jnp.allclose(jxs.log_transition_prob(traj, kin), expected_kin_lp, atol=1e-6)
    assert jnp.allclose(
        jxs.log_transition_prob(traj[:-1], kin, next_states=traj[1:]),
        expected_kin_lp,
        atol=1e-6,
    )
    assert jnp.allclose(
        jxs.transition_nll(traj, kin), -jnp.mean(expected_kin_lp), atol=1e-6
    )
    assert jnp.allclose(
        jxs.transition_nll(traj[:-1], kin, next_states=traj[1:]),
        jxs.transition_nll(traj, kin),
        atol=1e-6,
    )
    with pytest.raises(TypeError, match='log_z'):
        jxs.transition_nll(traj, kin, log_z=0.0)


def test_exact_respects_x64_precision():
    """all_states, log_partition, and moments return float64 when jax_enable_x64=True."""
    previous = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
        states = all_states(3)
        assert states.dtype == jnp.float64

        model = Ising(
            J=jnp.array([[0.0, 0.4], [0.4, 0.0]], dtype=jnp.float64),
            h=jnp.array([0.2, -0.1], dtype=jnp.float64),
        )
        lz = log_partition(model).log_z
        m, corr = moments(model)
        assert lz.dtype == jnp.float64
        assert m.dtype == jnp.float64
        assert corr.dtype == jnp.float64
    finally:
        jax.config.update('jax_enable_x64', previous)


def test_non_divisible_chunks_single_spin_and_custom_potential():
    """log_partition and moments match across chunk_size=1, 7, >2**n, n_spins=1, and custom models."""
    # Single-spin model (2 states)
    m1 = Ising(J=jnp.zeros((1, 1)), h=jnp.array([0.4]))
    for cs in (1, 7):
        assert jnp.allclose(
            log_partition(m1, Exact(chunk_size=cs)).log_z,
            jnp.log(2.0 * jnp.cosh(0.4)),
            atol=1e-6,
        )
        mom, corr = moments(m1, chunk_size=cs)
        assert jnp.allclose(mom, jnp.tanh(jnp.array([0.4])), atol=1e-6)
        assert jnp.allclose(corr, jnp.ones((1, 1)), atol=1e-6)

    # Non-power-of-2 chunk sizes (7) and oversized chunk_size (100 > 2**5)
    key = jax.random.PRNGKey(17)
    J = 0.25 * jax.random.normal(key, (5, 5))
    J = (J + J.T) / 2
    J = J.at[jnp.diag_indices(5)].set(0.0)
    h = jnp.array([0.3, -0.2, 0.1, -0.4, 0.25])
    model = Ising(J=J, h=h)
    lz_ref = log_partition(model, Exact(chunk_size=100)).log_z
    m_ref, c_ref = moments(model, chunk_size=100)
    for cs in (1, 7):
        assert jnp.allclose(
            log_partition(model, Exact(chunk_size=cs)).log_z, lz_ref, atol=1e-6
        )
        m_cs, c_cs = moments(model, chunk_size=cs)
        assert jnp.allclose(m_cs, m_ref, atol=1e-6)
        assert jnp.allclose(c_cs, c_ref, atol=1e-6)

    # NonlinearIsing with non-divisible chunk_size=7
    cp = NonlinearIsing(
        J=J,
        h=h,
        potential=PiecewiseLinearPotential.uniform(5, 2.0),
    )
    lz_cp_ref = log_partition(cp, Exact(chunk_size=64)).log_z
    m_cp_ref, c_cp_ref = moments(cp, chunk_size=64)
    assert jnp.allclose(
        log_partition(cp, Exact(chunk_size=7)).log_z, lz_cp_ref, atol=1e-6
    )
    m_cp_7, c_cp_7 = moments(cp, chunk_size=7)
    assert jnp.allclose(m_cp_7, m_cp_ref, atol=1e-6)
    assert jnp.allclose(c_cp_7, c_cp_ref, atol=1e-6)


def test_filter_jit_and_filter_grad_thermodynamic_identities():
    """log_partition and moments work under eqx.filter_jit and eqx.filter_grad."""
    key = jax.random.PRNGKey(19)
    J = 0.3 * jax.random.normal(key, (5, 5))
    J = (J + J.T) / 2
    J = J.at[jnp.diag_indices(5)].set(0.0)
    h = jnp.array([0.2, -0.3, 0.15, -0.1, 0.4])
    model = Ising(J=J, h=h)

    jitted_lp = eqx.filter_jit(lambda m: log_partition(m, Exact(chunk_size=7)).log_z)
    jitted_mom = eqx.filter_jit(lambda m: moments(m, chunk_size=7))
    lz_jit = jitted_lp(model)
    m_jit, c_jit = jitted_mom(model)

    assert jnp.allclose(lz_jit, log_partition(model).log_z, atol=1e-6)
    m_ex, c_ex = moments(model)
    assert jnp.allclose(m_jit, m_ex, atol=1e-6)
    assert jnp.allclose(c_jit, c_ex, atol=1e-6)

    # Thermodynamic identity: d(log Z)/dh = m, d(log Z)/dJ_ij = 0.5 * <s_i s_j>
    grad_model = eqx.filter_grad(lambda m: log_partition(m, Exact(chunk_size=7)).log_z)(
        model
    )
    assert jnp.allclose(grad_model.h, m_ex, atol=1e-5)
    off = ~jnp.eye(5, dtype=bool)
    assert jnp.allclose(grad_model.J[off], 0.5 * c_ex[off], atol=1e-5)
