"""Tests for post-refactor parity fixes and selected API additions."""

from dataclasses import FrozenInstanceError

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
from jax_spin import sampling as smp


class _CustomKinetic(mdl.KineticModel):
    """Custom KineticModel subclass for testing generic KineticMLE."""

    J: jnp.ndarray
    h: jnp.ndarray

    @property
    def n_spins(self) -> int:
        return int(self.h.shape[0])

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        return 2.0 * (jnp.tanh(state.astype(self.J.dtype) @ self.J.T) + self.h)


def test_independent_and_sparse_constructors() -> None:
    key = jax.random.PRNGKey(0)
    ind_zero = mdl.Independent.zeros(5)
    assert ind_zero.n_spins == 5
    assert jnp.array_equal(ind_zero.h, jnp.zeros(5, dtype=jnp.float32))

    ind_rand = mdl.Independent.random(5, field_scale=0.5, key=key)
    assert ind_rand.n_spins == 5
    assert ind_rand.h.dtype == jnp.float32
    assert float(jnp.linalg.norm(ind_rand.h)) > 0.0

    with pytest.raises(ValueError, match='n_spins'):
        mdl.Independent.zeros(0)
    with pytest.raises(ValueError, match='field_scale'):
        mdl.Independent.random(3, field_scale=-1.0, key=key)

    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    sc = mdl.SparseCouplings.random_from_edges(4, edges, key=key)
    assert sc.n_spins == 4
    assert jnp.array_equal(sc.to_dense(), sc.to_dense().T)

    sp = mdl.SparseIsing.random_from_edges(4, edges, field_scale=0.2, key=key)
    assert sp.n_spins == 4
    assert float(jnp.linalg.norm(sp.weights)) > 0.0
    assert float(jnp.linalg.norm(sp.h)) > 0.0
    assert jnp.array_equal(sp.to_dense().J, sp.to_dense().J.T)


def test_result_dataclasses_are_frozen() -> None:
    key = jax.random.PRNGKey(1)
    model = mdl.Ising.random(3, key=key)
    with jax.enable_x64():
        ais_res = jxs.log_partition(model, est.AIS(n_betas=4, n_chains=4), key=key)
        pt_res = jxs.sample(
            model, smp.ParallelTempering(n_betas=3, n_samples=4, burn_in=1), key=key
        )
        pt_lz = jxs.estimation.log_partition_from_pt(pt_res)
    diag = smp.summarize_diagnostics(
        jxs.sample(model, smp.Gibbs(n_samples=20, burn_in=2), key=key),
        verbose=False,
    )

    with pytest.raises(FrozenInstanceError):
        ais_res.log_z = jnp.asarray(0.0)  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        pt_res.base_log_z = jnp.asarray(0.0)  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        pt_lz.log_z = jnp.asarray(0.0)  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        diag.ess = 0.0  # type: ignore[misc]


def test_kinetic_clamp_spins_in_step_trajectory_and_evolve() -> None:
    key = jax.random.PRNGKey(2)
    model = mdl.KineticIsing.random(5, key=key)
    clamp = {0: 1, 3: -1}
    s0 = jnp.array([-1, 1, -1, 1, -1], dtype=jnp.int8)

    nxt = model.step(s0, clamp_spins=clamp, key=key)
    assert int(nxt[0]) == 1 and int(nxt[3]) == -1

    traj = jxs.evolve(
        model, 12, initial_state=s0, clamp_spins=clamp, return_trajectory=True, key=key
    )
    assert traj.shape == (13, 5)
    assert jnp.all(traj[:, 0] == 1)
    assert jnp.all(traj[:, 3] == -1)

    final_only = jxs.evolve(
        model, 12, initial_state=s0, clamp_spins=clamp, return_trajectory=False, key=key
    )
    assert jnp.array_equal(final_only, traj[-1])

    b_traj = jxs.evolve(
        model, 5, n_trajectories=3, clamp_spins=clamp, return_trajectory=True, key=key
    )
    assert b_traj.shape == (3, 6, 5)
    assert jnp.all(b_traj[:, :, 0] == 1)
    assert jnp.all(b_traj[:, :, 3] == -1)
    b_final_only = jxs.evolve(
        model, 5, n_trajectories=3, clamp_spins=clamp, return_trajectory=False, key=key
    )
    assert jnp.array_equal(b_final_only, b_traj[:, -1, :])


def test_independent_exact_moments_entropy_kl_and_log_prob() -> None:
    # Independent moments work for N > 24 in O(N^2) without enumerating 2^N states
    big_ind = mdl.Independent.random(30, key=jax.random.PRNGKey(3))
    m_big, corr_big = est.moments(big_ind)
    assert m_big.shape == (30,)
    assert corr_big.shape == (30, 30)
    assert jnp.allclose(m_big, jnp.tanh(big_ind.h), atol=1e-6)
    assert jnp.allclose(jnp.diag(corr_big), jnp.ones(30), atol=1e-6)
    assert jnp.isfinite(est.entropy(big_ind))
    assert jnp.isclose(est.kl_divergence(big_ind, big_ind), 0.0, atol=1e-6)

    # Small N: compare Independent closed forms against brute-force enumeration
    p_ind = mdl.Independent(jnp.array([0.4, -0.7, 0.2, 1.1]))
    q_ind = mdl.Independent(jnp.array([-0.2, 0.5, 0.2, 0.3]))
    states = est.all_states(4)
    p_probs = jnp.exp(p_ind.log_prob(states))
    q_probs = jnp.exp(q_ind.log_prob(states))
    expected_H = -jnp.sum(p_probs * jnp.log(p_probs))
    expected_KL = jnp.sum(p_probs * (jnp.log(p_probs) - jnp.log(q_probs)))
    assert jnp.isclose(est.entropy(p_ind), expected_H, atol=1e-6)
    assert jnp.isclose(est.kl_divergence(p_ind, q_ind), expected_KL, atol=1e-6)

    # General Ising: verify entropy, kl_divergence, and log_prob
    p_ising = mdl.Ising.random(4, key=jax.random.PRNGKey(4))
    q_ising = mdl.Ising.random(4, key=jax.random.PRNGKey(5))
    lp_p = est.log_prob(states, p_ising)
    lp_q = est.log_prob(states, q_ising)
    assert lp_p.shape == (16,)
    assert jnp.isclose(est.log_prob(states[0], p_ising), lp_p[0], atol=1e-6)
    assert jnp.isclose(jnp.sum(jnp.exp(lp_p)), 1.0, atol=1e-5)
    assert jnp.isclose(-jnp.mean(lp_p), jxs.nll(states, p_ising), atol=1e-6)

    probs_p = jnp.exp(lp_p)
    assert jnp.isclose(
        est.entropy(p_ising, chunk_size=5),
        -jnp.sum(probs_p * lp_p),
        atol=1e-5,
    )
    assert jnp.isclose(
        est.kl_divergence(p_ising, q_ising, chunk_size=5),
        jnp.sum(probs_p * (lp_p - lp_q)),
        atol=1e-5,
    )
    assert jnp.isclose(est.kl_divergence(p_ising, p_ising), 0.0, atol=1e-5)

    # KineticModel log_prob
    kin = mdl.KineticIsing.random(4, key=jax.random.PRNGKey(6))
    traj = jxs.evolve(kin, 10, return_trajectory=True, key=jax.random.PRNGKey(7))
    lp_kin = jxs.log_transition_prob(traj, kin)
    assert lp_kin.shape == (10,)
    assert jnp.isclose(-jnp.mean(lp_kin), jxs.transition_nll(traj, kin), atol=1e-6)


def test_pt_and_ais_update_mode() -> None:
    key = jax.random.PRNGKey(8)
    lattice = mdl.LatticeIsing.grid_2d(3, 3, weights=0.2, h=0.0)
    dense = mdl.Ising.random(4, key=key)

    pt_seq = smp.ParallelTempering(
        n_betas=3, n_samples=4, burn_in=1, update='sequential'
    )
    pt_blk = smp.ParallelTempering(n_betas=3, n_samples=4, burn_in=1, update='block')
    assert pt_seq != pt_blk
    assert jxs.sample(lattice, pt_seq, key=key).samples.shape == (4, 9)
    assert jxs.sample(lattice, pt_blk, key=key).samples.shape == (4, 9)
    with pytest.raises(ValueError, match='block'):
        jxs.sample(dense, pt_blk, key=key)
    with pytest.raises(ValueError, match='sweep_units=True'):
        smp.ParallelTempering(sweep_units=False, update='block')

    ais_seq = est.AIS(n_betas=4, n_chains=4, update='sequential')
    ais_blk = est.AIS(n_betas=4, n_chains=4, update='block')
    assert ais_seq != ais_blk
    with jax.enable_x64():
        assert jnp.isfinite(jxs.log_partition(lattice, ais_seq, key=key).log_z)
        assert jnp.isfinite(jxs.log_partition(lattice, ais_blk, key=key).log_z)
        with pytest.raises(ValueError, match='block'):
            jxs.log_partition(dense, ais_blk, key=key)
    with pytest.raises(ValueError, match='sweep_units=True'):
        est.AIS(sweep_units=False, update='block')


def test_binary_spin_conversions() -> None:
    bits = jnp.array([[0, 1, 0], [1, 1, 0]], dtype=jnp.int32)
    spins = stats.binary_to_spins(bits)
    assert spins.dtype == jnp.int8
    assert jnp.array_equal(spins, jnp.array([[-1, 1, -1], [1, 1, -1]], dtype=jnp.int8))
    assert jnp.array_equal(
        stats.binary_to_spins(bits.astype(jnp.bool_)),
        spins,
    )
    roundtrip = stats.spins_to_binary(spins)
    assert roundtrip.dtype == jnp.int8
    assert jnp.array_equal(roundtrip, bits.astype(jnp.int8))

    with pytest.raises(ValueError, match=r'\{0, 1\}'):
        stats.binary_to_spins(jnp.array([-1, 1]))
    with pytest.raises(ValueError, match=r'\{-1, \+1\}'):
        stats.spins_to_binary(jnp.array([0, 1]))


def test_clip_and_nonnegative_couplings_constraints() -> None:
    key = jax.random.PRNGKey(9)
    ising = mdl.Ising.random(4, key=key)
    nonneg = constraints.NonnegativeCouplings()
    proj_ising = nonneg(ising)
    assert isinstance(proj_ising, mdl.Ising)
    assert bool(jnp.all(proj_ising.J >= 0.0))
    assert jnp.array_equal(jnp.diag(proj_ising.J), jnp.zeros(4))

    clipped = constraints.ClipCouplings(-0.1, 0.1)(ising)
    assert isinstance(clipped, mdl.Ising)
    assert bool(jnp.all((clipped.J >= -0.1) & (clipped.J <= 0.1)))

    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    sparse = mdl.SparseIsing.random_from_edges(4, edges, key=key)
    proj_sparse = nonneg(sparse)
    assert isinstance(proj_sparse, mdl.SparseIsing)
    assert bool(jnp.all(proj_sparse.weights >= 0.0))
    assert bool(jnp.all(proj_sparse.weights[~proj_sparse.mask] == 0.0))

    lat = mdl.LatticeIsing.grid_1d(4, weights=jnp.array([-0.5]))
    proj_lat = nonneg(lat)
    assert isinstance(proj_lat, mdl.LatticeIsing)
    assert bool(jnp.all(proj_lat.weights >= 0.0))

    kin = mdl.KineticIsing.random(4, key=key)
    proj_kin = nonneg(kin)
    assert isinstance(proj_kin, mdl.KineticIsing)
    assert bool(jnp.all(proj_kin.J >= 0.0))

    with pytest.raises(ValueError, match='cannot exceed'):
        constraints.ClipCouplings(1.0, -1.0)


def test_decoupled_pl_optax_and_mask_parity() -> None:
    key = jax.random.PRNGKey(10)
    mask = jnp.array(
        [
            [0, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
        ],
        dtype=bool,
    )
    J_true = jnp.where(mask, 0.5, 0.0)
    true_m = mdl.Ising(J=J_true, h=jnp.array([0.2, -0.1, 0.1, -0.2]))
    X = jxs.sample(true_m, smp.Gibbs(n_samples=300, burn_in=20), key=key)

    res_mask = jxs.fit(
        X,
        jxs.inference.DecoupledPseudolikelihood(
            constraint=constraints.ApplyMask(mask),
            solver=inf.LBFGS(max_steps=30, tol=1e-5),
        ),
    )
    assert jnp.all(res_mask.model.J[~mask] == 0.0)
    assert bool(jnp.all(res_mask.model.J[mask] > 0.1))

    res_opt = jxs.fit(
        X,
        jxs.inference.DecoupledPseudolikelihood(
            constraint=constraints.ApplyMask(mask),
            solver=inf.Optax.adam(5e-2, max_steps=40),
        ),
    )
    assert res_opt.history is not None
    assert float(res_opt.history[-1]) < float(res_opt.history[0])
    assert jnp.all(res_opt.model.J[~mask] == 0.0)

    # Asymmetric mask and non-ApplyMask constraints rejected in decoupled mode
    asym_mask = mask.at[0, 3].set(True)
    with pytest.raises(ValueError, match='symmetric'):
        jxs.inference.DecoupledPseudolikelihood(
            constraint=constraints.ApplyMask(asym_mask)
        )
    with pytest.raises(ValueError, match='ApplyMask'):
        jxs.inference.DecoupledPseudolikelihood(
            constraint=constraints.NonnegativeCouplings()
        )


def test_generic_kinetic_mle_custom_model_and_constraints() -> None:
    key = jax.random.PRNGKey(11)
    true_custom = _CustomKinetic(
        J=jnp.array([[0.4, -0.5, 0.2], [0.5, 0.3, -0.4], [-0.3, 0.4, 0.3]]),
        h=jnp.array([0.2, -0.2, 0.1]),
    )
    traj = jxs.evolve(true_custom, 400, return_trajectory=True, key=key)
    init_custom = _CustomKinetic(
        J=jnp.zeros((3, 3), dtype=jnp.float32),
        h=jnp.zeros(3, dtype=jnp.float32),
    )

    # Model-first fit with a custom kinetic architecture
    res_lbfgs = jxs.fit(traj, jxs.inference.KineticMLE(), init_model=init_custom)
    assert isinstance(res_lbfgs.model, _CustomKinetic)
    assert float(jxs.transition_nll(traj, res_lbfgs.model)) < float(
        jxs.transition_nll(traj, init_custom)
    )

    # FISTA + L1 on custom KineticModel
    res_fista = jxs.fit(
        traj,
        inf.KineticMLE(
            penalty=inf.Penalty(l1=0.05),
            solver=inf.FISTA(max_steps=40, tol=1e-5),
        ),
        init_model=init_custom,
    )
    assert isinstance(res_fista.model, _CustomKinetic)
    assert float(jxs.transition_nll(traj, res_fista.model)) < float(
        jxs.transition_nll(traj, init_custom)
    )

    # Optax + filter_spec freezing h + custom constraint callable
    fspec = eqx.tree_at(lambda m: m.h, mdl.default_filter_spec(init_custom), False)
    res_opt = jxs.fit(
        traj,
        inf.KineticMLE(
            solver=inf.Optax.adam(5e-2, max_steps=30),
            filter_spec=fspec,
            constraint=lambda m: eqx.tree_at(lambda x: x.J, m, jnp.maximum(m.J, 0.0)),
        ),
        init_model=init_custom,
    )
    assert jnp.array_equal(res_opt.model.h, init_custom.h)
    assert bool(jnp.all(res_opt.model.J >= 0.0))

    with pytest.raises(TypeError, match='ClipCouplings'):
        constraints.NonnegativeCouplings()(init_custom)


def test_mle_contrastive_divergence_non_persistent() -> None:
    key = jax.random.PRNGKey(12)
    true_m = mdl.Ising.random(4, coupling_scale=0.35, key=key)
    X = jxs.sample(true_m, smp.Gibbs(n_samples=300, burn_in=20), key=key)

    cd1 = inf.MLE(
        sampler=smp.Gibbs(n_samples=32, n_chains=32, burn_in=0, thinning=1),
        solver=inf.Optax.adam(5e-2, max_steps=30),
        persistent=False,
    )
    res = jxs.fit(X, cd1, key=jax.random.PRNGKey(13))
    assert float(jxs.nll(X, res.model)) < float(jxs.nll(X, mdl.Ising.zeros(4)))

    # SparseIsing fast path with CD-1
    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32)
    sp_init = mdl.SparseIsing.from_edges(4, edges)
    res_sp = jxs.fit(X, cd1, init_model=sp_init, key=jax.random.PRNGKey(14))
    assert float(jxs.nll(X, res_sp.model)) < float(jxs.nll(X, sp_init))

    # Generic model path with CD-1 + minibatching
    lat_init = mdl.LatticeIsing.grid_1d(4)
    cd1_mb = inf.MLE(
        sampler=smp.Gibbs(n_samples=16, n_chains=16, burn_in=0, thinning=1),
        solver=inf.Optax.adam(5e-2, max_steps=20, batch_size=64),
        persistent=False,
    )
    res_lat = jxs.fit(X, cd1_mb, init_model=lat_init, key=jax.random.PRNGKey(15))
    assert jnp.all(jnp.isfinite(res_lat.model.weights))

    # persistent=False rejects SNIS
    with pytest.raises(ValueError, match='Contrastive Divergence'):
        inf.MLE(reweight=inf.SNIS(), persistent=False)
