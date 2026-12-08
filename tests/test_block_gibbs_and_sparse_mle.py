"""Tests for native colored/blocked Gibbs sampling and sparse MLE sufficient statistics."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import jax_spin as jxs
from jax_spin import sampling as smp
from jax_spin.estimation import (
    AIS,
    Exact,
    all_states,
    log_partition,
    rao_blackwell_moments,
)
from jax_spin.estimation import moments as exact_moments
from jax_spin.graphs import grid_knn_edges, grid_lattice_edges
from jax_spin.inference import MLE, SNIS, Optax, Penalty
from jax_spin.inference._mle_kernels import (
    _apply_generic_mle_gradient,
    _apply_sparse_mle_gradient,
    _compute_sparse_data_moments,
    _sparse_moments_microbatched,
)
from jax_spin.models import (
    Independent,
    Interpolated,
    Ising,
    LatticeIsing,
    LowRankSparseIsing,
    NonlinearIsing,
    PiecewiseLinearPotential,
    SparseIsing,
    default_filter_spec,
    default_penalty_filter_spec,
)
from jax_spin.sampling import Gibbs, ParallelTempering, sample
from jax_spin.sampling._coloring import Coloring, resolve_coloring


def _assert_valid_coloring(coloring: Coloring, n_spins: int, edges: np.ndarray) -> None:
    """Assert that ``coloring`` partitions ``0..n_spins-1`` with no monochrome edges."""
    indices_np = np.asarray(coloring.block_indices)
    mask_np = np.asarray(coloring.block_mask)
    assert indices_np.shape == mask_np.shape
    assert indices_np.ndim == 2 and indices_np.shape[0] >= 1

    # Padded slots hold out-of-bounds sentinel n_spins
    assert np.all(indices_np[~mask_np] == n_spins)

    valid_sites = indices_np[mask_np]
    assert valid_sites.size == n_spins
    assert np.array_equal(np.sort(valid_sites), np.arange(n_spins, dtype=np.int32))

    # Build per-site color map and verify no edge connects same-color endpoints
    color_of = np.full(n_spins, -1, dtype=np.int32)
    for c in range(indices_np.shape[0]):
        color_of[indices_np[c, mask_np[c]]] = c
    assert np.all(color_of >= 0)
    if edges.shape[0] > 0:
        assert np.all(color_of[edges[:, 0]] != color_of[edges[:, 1]])


class TestGraphColoring:
    def test_independent_and_non_colorable_models(self):
        ind = Independent(jnp.zeros(8))
        col = resolve_coloring(ind)
        assert col is not None
        assert col.block_indices.shape == (1, 8)
        _assert_valid_coloring(col, 8, np.zeros((0, 2), dtype=np.int32))

        dense = Ising.zeros(6)
        assert resolve_coloring(dense) is None

        lr = LowRankSparseIsing.zeros(6, rank=2)
        assert resolve_coloring(lr) is None

        pot = PiecewiseLinearPotential(
            jnp.array([-1.0, 1.0], dtype=jnp.float32),
            jnp.array([0.0, 0.0], dtype=jnp.float32),
        )
        custom = NonlinearIsing(jnp.zeros((4, 4)), jnp.zeros(4), pot)
        assert resolve_coloring(custom) is None

    @pytest.mark.parametrize(
        ('length', 'radius', 'periodic'),
        [
            (6, 1, True),
            (5, 1, True),
            (7, 2, True),
            (8, 2, True),
            (4, 2, True),
            (7, 2, False),
        ],
    )
    def test_conv_1d_coloring_valid(self, length, radius, periodic):
        model = LatticeIsing.grid_1d(
            length, radius=radius, periodic=periodic, weights=0.2
        )
        col = resolve_coloring(model)
        assert col is not None
        dense_J = np.asarray(model.to_dense().J)
        u, v = np.nonzero(np.triu(dense_J != 0, k=1))
        edges = (
            np.stack([u, v], axis=1) if u.size > 0 else np.zeros((0, 2), dtype=np.int32)
        )
        _assert_valid_coloring(col, length, edges)

    @pytest.mark.parametrize(
        ('h', 'w', 'radius', 'periodic', 'expected_max_colors'),
        [
            (4, 4, 1, True, 2),
            (4, 5, 1, False, 2),
            (3, 4, 1, True, 6),
            (3, 3, 1, True, 9),
            (4, 4, 2, True, 16),
            (2, 2, 2, True, 4),
            (5, 5, 2, False, 9),
        ],
    )
    def test_conv_2d_coloring_valid(self, h, w, radius, periodic, expected_max_colors):
        model = LatticeIsing.grid_2d(
            h, w, radius=radius, periodic=periodic, weights=0.2
        )
        col = resolve_coloring(model)
        assert col is not None
        assert col.block_indices.shape[0] <= expected_max_colors
        dense_J = np.asarray(model.to_dense().J)
        u, v = np.nonzero(np.triu(dense_J != 0, k=1))
        edges = (
            np.stack([u, v], axis=1) if u.size > 0 else np.zeros((0, 2), dtype=np.int32)
        )
        _assert_valid_coloring(col, h * w, edges)

    def test_sparse_and_interpolated_coloring_valid(self):
        # Grid edges + kNN edges + isolated node + empty graph
        edges_lat = np.asarray(grid_lattice_edges(4, 4, radius=1, periodic=True))
        m_lat = SparseIsing.from_edges(16, edges_lat)
        col_lat = resolve_coloring(m_lat)
        assert col_lat is not None
        _assert_valid_coloring(col_lat, 16, edges_lat)

        # Interpolated(Independent, SparseIsing) inherits coloring
        interp = Interpolated(Independent(jnp.zeros(16)), m_lat, 0.5)
        col_interp = resolve_coloring(interp)
        assert col_interp is not None
        _assert_valid_coloring(col_interp, 16, edges_lat)

        edges_knn = np.asarray(grid_knn_edges(4, 4, k=5, periodic=False))
        m_knn = SparseIsing.from_edges(16, edges_knn)
        col_knn = resolve_coloring(m_knn)
        assert col_knn is not None
        _assert_valid_coloring(col_knn, 16, edges_knn)

        # Graph with isolated nodes (spin 0 and spin 4 have degree 0)
        edges_iso = np.array([[1, 2], [2, 3], [1, 3]], dtype=np.int32)
        m_iso = SparseIsing.from_edges(5, edges_iso)
        col_iso = resolve_coloring(m_iso)
        assert col_iso is not None
        _assert_valid_coloring(col_iso, 5, edges_iso)

        # Edgeless sparse model -> 1 color
        m_empty = SparseIsing.from_edges(5, np.zeros((0, 2), dtype=np.int32))
        col_empty = resolve_coloring(m_empty)
        assert col_empty is not None
        assert col_empty.block_indices.shape == (1, 5)
        _assert_valid_coloring(col_empty, 5, np.zeros((0, 2), dtype=np.int32))


class TestBlockedGibbsCorrectness:
    def test_sparse_block_gibbs_matches_exact_moments_and_clamping(self):
        edges = grid_lattice_edges(2, 3, radius=1, periodic=False)
        weights = jnp.array([0.35, -0.25, 0.4, 0.2, -0.3, 0.3, 0.15], dtype=jnp.float32)
        h = jnp.array([0.2, -0.15, 0.1, -0.2, 0.25, -0.1], dtype=jnp.float32)
        model = SparseIsing.from_edges(6, edges, weights, h=h)
        m_ex, corr_ex = exact_moments(model)

        samples = sample(
            model,
            Gibbs(n_samples=3000, burn_in=100, thinning=2, n_chains=10, update='block'),
            key=jax.random.PRNGKey(0),
        )
        m_est = jnp.mean(samples, axis=0)
        corr_est = (
            samples.astype(jnp.float32).T @ samples.astype(jnp.float32)
        ) / samples.shape[0]
        assert jnp.max(jnp.abs(m_est - m_ex)) < 0.05
        assert jnp.max(jnp.abs(corr_est - corr_ex)) < 0.06

        # Clamped spins stay fixed during block Gibbs
        clamped = sample(
            model,
            Gibbs(n_samples=200, burn_in=20, thinning=1, n_chains=4, update='block'),
            clamp_spins={0: 1, 3: -1},
            key=jax.random.PRNGKey(1),
        )
        assert jnp.all(clamped[:, 0] == 1)
        assert jnp.all(clamped[:, 3] == -1)

    def test_conv_lattice_block_gibbs_pt_and_ais_match_exact(self):
        model = LatticeIsing.grid_2d(
            2, 4, radius=1, periodic=True, weights=jnp.array([0.25, -0.15]), h=0.1
        )
        col = resolve_coloring(model)
        assert col is not None and col.block_indices.shape == (2, 4)
        m_ex, _ = exact_moments(model)
        exact_lz = log_partition(model, Exact()).log_z

        samples = sample(
            model,
            Gibbs(n_samples=2000, burn_in=80, thinning=2, n_chains=8, update='block'),
            key=jax.random.PRNGKey(2),
        )
        assert jnp.max(jnp.abs(jnp.mean(samples, axis=0) - m_ex)) < 0.06

        # ParallelTempering and AIS automatically inherit 2-color block Gibbs coloring
        pt_res = sample(
            model,
            ParallelTempering(n_betas=6, n_samples=1500, burn_in=200, thinning=1),
            key=jax.random.PRNGKey(3),
        )
        assert jnp.max(jnp.abs(jnp.mean(pt_res.samples, axis=0) - m_ex)) < 0.06

        with (
            jax.enable_x64(False),
            pytest.warns(
                UserWarning, match='accumulating AIS log-partition estimates in float32'
            ),
        ):
            ais_res = log_partition(
                model,
                AIS(n_betas=60, n_chains=64, n_sweeps_per_beta=1),
                key=jax.random.PRNGKey(4),
            )
        assert abs(float(ais_res.log_z) - float(exact_lz)) < 0.15

    def test_block_gibbs_evolve_trajectory_and_parity(self):
        edges = grid_lattice_edges(2, 3, radius=1, periodic=False)
        weights = jnp.array([0.35, -0.25, 0.4, 0.2, -0.3, 0.3, 0.15], dtype=jnp.float32)
        h = jnp.array([0.2, -0.15, 0.1, -0.2, 0.25, -0.1], dtype=jnp.float32)
        sparse = SparseIsing.from_edges(6, edges, weights, h=h)
        init = jnp.array([1, -1, 1, -1, 1, -1], dtype=jnp.int8)
        key = jax.random.PRNGKey(9)
        n_steps = 5

        traj_block = smp.advance_chain(
            sparse,
            n_steps=n_steps,
            initial_state=init,
            return_trajectory=True,
            key=key,
            kernel=smp.GibbsKernel(update='block'),
        )
        final_block = smp.advance_chain(
            sparse,
            n_steps=n_steps,
            initial_state=init,
            return_trajectory=False,
            key=key,
            kernel=smp.GibbsKernel(update='block'),
        )
        assert traj_block.shape == (n_steps + 1, sparse.n_spins)
        assert jnp.array_equal(traj_block[0], init)
        assert jnp.array_equal(traj_block[-1], final_block)

        # update='auto' selects block Gibbs and matches update='block' bit-for-bit
        traj_auto = smp.advance_chain(
            sparse,
            n_steps=n_steps,
            initial_state=init,
            return_trajectory=True,
            key=key,
            kernel=smp.GibbsKernel(update='auto'),
        )
        assert jnp.array_equal(traj_auto, traj_block)

        # Batched block Gibbs trajectory (n_trajectories > 1) matches return_trajectory=False
        traj_batch = smp.advance_chain(
            sparse,
            n_steps=n_steps,
            n_trajectories=4,
            clamp_spins={0: 1},
            return_trajectory=True,
            key=key,
            kernel=smp.GibbsKernel(update='block'),
        )
        final_batch = smp.advance_chain(
            sparse,
            n_steps=n_steps,
            n_trajectories=4,
            clamp_spins={0: 1},
            return_trajectory=False,
            key=key,
            kernel=smp.GibbsKernel(update='block'),
        )
        assert traj_batch.shape == (4, n_steps + 1, sparse.n_spins)
        assert jnp.all(traj_batch[:, :, 0] == 1)
        assert jnp.array_equal(traj_batch[:, -1, :], final_batch)

    def test_update_mode_validation_errors(self):
        with pytest.raises(ValueError, match='update'):
            Gibbs(update='invalid')  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='sweep_units'):
            Gibbs(sweep_units=False, update='block')

        dense = Ising.zeros(4)
        with pytest.raises(ValueError, match='does not support parallel block Gibbs'):
            sample(
                dense,
                Gibbs(n_samples=10, burn_in=1, update='block'),
                key=jax.random.PRNGKey(0),
            )

        sparse = SparseIsing.from_edges(4, grid_lattice_edges(2, 2))
        for bad_update in ('block', 'sequential'):
            with pytest.raises(TypeError, match='update'):
                smp.advance_chain(
                    sparse,
                    n_steps=2,
                    key=jax.random.PRNGKey(0),
                    kernel=smp.MetropolisKernel(update=bad_update),
                )


def test_sparse_mle_float16_moments_remain_finite():
    model = SparseIsing.from_edges(
        4, jnp.array([[0, 1], [1, 2], [2, 3]]), dtype=jnp.float16
    )
    data = jnp.ones((70_000, 4), dtype=jnp.int8)
    method = MLE(
        sampler=Gibbs(n_samples=8, burn_in=0, thinning=1),
        solver=Optax.adam(max_steps=1),
        rao_blackwell=False,
    )
    result = jxs.fit(data, method, init_model=model, key=jax.random.key(5))

    assert result.history is not None
    assert bool(jnp.all(jnp.isfinite(result.history)))
    assert result.model.weights.dtype == result.model.h.dtype == jnp.float16
    assert bool(jnp.all(jnp.isfinite(result.model.weights)))
    assert bool(jnp.all(result.model.h > 0))


class TestSparseMLEFastPath:
    @pytest.mark.parametrize('penalize_fields', [False, True])
    def test_sparse_mle_gradient_matches_generic_and_rb_matches_dense(
        self, penalize_fields
    ):
        edges = grid_lattice_edges(2, 3, radius=1, periodic=False)
        weights = jnp.array(
            [0.3, -0.2, 0.25, -0.15, 0.1, 0.35, -0.25], dtype=jnp.float32
        )
        h = jnp.array([0.1, -0.2, 0.15, -0.05, 0.2, -0.1], dtype=jnp.float32)
        model = SparseIsing.from_edges(6, edges, weights, h=h)

        states = all_states(6)
        probs = jax.nn.softmax(-eqx.filter_vmap(model.energy)(states))
        X_i8 = states[
            jax.random.choice(jax.random.PRNGKey(10), 64, (120,), p=probs)
        ].astype(jnp.int8)
        smp_i8 = states[
            jax.random.choice(jax.random.PRNGKey(11), 64, (80,), p=probs)
        ].astype(jnp.int8)
        w_snis = jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(12), (80,)))

        # 1. Raw sparse gradient matches generic contrastive-energy gradient identically
        fspec = default_filter_spec(model)
        pspec = default_penalty_filter_spec(
            model, filter_spec=fspec, penalize_fields=penalize_fields
        )
        opt = optax.sgd(0.1)
        trainable, _ = eqx.partition(model, fspec)
        ost = opt.init(trainable)
        l1 = jnp.asarray(0.02, dtype=jnp.float32)
        l2 = jnp.asarray(0.05, dtype=jnp.float32)
        l1_h = l1 if penalize_fields else jnp.asarray(0.0, dtype=jnp.float32)
        l2_h = l2 if penalize_fields else jnp.asarray(0.0, dtype=jnp.float32)

        m_data, e_data = _compute_sparse_data_moments(model, X_i8, dtype=jnp.float32)
        m_mod, e_mod = _sparse_moments_microbatched(
            model, smp_i8, weights=w_snis, rao_blackwell=False, dtype=jnp.float32
        )
        m_fast, _, gnorm_fast = _apply_sparse_mle_gradient(
            model,
            ost,
            m_data,
            e_data,
            m_mod,
            e_mod,
            l1,
            l2,
            l1_h,
            l2_h,
            opt,
            fspec,
            None,
        )
        m_gen, _, gnorm_gen = _apply_generic_mle_gradient(
            model, ost, X_i8, smp_i8, w_snis, l1, l2, opt, fspec, pspec, None
        )
        assert jnp.allclose(m_fast.weights, m_gen.weights, atol=1e-6)
        assert jnp.allclose(m_fast.h, m_gen.h, atol=1e-6)
        assert jnp.allclose(gnorm_fast, gnorm_gen, atol=1e-6)

        # 2. Sparse Rao-Blackwellized moments match dense rao_blackwell_moments
        m_rb_sp, e_rb_sp = _sparse_moments_microbatched(
            model, smp_i8, weights=w_snis, rao_blackwell=True, dtype=jnp.float32
        )
        m_rb_dense, c_rb_dense = rao_blackwell_moments(
            model.to_dense(), smp_i8, weights=w_snis
        )
        rows = jnp.broadcast_to(jnp.arange(6)[:, None], model.neighbors.shape)
        expected_e_rb = jnp.where(model.mask, c_rb_dense[rows, model.neighbors], 0.0)
        assert jnp.allclose(m_rb_sp, m_rb_dense, atol=1e-6)
        assert jnp.allclose(e_rb_sp, expected_e_rb, atol=1e-6)

    @pytest.mark.parametrize('reweight', [None, SNIS(ess_threshold=0.9)])
    @pytest.mark.parametrize('rao_blackwell', [True, False])
    def test_sparse_mle_and_snis_end_to_end_int8(self, reweight, rao_blackwell):
        edges = grid_lattice_edges(2, 3, radius=1, periodic=False)
        target = SparseIsing.from_edges(
            6,
            edges,
            jnp.array([0.4, -0.3, 0.35, 0.25, -0.2, 0.3, 0.2], dtype=jnp.float32),
            h=jnp.array([0.1, -0.1, 0.2, -0.2, 0.1, 0.0], dtype=jnp.float32),
        )
        X_i8 = sample(
            target,
            Gibbs(n_samples=600, burn_in=50, thinning=2, n_chains=6),
            key=jax.random.PRNGKey(20),
        ).astype(jnp.int8)
        init = SparseIsing.from_edges(6, edges)

        res = jxs.fit(
            X_i8,
            MLE(
                sampler=Gibbs(n_samples=200, burn_in=10, thinning=1, n_chains=4),
                solver=Optax.adam(5e-2, max_steps=25),
                penalty=Penalty(l2=1e-3),
                reweight=reweight,
                rao_blackwell=rao_blackwell,
            ),
            init_model=init,
            key=jax.random.PRNGKey(21),
        )

        assert isinstance(res.model, SparseIsing)
        assert jnp.all(jnp.isfinite(res.model.weights))
        assert jnp.all(jnp.isfinite(res.model.h))
        # Symmetry & zero padding preserved
        assert jnp.array_equal(res.model.weights, res.model.symmetrize().weights)
        assert jnp.max(jnp.abs(res.model.weights - target.weights)) < 0.35
