"""Tests for sparse neighbor-list and structured binary energy-based models."""

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin import sampling as smp
from jax_spin.constraints import EnforceInvariants
from jax_spin.estimation import AIS, log_partition, moments
from jax_spin.graphs import grid_knn_mask
from jax_spin.inference import FISTA, LBFGS, NCE, Optax, Penalty, Pseudolikelihood
from jax_spin.models import (
    LatticeIsing,
    LowRankSparseIsing,
    SparseCouplings,
    SparseIsing,
    count_parameters,
    default_filter_spec,
)
from jax_spin.models.base import EnergyModel
from jax_spin.sampling import Gibbs, ParallelTempering, sample
from tests.model_conformance import assert_model_conforms


def _random_states(key: jnp.ndarray, n_states: int, n_spins: int) -> jnp.ndarray:
    return (2 * jax.random.bernoulli(key, 0.5, (n_states, n_spins)) - 1).astype(
        jnp.float32
    )


def _grid_2d_edges(height: int, width: int) -> np.ndarray:
    """Build undirected 4-neighbor edge list for a 2D open grid in O(N) memory."""
    idx = np.arange(height * width, dtype=np.int32).reshape(height, width)
    horiz = np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1)
    vert = np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], axis=1)
    return np.concatenate([horiz, vert], axis=0)


def _assert_matches_dense(
    model, states: jnp.ndarray, *, check_exact: bool = False
) -> None:
    dense = model.to_dense()
    energies = eqx.filter_vmap(model.energy)(states)
    dense_energies = eqx.filter_vmap(dense.energy)(states)
    assert jnp.allclose(energies, dense_energies, atol=1e-5)

    logits = eqx.filter_vmap(model.conditional_logits)(states)
    dense_logits = eqx.filter_vmap(dense.conditional_logits)(states)
    assert jnp.allclose(logits, dense_logits, atol=1e-5)

    if check_exact:
        assert jnp.allclose(
            log_partition(model).log_z, log_partition(dense).log_z, atol=1e-5
        )
        m_model, c_model = moments(model)
        m_dense, c_dense = moments(dense)
        assert jnp.allclose(m_model, m_dense, atol=1e-5)
        assert jnp.allclose(c_model, c_dense, atol=1e-5)


@pytest.fixture(scope='module')
def small_models():
    """Shared 6-spin (2x3) structured models and synthetic samples for fast JIT reuse."""
    key = jax.random.PRNGKey(0)
    k_j, k_h, k_u, k_s, k_data = jax.random.split(key, 5)

    mask = grid_knn_mask(2, 3, k=2, periodic=False, symmetrize=True)
    raw_J = 0.25 * jax.random.normal(k_j, (6, 6))
    J_sparse = 0.5 * (raw_J + raw_J.T) * mask
    J_sparse = J_sparse.at[jnp.diag_indices(6)].set(0.0)
    h = 0.2 * jax.random.normal(k_h, (6,))

    sparse_model = SparseIsing.from_dense(J_sparse, h, mask=mask)

    U = 0.25 * jax.random.normal(k_u, (6, 2))
    d = jnp.array([0.4, -0.35], dtype=jnp.float32)
    lr_sparse_model = LowRankSparseIsing(
        U=U,
        d=d,
        h=h,
        sparse=SparseCouplings.from_dense(J_sparse, mask=mask),
    )

    conv_model = LatticeIsing.grid_2d(
        2,
        3,
        radius=1,
        periodic=False,
        weights=jnp.array([0.25, -0.2], dtype=jnp.float32),
        h=h,
    )

    states = _random_states(k_s, 3, 6)
    samples = _random_states(k_data, 64, 6)
    return {
        'mask': mask,
        'J_sparse': J_sparse,
        'h': h,
        'sparse': sparse_model,
        'lr_sparse': lr_sparse_model,
        'conv': conv_model,
        'states': states,
        'samples': samples,
    }


class TestSparseIsingModel:
    def test_conformance_and_dense_equivalence(self, small_models):
        model = small_models['sparse']
        states = small_models['states']
        assert_model_conforms(model, states)
        _assert_matches_dense(model, states, check_exact=True)
        assert jnp.allclose(model.to_dense().J, small_models['J_sparse'], atol=1e-6)

    def test_batch_quadratic_form_microbatch_matches_direct_and_grads(
        self, small_models, monkeypatch
    ):
        import jax_spin.models.sparse as sparse_mod

        model = small_models['sparse']
        samples = small_models['samples'][:17].astype(jnp.int8)  # non-divisible length
        direct_e = model.batch_energy(samples)
        direct_g = eqx.filter_grad(lambda m: jnp.mean(m.batch_energy(samples)))(model)

        # Force chunk_size=5 (3 full chunks + remainder of 2)
        itemsize = jnp.dtype(model.weights.dtype).itemsize
        monkeypatch.setattr(
            sparse_mod,
            '_SPARSE_BATCH_TARGET_BYTES',
            5 * model.n_spins * model.max_degree * itemsize,
        )
        chunked_e = model.batch_energy(samples)
        chunked_g = eqx.filter_grad(lambda m: jnp.mean(m.batch_energy(samples)))(model)
        assert jnp.allclose(chunked_e, direct_e, atol=1e-6)
        assert jnp.allclose(chunked_g.weights, direct_g.weights, atol=1e-6)
        assert jnp.allclose(chunked_g.h, direct_g.h, atol=1e-6)

    def test_constructors_and_empty_graph(self, small_models):
        mask = small_models['mask']
        h = small_models['h']
        J_sparse = small_models['J_sparse']
        states = small_models['states']

        from_mask_zero = SparseIsing.from_adjacency_mask(mask)
        assert from_mask_zero.n_spins == 6
        assert jnp.all(from_mask_zero.weights == 0.0)
        assert jnp.all(from_mask_zero.h == 0.0)
        assert_model_conforms(from_mask_zero, states[:2])

        from_mask_dense_w = SparseIsing.from_adjacency_mask(mask, J_sparse, h)
        assert jnp.allclose(from_mask_dense_w.to_dense().J, J_sparse, atol=1e-6)

        from_mask_slot_w = SparseIsing.from_adjacency_mask(
            mask, small_models['sparse'].weights, h
        )
        assert jnp.allclose(from_mask_slot_w.to_dense().J, J_sparse, atol=1e-6)

        edges = _grid_2d_edges(2, 3)
        edge_w = np.linspace(-0.2, 0.3, edges.shape[0], dtype=np.float32)
        from_edges = SparseIsing.from_edges(6, edges, edge_w, h=h)
        assert_model_conforms(from_edges, states[:2])
        _assert_matches_dense(from_edges, states)

        from_edges_f32 = SparseIsing.from_edges(6, edges, dtype=jnp.float32)
        assert from_edges_f32.weights.dtype == jnp.float32
        assert from_edges_f32.h.dtype == jnp.float32
        assert 'SparseCouplings' in repr(small_models['lr_sparse'].sparse)

        assert jnp.allclose(
            from_edges.neg_log_pseudolikelihood(states[0]),
            from_edges.to_dense().neg_log_pseudolikelihood(states[0]),
            atol=1e-5,
        )

        empty = SparseIsing.from_dense(jnp.zeros((6, 6)), h)
        assert empty.max_degree == 0
        assert_model_conforms(empty, states[:2])
        _assert_matches_dense(empty, states)

    def test_invariants_filter_spec_and_param_count(self, small_models):
        model = small_models['sparse']
        spec = default_filter_spec(model)
        assert spec.weights is True
        assert spec.h is True
        assert spec.neighbors is False
        assert spec.mask is False
        assert spec.rev_slot is False
        assert count_parameters(model) == model.weights.size + model.h.size

        corrupted_w = jax.random.normal(jax.random.PRNGKey(9), model.weights.shape)
        broken = eqx.tree_at(lambda m: m.couplings.weights, model, corrupted_w)
        restored = eqx.filter_jit(EnforceInvariants())(broken)
        assert isinstance(restored, SparseIsing)
        rev_w = restored.weights[restored.neighbors, restored.rev_slot]
        assert jnp.all((~restored.mask) | (restored.weights == rev_w))
        assert jnp.all(restored.weights[~restored.mask] == 0.0)
        assert_model_conforms(restored, small_models['states'][:1])

        trainable, static = eqx.partition(model, spec)
        grad = eqx.filter_grad(
            lambda tr: eqx.combine(tr, static).energy(small_models['states'][0])
        )(trainable)
        raw_grad = eqx.tree_at(lambda g: g.couplings.weights, grad, corrupted_w)
        proj_grad = model.project_gradient(raw_grad)
        rev_g = proj_grad.weights[model.neighbors, model.rev_slot]
        assert jnp.all((~model.mask) | (proj_grad.weights == rev_g))
        assert jnp.all(proj_grad.weights[~model.mask] == 0.0)
        none_grad = eqx.tree_at(lambda g: g.couplings.weights, grad, None)
        assert model.project_gradient(none_grad).weights is None

    def test_validation_errors(self):
        J_asym = jnp.array([[0.0, 1.0], [0.0, 0.0]])
        with pytest.raises(ValueError, match='symmetric'):
            SparseIsing.from_dense(J_asym, jnp.zeros(2))

        J_diag = jnp.eye(2)
        with pytest.raises(ValueError, match='zero diagonal'):
            SparseIsing.from_dense(J_diag, jnp.zeros(2))

        mask_diag = jnp.eye(2, dtype=bool)
        with pytest.raises(ValueError, match='zero diagonal'):
            SparseIsing.from_adjacency_mask(mask_diag)

        with pytest.raises(ValueError, match='rev_slot'):
            SparseIsing(
                couplings=SparseCouplings(
                    neighbors=jnp.array([[1, 0], [0, 0]], dtype=jnp.int32),
                    weights=jnp.array([[0.5, 0.0], [0.5, 0.0]], dtype=jnp.float32),
                    mask=jnp.array([[True, False], [True, False]]),
                    rev_slot=jnp.array([[1, 0], [0, 0]], dtype=jnp.int32),
                ),
                h=jnp.zeros(2),
            )

        with pytest.raises(TypeError, match='SparseCouplings'):
            SparseIsing(couplings='not_couplings', h=jnp.zeros(2))  # type: ignore[arg-type]


class TestLowRankSparseIsingModel:
    def test_conformance_and_dense_equivalence(self, small_models):
        states = small_models['states']

        model_both = small_models['lr_sparse']
        assert_model_conforms(model_both, states)
        assert_model_conforms(model_both, states[:1].astype(jnp.int32))
        _assert_matches_dense(model_both, states, check_exact=True)

        model_lr = LowRankSparseIsing(
            U=model_both.U,
            d=jnp.array([0.5, -0.4], dtype=jnp.float32),
            h=model_both.h,
            sparse=None,
        )
        assert_model_conforms(model_lr, states[:2])
        _assert_matches_dense(model_lr, states)

        model_r0 = LowRankSparseIsing(
            U=jnp.zeros((6, 0)),
            d=jnp.zeros((0,)),
            h=model_both.h,
            sparse=None,
        )
        assert_model_conforms(model_r0, states[:1])
        _assert_matches_dense(model_r0, states)

        # zeros and random factories
        z = LowRankSparseIsing.zeros(6, 2)
        assert z.n_spins == 6 and z.rank == 2 and z.sparse is None
        assert jnp.all(z.U == 0.0) and jnp.all(z.d == 0.0) and jnp.all(z.h == 0.0)
        z_sparse = LowRankSparseIsing.zeros(6, 2, sparse=model_both.sparse)
        assert z_sparse.sparse is model_both.sparse

        rnd = LowRankSparseIsing.random(6, 2, key=jax.random.PRNGKey(12))
        assert rnd.n_spins == 6 and rnd.rank == 2
        assert_model_conforms(rnd, states[:2])
        _assert_matches_dense(rnd, states)
        rnd_zero_scale = LowRankSparseIsing.random(
            6, 2, coupling_scale=0.0, field_scale=0.0, key=jax.random.PRNGKey(13)
        )
        assert jnp.all(rnd_zero_scale.d == 0.0) and jnp.all(rnd_zero_scale.h == 0.0)
        rnd_scaled = LowRankSparseIsing.random(
            6, 2, coupling_scale=0.25, field_scale=0.1, key=jax.random.PRNGKey(14)
        )
        assert_model_conforms(rnd_scaled, states[:1])
        _assert_matches_dense(rnd_scaled, states[:2])

    def test_invariants_filter_spec_and_param_count(self, small_models):
        model = small_models['lr_sparse']
        spec = default_filter_spec(model)
        assert spec.U is True
        assert spec.d is True
        assert spec.h is True
        assert spec.sparse.weights is True
        assert spec.sparse.neighbors is False
        assert spec.sparse.mask is False
        assert spec.sparse.rev_slot is False
        assert count_parameters(model) == (
            model.U.size + model.d.size + model.h.size + model.sparse.weights.size
        )

        corrupted = jax.random.normal(
            jax.random.PRNGKey(11), model.sparse.weights.shape
        )
        broken = eqx.tree_at(lambda m: m.sparse.weights, model, corrupted)
        restored = eqx.filter_jit(EnforceInvariants())(broken)
        assert isinstance(restored, LowRankSparseIsing)
        assert restored.sparse is not None
        rev_w = restored.sparse.weights[
            restored.sparse.neighbors, restored.sparse.rev_slot
        ]
        assert jnp.all((~restored.sparse.mask) | (restored.sparse.weights == rev_w))
        assert jnp.all(restored.sparse.weights[~restored.sparse.mask] == 0.0)
        assert_model_conforms(restored, small_models['states'][:1])

        pure = LowRankSparseIsing(U=model.U, d=model.d, h=model.h, sparse=None)
        assert EnforceInvariants()(pure) is pure
        assert count_parameters(pure) == pure.U.size + pure.d.size + pure.h.size

        trainable, static = eqx.partition(model, spec)
        grad = eqx.filter_grad(
            lambda tr: eqx.combine(tr, static).energy(small_models['states'][0])
        )(trainable)
        raw_grad = eqx.tree_at(lambda g: g.sparse.weights, grad, corrupted)
        proj_grad = model.project_gradient(raw_grad)
        assert proj_grad.sparse is not None
        rev_g = proj_grad.sparse.weights[model.sparse.neighbors, model.sparse.rev_slot]
        assert jnp.all((~model.sparse.mask) | (proj_grad.sparse.weights == rev_g))
        assert jnp.all(proj_grad.sparse.weights[~model.sparse.mask] == 0.0)
        assert pure.project_gradient(pure) is pure

    def test_validation_errors(self):
        with pytest.raises(ValueError, match='U and d'):
            LowRankSparseIsing(U=jnp.zeros((6, 2)), d=jnp.zeros((3,)), h=jnp.zeros(6))
        with pytest.raises(ValueError, match='sparse has'):
            small_sparse = SparseCouplings.from_edges(
                4, np.array([[0, 1]], dtype=np.int32)
            )
            LowRankSparseIsing(
                U=jnp.zeros((6, 2)),
                d=jnp.zeros((2,)),
                h=jnp.zeros(6),
                sparse=small_sparse,
            )

        key = jax.random.PRNGKey(0)
        for bad_n in (True, 2.5, 0):
            with pytest.raises(ValueError, match='n_spins'):
                LowRankSparseIsing.zeros(bad_n, 2)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match='n_spins'):
                LowRankSparseIsing.random(bad_n, 2, key=key)  # type: ignore[arg-type]
        for bad_r in (True, 1.5, -1):
            with pytest.raises(ValueError, match='rank'):
                LowRankSparseIsing.zeros(4, bad_r)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match='rank'):
                LowRankSparseIsing.random(4, bad_r, key=key)  # type: ignore[arg-type]
        for bad_scale in (True, -0.1, float('inf'), float('nan')):
            with pytest.raises(ValueError, match='coupling_scale'):
                LowRankSparseIsing.random(4, 2, coupling_scale=bad_scale, key=key)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match='field_scale'):
                LowRankSparseIsing.random(4, 2, field_scale=bad_scale, key=key)  # type: ignore[arg-type]

    def test_sampler_cache_matches_uncached_across_samplers(self, small_models):
        """Cached LowRankSparseIsing matches uncached conditional_logit, chains, PT, and AIS."""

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

        model = small_models['lr_sparse']
        uncached = _UncachedModel(model)
        init_state = small_models['states'][0].astype(jnp.int32)

        # Direct cache protocol across a full sequence of spin flips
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

        # Gibbs and Metropolis chains (return_trajectory=True includes initial and final states)
        k_g = jax.random.PRNGKey(102)
        k_m = jax.random.PRNGKey(202)
        t_c = smp.advance_chain(
            model,
            n_steps=4,
            initial_state=init_state,
            return_trajectory=True,
            key=k_g,
            kernel=smp.GibbsKernel(sweep_units=True),
        )
        t_u = smp.advance_chain(
            uncached,
            n_steps=4,
            initial_state=init_state,
            return_trajectory=True,
            key=k_g,
            kernel=smp.GibbsKernel(sweep_units=True),
        )
        assert t_c.shape == (5, model.n_spins)
        assert jnp.array_equal(t_c, t_u)

        mt_c = smp.advance_chain(
            model,
            n_steps=4,
            initial_state=init_state,
            return_trajectory=True,
            key=k_m,
            kernel=smp.MetropolisKernel(sweep_units=True),
        )
        mt_u = smp.advance_chain(
            uncached,
            n_steps=4,
            initial_state=init_state,
            return_trajectory=True,
            key=k_m,
            kernel=smp.MetropolisKernel(sweep_units=True),
        )
        assert mt_c.shape == (5, model.n_spins)
        assert jnp.array_equal(mt_c, mt_u)

        # Parallel Tempering inherits the cache through Interpolated (AIS tested in nonlinear)
        pt_spec = ParallelTempering(n_betas=4, n_samples=8, burn_in=2)
        pt_c = sample(model, pt_spec, key=jax.random.PRNGKey(301))
        pt_u = sample(uncached, pt_spec, key=jax.random.PRNGKey(301))
        assert jnp.array_equal(pt_c.samples, pt_u.samples)
        assert jnp.allclose(pt_c.delta_energies, pt_u.delta_energies, atol=1e-5)


class TestConvLatticeIsingModel:
    @pytest.mark.parametrize(
        ('periodic', 'h_kind'),
        [(True, 'scalar'), (False, 'len1'), (False, 'per_site')],
    )
    def test_2d_conformance_and_dense_equivalence(self, small_models, periodic, h_kind):
        states = small_models['states']
        if h_kind == 'scalar':
            h = jnp.asarray(0.15, dtype=jnp.float32)
        elif h_kind == 'len1':
            h = jnp.array([0.15], dtype=jnp.float32)
        else:
            h = small_models['h']

        model = LatticeIsing.grid_2d(
            2,
            3,
            radius=2,
            periodic=periodic,
            weights=jnp.array([0.2, -0.15, 0.1, -0.05], dtype=jnp.float32),
            h=h,
        )
        assert model.offsets == ((0, 1), (1, 0), (1, 1), (1, -1))
        if h_kind != 'len1':
            assert_model_conforms(model, states[:2])
        _assert_matches_dense(
            model, states, check_exact=(periodic and h_kind == 'scalar')
        )

    @pytest.mark.parametrize('periodic', [True, False])
    def test_1d_conformance_and_dense_equivalence(self, small_models, periodic):
        states = small_models['states']
        model = LatticeIsing.grid_1d(
            6,
            radius=2,
            periodic=periodic,
            weights=jnp.array([0.3, -0.12], dtype=jnp.float32),
            h=jnp.asarray(-0.1, dtype=jnp.float32),
        )
        assert model.offsets == ((1,), (2,))
        if periodic:
            assert_model_conforms(model, states[:2])
        _assert_matches_dense(model, states, check_exact=(not periodic))

    def test_edge_cases_and_filter_spec(self, small_models):
        tiny_states = _random_states(jax.random.PRNGKey(42), 2, 2)
        tiny = LatticeIsing.grid_1d(
            2, radius=1, periodic=True, weights=0.25, h=jnp.array([0.1, -0.2])
        )
        _assert_matches_dense(tiny, tiny_states)

        no_edges = LatticeIsing(
            grid_shape=(2, 3),
            offsets=(),
            weights=jnp.zeros((0,), dtype=jnp.float32),
            h=jnp.asarray(0.2, dtype=jnp.float32),
            periodic=False,
        )
        _assert_matches_dense(no_edges, small_models['states'])

        uniform = LatticeIsing.grid_2d(
            2, 3, radius=1, weights=0.2, h=jnp.asarray(0.1, dtype=jnp.float32)
        )
        spec_u = default_filter_spec(uniform)
        assert spec_u.weights is True
        assert spec_u.h is True
        assert count_parameters(uniform) == 3

        per_site = LatticeIsing.grid_2d(
            2, 3, radius=1, weights=0.2, h=small_models['h']
        )
        assert count_parameters(per_site) == 8
        assert EnforceInvariants()(per_site) is per_site

    def test_local_field_matches_dense_and_conditional_logits(self, small_models):
        state = small_models['states'][0]
        h_vec = small_models['h']
        models_to_check = [
            LatticeIsing.grid_2d(
                2,
                3,
                radius=2,
                periodic=True,
                weights=jnp.array([0.2, -0.15, 0.1, -0.05], dtype=jnp.float32),
                h=jnp.asarray(0.15, dtype=jnp.float32),
            ),
            LatticeIsing.grid_2d(
                2,
                3,
                radius=2,
                periodic=False,
                weights=jnp.array([0.2, -0.15, 0.1, -0.05], dtype=jnp.float32),
                h=h_vec,
            ),
            LatticeIsing.grid_1d(
                6,
                radius=2,
                periodic=True,
                weights=jnp.array([0.3, -0.12], dtype=jnp.float32),
                h=jnp.array([0.1], dtype=jnp.float32),
            ),
            LatticeIsing.grid_1d(
                6,
                radius=2,
                periodic=False,
                weights=jnp.array([0.3, -0.12], dtype=jnp.float32),
                h=h_vec,
            ),
            LatticeIsing(
                grid_shape=(2, 3),
                offsets=(),
                weights=jnp.zeros((0,), dtype=jnp.float32),
                h=h_vec,
                periodic=False,
            ),
        ]
        idxs = jnp.arange(6)
        for model in models_to_check:
            dense = model.to_dense()
            fields_vmap = eqx.filter_vmap(model.local_field, in_axes=(None, 0))(
                state, idxs
            )
            dense_fields = eqx.filter_vmap(dense.local_field, in_axes=(None, 0))(
                state, idxs
            )
            assert jnp.allclose(fields_vmap, dense_fields, atol=1e-5)
            assert jnp.allclose(
                2.0 * fields_vmap, model.conditional_logits(state), atol=1e-5
            )
            for idx in (0, 3, 5):
                assert jnp.allclose(
                    model.local_field(state, idx),
                    dense.local_field(state, idx),
                    atol=1e-5,
                )

    def test_validation_errors(self):
        with pytest.raises(ValueError, match='zero vector'):
            LatticeIsing(
                grid_shape=(3, 3),
                offsets=((0, 0),),
                weights=jnp.zeros((1,)),
                h=jnp.asarray(0.0),
            )
        with pytest.raises(ValueError, match='duplicates or negates'):
            LatticeIsing(
                grid_shape=(3, 3),
                offsets=((0, 1), (0, -1)),
                weights=jnp.zeros((2,)),
                h=jnp.asarray(0.0),
            )
        with pytest.raises(ValueError, match='wraps to a self-loop'):
            LatticeIsing(
                grid_shape=(1, 4),
                offsets=((1, 0),),
                weights=jnp.zeros((1,)),
                h=jnp.asarray(0.0),
                periodic=True,
            )


class TestEndToEndCompatibility:
    def test_sparse_gibbs_and_pl_solvers(self, small_models):
        model = small_models['sparse']
        samples = small_models['samples']
        k_gibbs, k_lbfgs, k_fista = jax.random.split(jax.random.PRNGKey(123), 3)

        drawn = sample(
            model,
            Gibbs(n_samples=32, burn_in=20, thinning=4, n_chains=2, sweep_units=False),
            key=k_gibbs,
        )
        assert drawn.shape == (32, 6)
        assert jnp.all((drawn == -1) | (drawn == 1))

        lbfgs_res = jxs.fit(
            samples,
            Pseudolikelihood(
                solver=LBFGS(max_steps=15),
            ),
            init_model=model,
            key=k_lbfgs,
        )
        assert isinstance(lbfgs_res.model, SparseIsing)
        assert lbfgs_res.history is not None
        assert jnp.all(jnp.isfinite(lbfgs_res.history))
        assert float(lbfgs_res.history[-1]) <= float(lbfgs_res.history[0]) + 1e-4
        assert_model_conforms(lbfgs_res.model, small_models['states'][:1])

        fista_res = jxs.fit(
            samples,
            Pseudolikelihood(
                solver=FISTA(max_steps=20),
                penalty=Penalty(l1=0.01),
            ),
            init_model=model,
            key=k_fista,
        )
        assert isinstance(fista_res.model, SparseIsing)
        assert fista_res.history is not None
        assert jnp.all(jnp.isfinite(fista_res.history))
        assert float(fista_res.history[-1]) <= float(fista_res.history[0]) + 1e-4
        assert_model_conforms(fista_res.model, small_models['states'][:1])

    def test_conv_nce(self, small_models):
        model = small_models['conv']
        samples = small_models['samples']

        nce_res = jxs.fit(
            samples,
            NCE(
                solver=Optax.adam(5e-2, max_steps=10),
                nu=2.0,
            ),
            init_model=model,
            key=jax.random.PRNGKey(234),
        )
        assert nce_res.history is not None
        assert jnp.all(jnp.isfinite(nce_res.history))
        assert jnp.isfinite(nce_res.log_z)
        assert_model_conforms(nce_res.model, small_models['states'][:1])

    def test_low_rank_sparse_ais(self, small_models):
        model = small_models['lr_sparse']
        exact_lz = log_partition(model).log_z
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            ais_res = log_partition(
                model,
                AIS(n_betas=2, n_chains=16, n_sweeps_per_beta=1, sweep_units=False),
                key=jax.random.PRNGKey(345),
            )
        assert jnp.isfinite(ais_res.log_z)
        assert jnp.abs(ais_res.log_z - exact_lz) < 1.5


class TestLargeNSmoke:
    def test_large_n_models_run_without_dense_allocation(self):
        key = jax.random.PRNGKey(77)
        k_s1, k_s2, k_u, k_h, k_w = jax.random.split(key, 5)

        # 1. SparseIsing on N=200 (10x20 2D grid, never allocates 200x200)
        n_sparse = 200
        edges = _grid_2d_edges(10, 20)
        edge_w = 0.1 * np.asarray(
            jax.random.normal(k_w, (edges.shape[0],)), dtype=np.float32
        )
        h_big = 0.05 * jax.random.normal(k_h, (n_sparse,))
        sparse_big = SparseIsing.from_edges(n_sparse, edges, edge_w, h=h_big)
        state_big = _random_states(k_s1, 1, n_sparse)[0]

        idx_mid = jnp.asarray(100)
        e_sparse = sparse_big.energy(state_big)
        l_sparse = sparse_big.conditional_logits(state_big)
        li_sparse = sparse_big.conditional_logit(state_big, idx_mid)
        assert jnp.isfinite(e_sparse)
        assert l_sparse.shape == (n_sparse,)
        assert jnp.allclose(l_sparse[100], li_sparse, atol=1e-5)

        # 2. LowRankSparseIsing on N=200, R=8 with sparse residual
        U_big = 0.05 * jax.random.normal(k_u, (n_sparse, 8))
        d_big = jnp.array(
            [0.3, -0.2, 0.15, -0.1, 0.25, -0.15, 0.1, -0.05], dtype=jnp.float32
        )
        couplings_big = SparseCouplings(
            neighbors=sparse_big.neighbors,
            weights=sparse_big.weights,
            mask=sparse_big.mask,
            rev_slot=sparse_big.rev_slot,
        )
        lr_big = LowRankSparseIsing(U=U_big, d=d_big, h=h_big, sparse=couplings_big)
        e_lr = lr_big.energy(state_big)
        l_lr = lr_big.conditional_logits(state_big)
        li_lr = lr_big.conditional_logit(state_big, idx_mid)
        assert jnp.isfinite(e_lr)
        assert l_lr.shape == (n_sparse,)
        assert jnp.allclose(l_lr[100], li_lr, atol=1e-4)

        # 3. LatticeIsing on 16x16 = 256 (periodic)
        state_256 = _random_states(k_s2, 1, 256)[0]
        conv_big = LatticeIsing.grid_2d(
            16,
            16,
            radius=2,
            periodic=True,
            weights=jnp.array([0.2, 0.15, -0.05, 0.05], dtype=jnp.float32),
            h=jnp.asarray(0.05, dtype=jnp.float32),
        )
        idx_conv = jnp.asarray(135)
        e_conv = conv_big.energy(state_256)
        l_conv = conv_big.conditional_logits(state_256)
        li_conv = conv_big.conditional_logit(state_256, idx_conv)
        assert jnp.isfinite(e_conv)
        assert l_conv.shape == (256,)
        assert jnp.allclose(l_conv[135], li_conv, atol=1e-5)


def test_sparse_from_edges_no_float64_warning_and_int8_sentinel():
    """from_edges avoids float64->float32 warning under x64=False and int8 sentinel does not overflow."""
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', False)
    try:
        edges = np.array([[0, 1], [1, 2]], dtype=np.int32)
        weights_f64 = np.array([0.25, -0.5], dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            sc = SparseCouplings.from_edges(3, edges, weights_f64)
            sm = SparseIsing.from_edges(3, edges, weights_f64)
        assert not [w for w in caught if issubclass(w.category, UserWarning)]
        assert sc.weights.dtype == jnp.float32
        assert sm.weights.dtype == jnp.float32
    finally:
        jax.config.update('jax_enable_x64', prev_x64)

    # n_spins=128 with int8 neighbors must not overflow sentinel=n_spins during duplicate validation
    n_spins = 128
    # Simple edge (0, 1) padded to max_deg=2 with int8 neighbors (all indices in [0, 127])
    neighbors = np.zeros((n_spins, 2), dtype=np.int8)
    mask = np.zeros((n_spins, 2), dtype=bool)
    rev_slot = np.zeros((n_spins, 2), dtype=np.int8)
    weights = np.zeros((n_spins, 2), dtype=np.float32)
    neighbors[0, 0], mask[0, 0], rev_slot[0, 0], weights[0, 0] = 1, True, 0, 0.5
    neighbors[1, 0], mask[1, 0], rev_slot[1, 0], weights[1, 0] = 0, True, 0, 0.5
    sc128 = SparseCouplings(
        neighbors=jnp.asarray(neighbors),
        weights=jnp.asarray(weights),
        mask=jnp.asarray(mask),
        rev_slot=jnp.asarray(rev_slot),
    )
    assert sc128.n_spins == 128


def test_conv_lattice_grid_constructors_respect_dtype():
    """LatticeIsing.grid_1d and grid_2d honor jax_enable_x64 and explicit dtype."""
    prev_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update('jax_enable_x64', True)
        m1_auto = LatticeIsing.grid_1d(4)
        m2_auto = LatticeIsing.grid_2d(3, 3, weights=0.2, h=0.1)
        assert m1_auto.weights.dtype == jnp.float64
        assert m1_auto.h.dtype == jnp.float64
        assert m2_auto.weights.dtype == jnp.float64
        assert m2_auto.h.dtype == jnp.float64

        m1 = LatticeIsing.grid_1d(4, dtype=jnp.float64)
        m2 = LatticeIsing.grid_2d(3, 3, weights=0.2, h=0.1, dtype=jnp.float64)
        assert m1.weights.dtype == jnp.float64
        assert m1.h.dtype == jnp.float64
        assert m2.weights.dtype == jnp.float64
        assert m2.h.dtype == jnp.float64

        m2_f32 = LatticeIsing.grid_2d(3, 3, weights=0.2, h=0.1, dtype=jnp.float32)
        assert m2_f32.weights.dtype == jnp.float32
        assert m2_f32.h.dtype == jnp.float32

        jax.config.update('jax_enable_x64', False)
        m1_f32 = LatticeIsing.grid_1d(4)
        assert m1_f32.weights.dtype == jnp.float32
        assert m1_f32.h.dtype == jnp.float32
    finally:
        jax.config.update('jax_enable_x64', prev_x64)


def test_sparse_and_low_rank_x64_dtype_preservation_and_precedence():
    """SparseIsing and LowRankSparseIsing honor x64 defaults, float64 weights, and explicit dtype."""
    prev_x64 = jax.config.jax_enable_x64
    edges = np.array([[0, 1], [1, 2]], dtype=np.int32)
    mask = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    w_edge_f64 = np.array([0.25, -0.5], dtype=np.float64)
    w_edge_f32 = w_edge_f64.astype(np.float32)
    h_f32 = jnp.array([0.1, -0.2, 0.3], dtype=jnp.float32)
    key = jax.random.PRNGKey(21)
    try:
        jax.config.update('jax_enable_x64', True)

        # SparseIsing.from_edges preserves float64 weights when dtype=None
        e_auto = SparseIsing.from_edges(3, edges, w_edge_f64)
        assert e_auto.weights.dtype == jnp.float64
        assert e_auto.h.dtype == jnp.float64
        e_mixed = SparseIsing.from_edges(3, edges, w_edge_f64, h=h_f32)
        assert e_mixed.weights.dtype == jnp.float64
        assert e_mixed.h.dtype == jnp.float32

        # Explicit dtype=jnp.float64 overrides float32 h (with and without weights)
        e_explicit = SparseIsing.from_edges(
            3, edges, w_edge_f32, h=h_f32, dtype=jnp.float64
        )
        assert e_explicit.weights.dtype == jnp.float64
        assert e_explicit.h.dtype == jnp.float64
        e_zero_explicit = SparseIsing.from_edges(3, edges, h=h_f32, dtype=jnp.float64)
        assert e_zero_explicit.weights.dtype == jnp.float64
        assert e_zero_explicit.h.dtype == jnp.float64

        # SparseIsing.from_adjacency_mask preserves float64 weights and honors explicit dtype
        J_f64 = jnp.array(
            [[0.0, 0.25, 0.0], [0.25, 0.0, -0.5], [0.0, -0.5, 0.0]],
            dtype=jnp.float64,
        )
        m_auto = SparseIsing.from_adjacency_mask(mask, J_f64)
        assert m_auto.weights.dtype == jnp.float64
        assert m_auto.h.dtype == jnp.float64
        m_mixed = SparseIsing.from_adjacency_mask(mask, J_f64, h=h_f32)
        assert m_mixed.weights.dtype == jnp.float64
        assert m_mixed.h.dtype == jnp.float32
        m_slot_mixed = SparseIsing.from_adjacency_mask(mask, m_auto.weights, h=h_f32)
        assert m_slot_mixed.weights.dtype == jnp.float64
        m_explicit = SparseIsing.from_adjacency_mask(
            mask, J_f64.astype(jnp.float32), h=h_f32, dtype=jnp.float64
        )
        assert m_explicit.weights.dtype == jnp.float64
        assert m_explicit.h.dtype == jnp.float64
        m_zero_explicit = SparseIsing.from_adjacency_mask(
            mask, h=h_f32, dtype=jnp.float64
        )
        assert m_zero_explicit.weights.dtype == jnp.float64
        assert m_zero_explicit.h.dtype == jnp.float64

        # LowRankSparseIsing.random / zeros honor x64 when dtype=None
        lr_auto = LowRankSparseIsing.random(4, 2, coupling_scale=0.2, key=key)
        assert lr_auto.U.dtype == jnp.float64
        assert lr_auto.d.dtype == jnp.float64
        assert lr_auto.h.dtype == jnp.float64
        lr_z64 = LowRankSparseIsing.zeros(4, 2)
        assert lr_z64.U.dtype == jnp.float64
        assert lr_z64.d.dtype == jnp.float64
        assert lr_z64.h.dtype == jnp.float64
        lr_f32 = LowRankSparseIsing.random(
            4, 2, coupling_scale=0.2, dtype=jnp.float32, key=key
        )
        assert lr_f32.U.dtype == jnp.float32
        assert lr_f32.d.dtype == jnp.float32
        assert lr_f32.h.dtype == jnp.float32

        jax.config.update('jax_enable_x64', False)
        lr_default32 = LowRankSparseIsing.random(4, 2, coupling_scale=0.2, key=key)
        assert lr_default32.U.dtype == jnp.float32
        assert lr_default32.d.dtype == jnp.float32
        assert lr_default32.h.dtype == jnp.float32
    finally:
        jax.config.update('jax_enable_x64', prev_x64)
