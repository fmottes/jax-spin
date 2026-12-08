"""Tests for spin models."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin.models import (
    EnergyModel,
    Ising,
    KineticIsing,
    SparseCouplings,
    SparseIsing,
)


class TestIsingModel:
    """Test suite for Ising class."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple 2-spin Ising model for testing."""
        J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        h = jnp.array([0.5, -0.5])
        return Ising(J=J, h=h)

    def test_model_creation(self, simple_model):
        """Test model instantiation and basic properties."""
        assert isinstance(simple_model, Ising)
        assert isinstance(simple_model, EnergyModel)
        assert simple_model.n_spins == 2
        assert simple_model.J.shape == (2, 2)
        assert simple_model.h.shape == (2,)

    def test_invalid_j_shape(self):
        """Test that non-square J raises error."""
        J = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # 2x3, not square
        h = jnp.array([0.0, 0.0])
        with pytest.raises(ValueError, match='J must be a square matrix'):
            Ising(J=J, h=h)

    def test_invalid_h_shape(self):
        """Test that wrong h shape raises error."""
        J = jnp.eye(3)
        h = jnp.array([0.0, 0.0])  # Length 2, should be 3
        with pytest.raises(ValueError, match='J and h dimensions incompatible'):
            Ising(J=J, h=h)

    def test_invalid_h_dimension(self):
        """Test that 2D h raises error."""
        J = jnp.eye(3)
        h = jnp.ones((3, 1))  # Should be 1D
        with pytest.raises(ValueError, match='h must be a 1D array'):
            Ising(J=J, h=h)

    def test_energy_computation(self, simple_model):
        """Test energy calculation for known states."""
        # State: [+1, -1]
        state = jnp.array([1, -1])

        # Manual calculation:
        # interact = sum_ij J[i,j] * s[i] * s[j]
        #          = J[0,0]*1*1 + J[0,1]*1*(-1) + J[1,0]*(-1)*1 + J[1,1]*(-1)*(-1)
        #          = 0 + (-1)*1*(-1) + (-1)*(-1)*1 + 0
        #          = 1 + 1 = 2
        # field = h[0]*state[0] + h[1]*state[1] = 0.5*1 + (-0.5)*(-1) = 0.5 + 0.5 = 1.0
        # E = -0.5 * 2 - 1.0 = -2.0
        expected_energy = -2.0
        assert jnp.isclose(simple_model.energy(state), expected_energy)

    def test_energy_aligned_spins(self):
        """Test energy for aligned spins in ferromagnetic model."""
        # Ferromagnetic (negative J favors alignment)
        J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        h = jnp.zeros(2)
        model = Ising(J=J, h=h)

        state_aligned = jnp.array([1, 1])
        state_anti = jnp.array([1, -1])

        # Aligned should have lower energy (more favorable)
        E_aligned = model.energy(state_aligned)
        E_anti = model.energy(state_anti)

        # interact_aligned = 0 + (-1)*1*1 + (-1)*1*1 + 0 = -2
        # E_aligned = -0.5 * (-2) = 1
        # interact_anti = 0 + (-1)*1*(-1) + (-1)*(-1)*1 + 0 = 1 + 1 = 2
        # E_anti = -0.5 * 2 = -1
        assert jnp.isclose(E_aligned, 1.0)
        assert jnp.isclose(E_anti, -1.0)
        assert E_anti < E_aligned  # Anti-aligned is more favorable (lower energy)

    def test_local_field_computation(self, simple_model):
        """Test local field calculation."""
        state = jnp.array([1, -1])

        # local_field[0] = h[0] + J[0,0]*state[0] + J[0,1]*state[1]
        #                = 0.5 + 0*1 + (-1)*(-1) = 1.5
        assert jnp.isclose(simple_model.local_field(state, 0), 1.5)

        # local_field[1] = h[1] + J[1,0]*state[0] + J[1,1]*state[1]
        #                = -0.5 + (-1)*1 + 0*(-1) = -1.5
        assert jnp.isclose(simple_model.local_field(state, 1), -1.5)

    def test_coupling_invariants(self):
        """Concrete Ising couplings must be symmetric with zero diagonal."""
        h = jnp.zeros(2)
        with pytest.raises(ValueError, match='symmetric'):
            Ising(J=jnp.array([[0.0, 2.0], [3.0, 0.0]]), h=h)
        with pytest.raises(ValueError, match='zero diagonal'):
            Ising(J=jnp.array([[1.0, 2.0], [2.0, 0.0]]), h=h)

    def test_from_asymmetric_and_instance_symmetrize(self):
        """Raw matrices can be canonicalized via from_asymmetric and symmetrize()."""
        J = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        h = jnp.array([0.2, -0.1])
        model = Ising.from_asymmetric(J, h)
        assert jnp.allclose(model.J, jnp.array([[0.0, 2.5], [2.5, 0.0]]))
        assert jnp.array_equal(model.h, h)
        with pytest.raises(ValueError, match='square'):
            Ising.from_asymmetric(jnp.zeros((2, 3)), h)

        import equinox as eqx

        corrupted = eqx.tree_at(lambda m: m.J, model, J)
        restored = corrupted.symmetrize()
        assert jnp.allclose(restored.J, jnp.array([[0.0, 2.5], [2.5, 0.0]]))
        assert jnp.array_equal(corrupted.project_invariants().J, restored.J)

    def test_zeros_and_random_constructors(self):
        """Test Ising.zeros and Ising.random convenience constructors."""
        expected_dtype = jnp.zeros(()).dtype
        z = Ising.zeros(4)
        assert z.n_spins == 4
        assert z.J.dtype == expected_dtype
        assert z.h.dtype == expected_dtype
        assert jnp.array_equal(z.J, jnp.zeros((4, 4)))
        assert jnp.array_equal(z.h, jnp.zeros(4))
        with pytest.raises(ValueError, match='positive integer'):
            Ising.zeros(0)

        r = Ising.random(6, key=jax.random.PRNGKey(0))
        assert r.n_spins == 6
        assert jnp.array_equal(r.J, r.J.T)
        assert jnp.all(jnp.diag(r.J) == 0)
        assert r.J.dtype == expected_dtype
        assert r.h.dtype == expected_dtype

        # Explicit dtype overrides default and dtype=None honors jax_enable_x64
        previous = jax.config.jax_enable_x64
        jax.config.update('jax_enable_x64', True)
        try:
            z64 = Ising.zeros(3)
            r64 = Ising.random(3, key=jax.random.PRNGKey(2))
            z32 = Ising.zeros(3, dtype=jnp.float32)
            r32 = Ising.random(3, dtype=jnp.float32, key=jax.random.PRNGKey(2))
            assert z64.J.dtype == jnp.float64 and z64.h.dtype == jnp.float64
            assert r64.J.dtype == jnp.float64 and r64.h.dtype == jnp.float64
            assert z32.J.dtype == jnp.float32 and z32.h.dtype == jnp.float32
            assert r32.J.dtype == jnp.float32 and r32.h.dtype == jnp.float32
        finally:
            jax.config.update('jax_enable_x64', previous)

        r_zero_scale = Ising.random(
            3, coupling_scale=0.0, field_scale=0.0, key=jax.random.PRNGKey(1)
        )
        assert jnp.array_equal(r_zero_scale.J, jnp.zeros((3, 3)))
        assert jnp.array_equal(r_zero_scale.h, jnp.zeros(3))

        with pytest.raises(ValueError, match='positive integer'):
            Ising.random(0, key=jax.random.PRNGKey(0))
        with pytest.raises(ValueError, match='coupling_scale'):
            Ising.random(3, coupling_scale=-0.1, key=jax.random.PRNGKey(0))

    def test_asarray_init_and_project_gradient(self):
        """Plain lists/NumPy arrays are accepted and project_gradient symmetrizes + zeros diag."""
        import equinox as eqx

        model = Ising([[0.0, 0.5], [0.5, 0.0]], [0.1, -0.2])
        assert isinstance(model.J, jax.Array)
        assert isinstance(model.h, jax.Array)

        raw_grad = eqx.tree_at(
            lambda m: m.J, model, jnp.array([[3.0, 1.0], [5.0, -2.0]])
        )
        proj_grad = model.project_gradient(raw_grad)
        assert jnp.allclose(proj_grad.J, jnp.array([[0.0, 3.0], [3.0, 0.0]]))

        none_j_grad = eqx.tree_at(lambda m: m.J, model, None)
        assert model.project_gradient(none_j_grad).J is None

    def test_kinetic_nll_and_factories(self):
        """KineticIsing evaluates likelihood via the public transition scoring functions and provides zeros/random."""
        J = jnp.array([[0.2, -0.4], [0.5, 0.1]])
        h = jnp.array([0.1, -0.2])
        model = KineticIsing(J, h)
        assert not hasattr(model, 'trajectory_nll')
        assert not hasattr(model, 'nll')
        assert not hasattr(model, 'nll_transitions')
        assert not hasattr(model, 'sample_trajectory')
        assert not hasattr(model, '_advance')

        traj = jnp.array([[1.0, -1.0], [-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        nll_traj = jxs.transition_nll(traj, model)
        nll_pairs = jxs.transition_nll(traj[:-1], model, next_states=traj[1:])
        assert jnp.allclose(nll_traj, nll_pairs, atol=1e-6)
        assert jnp.allclose(
            jxs.log_transition_prob(traj, model),
            jxs.log_transition_prob(traj[:-1], model, next_states=traj[1:]),
            atol=1e-6,
        )

        batched = jnp.stack([traj, -traj], axis=0)
        expected_batch = 0.5 * (
            jxs.transition_nll(traj, model) + jxs.transition_nll(-traj, model)
        )
        assert jnp.allclose(
            jxs.transition_nll(batched, model), expected_batch, atol=1e-6
        )

        with pytest.raises(ValueError, match='binary spins'):
            jxs.transition_nll(jnp.array([[0.5, 1.0], [1.0, -1.0]]), model)
        with pytest.raises(ValueError, match='binary spins'):
            jxs.transition_nll(
                jnp.array([[0.5, 1.0]]),
                model,
                next_states=jnp.array([[1.0, -1.0]]),
            )

        z = KineticIsing.zeros(4)
        assert z.n_spins == 4
        assert jnp.all(z.J == 0.0) and jnp.all(z.h == 0.0)
        r = KineticIsing.random(4, key=jax.random.PRNGKey(0))
        assert r.n_spins == 4
        assert not jnp.allclose(r.J, r.J.T)
        assert r.unpenalized_fields == ('h',)

    def test_neg_log_pseudolikelihood(self, simple_model):
        """Test pseudolikelihood computation."""
        state = jnp.array([1, -1])
        nlpl = simple_model.neg_log_pseudolikelihood(state)

        # Should be non-negative
        assert nlpl >= 0

        # Manual calculation for verification
        # local_field[0] = h[0] + J[0,:] @ state = 0.5 + [0, -1] @ [1, -1] = 1.5
        # local_field[1] = h[1] + J[1,:] @ state = -0.5 + [-1, 0] @ [1, -1] = -1.5
        # log P(s[0]=1 | s[1]=-1) = log sigmoid(2*1*1.5) = log sigmoid(3)
        # log P(s[1]=-1 | s[0]=1) = log sigmoid(2*(-1)*(-1.5)) = log sigmoid(3)
        expected_nlpl = -2 * jax.nn.log_sigmoid(3.0)
        assert jnp.isclose(nlpl, expected_nlpl, rtol=1e-5)

    def test_jit_compatibility(self, simple_model):
        """Test that model methods are JIT-compatible."""

        @jax.jit
        def compute_energy(model, state):
            return model.energy(state)

        @jax.jit
        def compute_local_field(model, state, idx):
            return model.local_field(state, idx)

        state = jnp.array([1, -1])

        # Should not raise errors
        energy = compute_energy(simple_model, state)
        field = compute_local_field(simple_model, state, 0)

        assert isinstance(energy, jax.Array)
        assert isinstance(field, jax.Array)

    def test_vmap_compatibility(self, simple_model):
        """Test that model works with vmap for batch processing."""
        states = jnp.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])

        # Vectorize energy computation
        energies = jax.vmap(simple_model.energy)(states)

        assert energies.shape == (4,)
        assert jnp.all(jnp.isfinite(energies))

    def test_repr(self, simple_model):
        """Test string representation."""
        repr_str = repr(simple_model)
        assert 'Ising' in repr_str
        assert 'n_spins=2' in repr_str
        assert 'J_shape=(2, 2)' in repr_str
        assert 'h_shape=(2,)' in repr_str

    def test_large_model(self):
        """Test model with larger number of spins."""
        n = 100
        J = jnp.zeros((n, n))
        h = jnp.ones(n)
        model = Ising(J=J, h=h)

        assert model.n_spins == n

        state = jnp.ones(n)
        energy = model.energy(state)

        assert jnp.isclose(energy, -n)

    def test_zero_field_model(self):
        """Test model with zero external field."""
        J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        h = jnp.zeros(2)
        model = Ising(J=J, h=h)

        state = jnp.array([1, 1])
        energy = model.energy(state)

        # With h=0, energy should only depend on J
        # interact = -2 (from J[0,1] + J[1,0])
        # E = -0.5 * (-2) = 1
        assert jnp.isclose(energy, 1.0)

    def test_gradient_through_model(self, simple_model):
        """Test that we can compute gradients through model operations."""

        def loss_fn(params):
            model = Ising(J=params['J'], h=params['h'])
            state = jnp.array([1.0, -1.0])
            return model.energy(state) ** 2

        params = {'J': simple_model.J, 'h': simple_model.h}
        grad = jax.grad(loss_fn)(params)

        assert 'J' in grad
        assert 'h' in grad
        assert grad['J'].shape == simple_model.J.shape
        assert grad['h'].shape == simple_model.h.shape


class TestEnergyDiff:
    """Test suite for `EnergyModel.energy_diff` (single-flip energy difference)."""

    @staticmethod
    def _random_ising_model(key, n=8):
        """Random symmetric, zero-diagonal Ising model."""
        key_J, key_h = jax.random.split(key)
        A = jax.random.normal(key_J, (n, n))
        J = (A + A.T) / 2
        J = J.at[jnp.diag_indices(n)].set(0.0)
        h = 0.5 * jax.random.normal(key_h, (n,))
        return Ising(J=J, h=h)

    @staticmethod
    def _random_state(key, n=8):
        """Random +-1 spin configuration."""
        return 2 * jax.random.bernoulli(key, p=0.5, shape=(n,)).astype(jnp.float32) - 1

    @staticmethod
    def _assert_energy_diff_matches_brute_force(model, state_key, n=8):
        states = jax.vmap(lambda sk: TestEnergyDiff._random_state(sk, n))(
            jax.random.split(state_key, 5)
        )
        idxs = jnp.arange(n)

        def brute_diff(state, i):
            flipped = state.at[i].set(-state[i])
            return model.energy(flipped) - model.energy(state)

        expected = jax.vmap(lambda s: jax.vmap(lambda i: brute_diff(s, i))(idxs))(
            states
        )
        actual = jax.vmap(lambda s: jax.vmap(lambda i: model.energy_diff(s, i))(idxs))(
            states
        )
        assert jnp.allclose(actual, expected, atol=1e-4)

    def test_energy_diff_matches_brute_force(self):
        """energy_diff should match the brute-force energy difference for Ising."""
        n = 6
        model_key, state_key = jax.random.split(jax.random.PRNGKey(0))
        model = self._random_ising_model(model_key, n)
        self._assert_energy_diff_matches_brute_force(model, state_key, n)

    def test_energy_diff_abc_default_matches_brute_force(self):
        """The EnergyModel ABC's default energy_diff should also satisfy the brute-force identity."""

        class _WrapperModel(EnergyModel):
            """Minimal EnergyModel subclass that does not override `energy_diff`."""

            inner: Ising

            def energy(self, state: jnp.ndarray) -> float:
                return self.inner.energy(state)

            def local_field(self, state: jnp.ndarray, idx: int) -> float:
                return self.inner.local_field(state, idx)

            @property
            def n_spins(self) -> int:
                return self.inner.n_spins

        n = 6
        model_key, state_key = jax.random.split(jax.random.PRNGKey(1))
        model = _WrapperModel(inner=self._random_ising_model(model_key, n))
        self._assert_energy_diff_matches_brute_force(model, state_key, n)

    def test_energy_diff_jit_compatibility(self):
        """Test that energy_diff is JIT-compatible and matches the eager result."""
        n = 6
        model_key, state_key = jax.random.split(jax.random.PRNGKey(2))
        model = self._random_ising_model(model_key, n)
        state = self._random_state(state_key, n)

        jitted_energy_diff = jax.jit(
            lambda model, state, idx: model.energy_diff(state, idx)
        )

        for idx in range(n):
            eager = model.energy_diff(state, idx)
            jitted = jitted_energy_diff(model, state, jnp.asarray(idx))
            assert jnp.isclose(jitted, eager, atol=1e-5)


def test_ising_rejects_zero_spins_and_kinetic_key_is_last():
    """Ising rejects n_spins=0 and kinetic step/evolve APIs put key last."""
    import inspect

    with pytest.raises(ValueError, match='positive'):
        Ising(J=jnp.zeros((0, 0)), h=jnp.zeros((0,)))

    step_params = list(inspect.signature(KineticIsing.step).parameters.values())
    step_kw_only = [
        p.name for p in step_params if p.kind is inspect.Parameter.KEYWORD_ONLY
    ]
    assert step_kw_only == ['temperature', 'clamp_spins', 'key']

    evolve_params = list(inspect.signature(jxs.evolve).parameters.values())
    evolve_kw_only = [
        p.name for p in evolve_params if p.kind is inspect.Parameter.KEYWORD_ONLY
    ]
    assert evolve_kw_only[-1] == 'key'


class TestSparseConstructionAndValidation:
    """Tests for vectorized sparse neighbor-list construction and host validation."""

    def test_from_edges_isolated_nodes_reversed_edges_and_exact_dense_match(self):
        # Node 2 is isolated; edges are unsorted and include reversed (u > v) pairs
        edges = np.array([[4, 1], [0, 3], [1, 0], [3, 4]], dtype=np.int32)
        weights = np.array([0.5, -0.25, 0.75, 0.1], dtype=np.float32)
        h = jnp.array([0.1, -0.2, 0.3, -0.4, 0.5], dtype=jnp.float32)

        model = SparseIsing.from_edges(5, edges, weights, h=h)
        dense = model.to_dense()

        expected_J = jnp.zeros((5, 5), dtype=jnp.float32)
        for (u, v), w in zip(edges, weights, strict=True):
            expected_J = expected_J.at[u, v].set(w).at[v, u].set(w)

        assert jnp.allclose(dense.J, expected_J, atol=1e-6)
        assert jnp.array_equal(
            model.mask[2], jnp.zeros((model.max_degree,), dtype=bool)
        )
        # Direct construction with SparseCouplings + h also succeeds
        direct = SparseIsing(
            couplings=model.couplings,
            h=model.h,
        )
        assert jnp.array_equal(direct.weights, model.weights)
        assert isinstance(direct.couplings, SparseCouplings)

    def test_from_edges_rejects_duplicates_self_loops_and_oob(self):
        with pytest.raises(ValueError, match='Duplicate undirected edge'):
            SparseIsing.from_edges(3, np.array([[0, 1], [1, 0]], dtype=np.int32))
        with pytest.raises(ValueError, match='Duplicate undirected edge'):
            SparseCouplings.from_edges(3, np.array([[0, 2], [0, 2]], dtype=np.int32))
        with pytest.raises(ValueError, match='self-loops'):
            SparseIsing.from_edges(3, np.array([[1, 1]], dtype=np.int32))
        with pytest.raises(ValueError, match='edge endpoints'):
            SparseIsing.from_edges(3, np.array([[0, 3]], dtype=np.int32))
        with pytest.raises(ValueError, match='h must be a 1D'):
            SparseIsing.from_edges(
                3, np.array([[0, 1]], dtype=np.int32), h=jnp.zeros((3, 1))
            )

    def test_direct_and_mask_validation_catches_invalid_arrays(self):
        # Asymmetric slot weights in from_adjacency_mask
        mask = jnp.array([[False, True], [True, False]])
        asym_slot_w = jnp.array([[0.5], [-0.5]], dtype=jnp.float32)
        with pytest.raises(ValueError, match='symmetric'):
            SparseIsing.from_adjacency_mask(mask, asym_slot_w)

        # Duplicate neighbors in direct construction
        with pytest.raises(ValueError, match='duplicate'):
            SparseCouplings(
                neighbors=jnp.array([[1, 1], [0, 0]], dtype=jnp.int32),
                weights=jnp.array([[0.5, 0.5], [0.5, 0.5]], dtype=jnp.float32),
                mask=jnp.array([[True, True], [True, True]]),
                rev_slot=jnp.array([[0, 1], [0, 1]], dtype=jnp.int32),
            )

        # Self-loop in direct construction
        with pytest.raises(ValueError, match='self-loops'):
            SparseCouplings(
                neighbors=jnp.array([[0], [1]], dtype=jnp.int32),
                weights=jnp.array([[0.5], [0.5]], dtype=jnp.float32),
                mask=jnp.array([[True], [True]]),
                rev_slot=jnp.array([[0], [0]], dtype=jnp.int32),
            )

        # Asymmetric weights in direct construction
        with pytest.raises(ValueError, match='symmetric'):
            SparseCouplings(
                neighbors=jnp.array([[1], [0]], dtype=jnp.int32),
                weights=jnp.array([[0.5], [0.2]], dtype=jnp.float32),
                mask=jnp.array([[True], [True]]),
                rev_slot=jnp.array([[0], [0]], dtype=jnp.int32),
            )
