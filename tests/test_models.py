"""Tests for spin models."""

import jax
import jax.numpy as jnp
import pytest

from jax_spin.models import IsingModel, Model


class TestIsingModel:
    """Test suite for IsingModel class."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple 2-spin Ising model for testing."""
        J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        h = jnp.array([0.5, -0.5])
        return IsingModel(J=J, h=h)

    @pytest.fixture
    def asymmetric_model(self):
        """Create an asymmetric coupling model."""
        J = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        h = jnp.array([0.0, 0.0])
        return IsingModel(J=J, h=h)

    def test_model_creation(self, simple_model):
        """Test model instantiation and basic properties."""
        assert isinstance(simple_model, IsingModel)
        assert isinstance(simple_model, Model)
        assert simple_model.n_spins == 2
        assert simple_model.J.shape == (2, 2)
        assert simple_model.h.shape == (2,)

    def test_invalid_j_shape(self):
        """Test that non-square J raises error."""
        J = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # 2x3, not square
        h = jnp.array([0.0, 0.0])
        with pytest.raises(ValueError, match="J must be a square matrix"):
            IsingModel(J=J, h=h)

    def test_invalid_h_shape(self):
        """Test that wrong h shape raises error."""
        J = jnp.eye(3)
        h = jnp.array([0.0, 0.0])  # Length 2, should be 3
        with pytest.raises(ValueError, match="J and h dimensions incompatible"):
            IsingModel(J=J, h=h)

    def test_invalid_h_dimension(self):
        """Test that 2D h raises error."""
        J = jnp.eye(3)
        h = jnp.ones((3, 1))  # Should be 1D
        with pytest.raises(ValueError, match="h must be a 1D array"):
            IsingModel(J=J, h=h)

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
        model = IsingModel(J=J, h=h)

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

    def test_gauge_symmetric(self, asymmetric_model):
        """Test symmetric gauge transformation."""
        model_sym = asymmetric_model.gauge_transform("symmetric")

        # Should be symmetric
        assert jnp.allclose(model_sym.J, model_sym.J.T)

        # Expected: (J + J.T) / 2
        expected_J = jnp.array([[1.0, 2.5], [2.5, 4.0]])
        assert jnp.allclose(model_sym.J, expected_J)

        # h should be unchanged
        assert jnp.allclose(model_sym.h, asymmetric_model.h)

    def test_gauge_diagonal_zero(self, asymmetric_model):
        """Test diagonal zero gauge transformation."""
        model_dz = asymmetric_model.gauge_transform("diagonal_zero")

        # Diagonal should be zero
        assert jnp.allclose(jnp.diag(model_dz.J), 0.0)

        # Off-diagonal should be unchanged
        assert jnp.isclose(model_dz.J[0, 1], 2.0)
        assert jnp.isclose(model_dz.J[1, 0], 3.0)

    def test_gauge_row_normalize(self):
        """Test row normalization gauge."""
        J = jnp.array([[3.0, 4.0], [0.0, 0.0]])
        h = jnp.array([0.0, 0.0])
        model = IsingModel(J=J, h=h)

        model_norm = model.gauge_transform("row_normalize")

        # Each row should have unit L2 norm
        row_norms = jnp.linalg.norm(model_norm.J, axis=1)
        assert jnp.allclose(row_norms[0], 1.0)  # First row: [3,4] -> [0.6, 0.8]

    def test_gauge_standard(self, asymmetric_model):
        """Test standard gauge (symmetric + diagonal zero)."""
        model_std = asymmetric_model.gauge_transform("standard")

        # Should be symmetric
        assert jnp.allclose(model_std.J, model_std.J.T)

        # Should have zero diagonal
        assert jnp.allclose(jnp.diag(model_std.J), 0.0)

        # Expected: ((J + J.T) / 2) with diagonal zeroed
        expected_J = jnp.array([[0.0, 2.5], [2.5, 0.0]])
        assert jnp.allclose(model_std.J, expected_J)

    def test_gauge_unknown_type(self, simple_model):
        """Test that unknown gauge type raises error."""
        with pytest.raises(ValueError, match="Unknown gauge type"):
            simple_model.gauge_transform("invalid_gauge")

    def test_serialization(self, simple_model):
        """Test model serialization and deserialization."""
        # Serialize
        params = simple_model.to_dict()

        assert "J" in params
        assert "h" in params
        assert jnp.allclose(params["J"], simple_model.J)
        assert jnp.allclose(params["h"], simple_model.h)

        # Deserialize
        model_reloaded = IsingModel.from_dict(params)

        assert jnp.allclose(model_reloaded.J, simple_model.J)
        assert jnp.allclose(model_reloaded.h, simple_model.h)
        assert model_reloaded.n_spins == simple_model.n_spins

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
        assert "IsingModel" in repr_str
        assert "n_spins=2" in repr_str
        assert "J_shape=(2, 2)" in repr_str
        assert "h_shape=(2,)" in repr_str

    def test_large_model(self):
        """Test model with larger number of spins."""
        n = 100
        J = jnp.eye(n)  # Identity matrix
        h = jnp.ones(n)
        model = IsingModel(J=J, h=h)

        assert model.n_spins == n

        state = jnp.ones(n)
        energy = model.energy(state)

        # E = -0.5 * (1*1 + ... + 1*1) - (1 + ... + 1)
        #   = -0.5 * n - n = -1.5 * n
        assert jnp.isclose(energy, -1.5 * n)

    def test_zero_field_model(self):
        """Test model with zero external field."""
        J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        h = jnp.zeros(2)
        model = IsingModel(J=J, h=h)

        state = jnp.array([1, 1])
        energy = model.energy(state)

        # With h=0, energy should only depend on J
        # interact = -2 (from J[0,1] + J[1,0])
        # E = -0.5 * (-2) = 1
        assert jnp.isclose(energy, 1.0)

    def test_gradient_through_model(self, simple_model):
        """Test that we can compute gradients through model operations."""

        def loss_fn(params):
            model = IsingModel(J=params["J"], h=params["h"])
            state = jnp.array([1.0, -1.0])
            return model.energy(state) ** 2

        params = {"J": simple_model.J, "h": simple_model.h}
        grad = jax.grad(loss_fn)(params)

        assert "J" in grad
        assert "h" in grad
        assert grad["J"].shape == simple_model.J.shape
        assert grad["h"].shape == simple_model.h.shape
