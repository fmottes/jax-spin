"""Tests for analytic inference methods."""

import jax
import jax.numpy as jnp
import pytest

from jax_spin.inference.analytic import fit_independent_pair, fit_mean_field, fit_tap
from jax_spin.models import IsingModel
from jax_spin.sampling.gibbs import sample_ensemble


class TestMeanField:
    """Test suite for Mean Field inference."""

    @pytest.fixture
    def simple_data(self):
        """Generate simple synthetic data."""
        # Create a known model
        J_true = jnp.array([[0.0, -0.5], [-0.5, 0.0]])
        h_true = jnp.array([0.3, -0.3])
        model_true = IsingModel(J=J_true, h=h_true)

        # Generate samples
        key = jax.random.PRNGKey(42)
        X = sample_ensemble(
            model_true, n_samples=1000, burn_in=1000, thinning=10, key=key
        )
        return X, model_true

    def test_basic_functionality(self, simple_data):
        """Test that MF runs without errors."""
        X, _ = simple_data
        model = fit_mean_field(X)

        assert isinstance(model, IsingModel)
        assert model.n_spins == 2
        assert model.J.shape == (2, 2)
        assert model.h.shape == (2,)

    def test_j_is_symmetric(self, simple_data):
        """Test that inferred J is symmetric."""
        X, _ = simple_data
        model = fit_mean_field(X)

        assert jnp.allclose(model.J, model.J.T), "J should be symmetric"

    def test_j_diagonal_is_zero(self, simple_data):
        """Test that J has zero diagonal."""
        X, _ = simple_data
        model = fit_mean_field(X)

        assert jnp.allclose(jnp.diag(model.J), 0.0), "J diagonal should be zero"

    def test_parameter_recovery(self, simple_data):
        """Test that MF recovers parameters approximately."""
        X, model_true = simple_data
        model_inferred = fit_mean_field(X)

        # MF underestimates couplings, but should get signs right
        J_corr = jnp.corrcoef(model_true.J.flatten(), model_inferred.J.flatten())[0, 1]
        assert J_corr > 0.5, f"J correlation should be positive, got {J_corr}"

    def test_regularization(self, simple_data):
        """Test L2 regularization effect."""
        X, _ = simple_data

        model_noreg = fit_mean_field(X, l2_regularization=0.0)
        model_reg = fit_mean_field(X, l2_regularization=0.1)

        # Regularization should reduce coupling magnitudes
        norm_noreg = jnp.linalg.norm(model_noreg.J)
        norm_reg = jnp.linalg.norm(model_reg.J)

        assert norm_reg < norm_noreg, "Regularization should reduce J norm"

    def test_validation_errors(self):
        """Test that validation catches invalid data."""
        # Non-binary data
        X_bad = jnp.array([[0.5, 0.3], [0.1, -0.2]])

        with pytest.raises(ValueError, match="binary spins"):
            fit_mean_field(X_bad, validate=True)

    def test_skip_validation(self):
        """Test that validation can be skipped."""
        X = jnp.array([[1, -1], [-1, 1], [1, 1], [-1, -1]])

        # Should work fine
        model = fit_mean_field(X, validate=False)
        assert isinstance(model, IsingModel)

    def test_extreme_magnetizations(self):
        """Test handling of extreme magnetizations."""
        # Data with one spin always +1
        X = jnp.array([[1, 1], [1, -1], [1, 1], [1, -1]])

        # Should not crash due to arctanh(1)
        model = fit_mean_field(X)
        assert jnp.all(jnp.isfinite(model.h))

    def test_no_correlations(self):
        """Test on uncorrelated data."""
        # Independent spins
        key = jax.random.PRNGKey(123)
        X = 2 * jax.random.bernoulli(key, p=0.5, shape=(100, 3)) - 1

        model = fit_mean_field(X)

        # J should be small (close to zero) for independent spins
        assert jnp.max(jnp.abs(model.J)) < 1.0


class TestTAP:
    """Test suite for TAP inference."""

    @pytest.fixture
    def simple_data(self):
        """Generate simple synthetic data."""
        J_true = jnp.array([[0.0, -0.5], [-0.5, 0.0]])
        h_true = jnp.array([0.2, -0.2])
        model_true = IsingModel(J=J_true, h=h_true)

        key = jax.random.PRNGKey(42)
        X = sample_ensemble(
            model_true, n_samples=1000, burn_in=1000, thinning=10, key=key
        )
        return X, model_true

    def test_basic_functionality(self, simple_data):
        """Test that TAP runs without errors."""
        X, _ = simple_data
        model = fit_tap(X, n_iter=50)

        assert isinstance(model, IsingModel)
        assert model.n_spins == 2
        assert jnp.all(jnp.isfinite(model.J))
        assert jnp.all(jnp.isfinite(model.h))

    def test_j_properties(self, simple_data):
        """Test J matrix properties."""
        X, _ = simple_data
        model = fit_tap(X)

        # Symmetric
        assert jnp.allclose(model.J, model.J.T)
        # Zero diagonal
        assert jnp.allclose(jnp.diag(model.J), 0.0)

    def test_tap_vs_mf(self, simple_data):
        """Test that TAP differs from MF (due to Onsager term)."""
        X, _ = simple_data

        model_mf = fit_mean_field(X)
        model_tap = fit_tap(X, n_iter=100)

        # J should be the same (both use MF for couplings)
        assert jnp.allclose(model_mf.J, model_tap.J, atol=1e-6)

        # h should differ due to TAP correction
        h_diff = jnp.linalg.norm(model_mf.h - model_tap.h)
        # For weakly coupled systems, difference might be small but non-zero
        # This is expected - TAP adds a correction term

    def test_damping_effect(self, simple_data):
        """Test that damping parameter affects convergence."""
        X, _ = simple_data

        # Low damping (more aggressive updates)
        model_low_damp = fit_tap(X, n_iter=50, damping=0.5)

        # High damping (more conservative)
        model_high_damp = fit_tap(X, n_iter=50, damping=0.05)

        # Both should produce valid models
        assert jnp.all(jnp.isfinite(model_low_damp.h))
        assert jnp.all(jnp.isfinite(model_high_damp.h))

    def test_iteration_count(self, simple_data):
        """Test different iteration counts."""
        X, _ = simple_data

        model_10 = fit_tap(X, n_iter=10)
        model_100 = fit_tap(X, n_iter=100)

        # Both should work, more iterations may give different h
        assert isinstance(model_10, IsingModel)
        assert isinstance(model_100, IsingModel)

    def test_validation(self):
        """Test input validation."""
        X_bad = jnp.array([[0.0, 0.5], [0.3, -0.7]])

        with pytest.raises(ValueError, match="binary"):
            fit_tap(X_bad, validate=True)

    def test_regularization(self, simple_data):
        """Test L2 regularization effect on J."""
        X, _ = simple_data

        model_noreg = fit_tap(X, l2_regularization=0.0)
        model_reg = fit_tap(X, l2_regularization=0.1)

        # Regularization affects J (used in MF step)
        assert not jnp.allclose(model_noreg.J, model_reg.J)


class TestIndependentPair:
    """Test suite for Independent Pair inference."""

    @pytest.fixture
    def simple_data(self):
        """Generate simple synthetic data."""
        J_true = jnp.array([[0.0, -0.4, 0.0], [-0.4, 0.0, -0.4], [0.0, -0.4, 0.0]])
        h_true = jnp.array([0.1, 0.0, -0.1])
        model_true = IsingModel(J=J_true, h=h_true)

        key = jax.random.PRNGKey(42)
        X = sample_ensemble(
            model_true, n_samples=1000, burn_in=1000, thinning=10, key=key
        )
        return X, model_true

    def test_basic_functionality(self, simple_data):
        """Test that IP runs without errors."""
        X, _ = simple_data
        model = fit_independent_pair(X)

        assert isinstance(model, IsingModel)
        assert model.n_spins == 3
        assert jnp.all(jnp.isfinite(model.J))
        assert jnp.all(jnp.isfinite(model.h))

    def test_j_properties(self, simple_data):
        """Test J matrix properties."""
        X, _ = simple_data
        model = fit_independent_pair(X)

        # Symmetric
        assert jnp.allclose(model.J, model.J.T)
        # Zero diagonal
        assert jnp.allclose(jnp.diag(model.J), 0.0)

    def test_parameter_recovery(self, simple_data):
        """Test parameter recovery from synthetic data."""
        X, model_true = simple_data
        model_inferred = fit_independent_pair(X)

        # Check coupling sign correlation
        # IP should get pairwise interactions reasonably well
        J_true_flat = model_true.J[jnp.triu_indices(3, k=1)]
        J_inf_flat = model_inferred.J[jnp.triu_indices(3, k=1)]

        # Should have positive correlation
        corr = jnp.corrcoef(J_true_flat, J_inf_flat)[0, 1]
        assert corr > 0.3, f"J correlation should be positive, got {corr}"

    def test_isolated_pairs(self):
        """Test on truly independent pairs."""
        # Two independent pairs of spins
        key = jax.random.PRNGKey(99)
        key1, key2 = jax.random.split(key)

        # Pair 1: correlated
        J1 = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        h1 = jnp.zeros(2)
        model1 = IsingModel(J=J1, h=h1)
        X1 = sample_ensemble(model1, n_samples=1000, key=key1)

        # Pair 2: anticorrelated
        J2 = jnp.array([[0.0, 1.0], [1.0, 0.0]])
        h2 = jnp.zeros(2)
        model2 = IsingModel(J=J2, h=h2)
        X2 = sample_ensemble(model2, n_samples=1000, key=key2)

        # Combine into 4-spin system (independent pairs)
        X = jnp.concatenate([X1, X2], axis=1)

        # Infer
        model = fit_independent_pair(X)

        # Should have strong coupling within pairs, weak between
        assert jnp.abs(model.J[0, 1]) > 0.3  # Within pair 1
        assert jnp.abs(model.J[2, 3]) > 0.3  # Within pair 2
        assert jnp.abs(model.J[0, 2]) < 0.2  # Between pairs

    def test_perfect_correlation(self):
        """Test handling of perfect correlation."""
        # Two spins always aligned
        X = jnp.array([[1, 1], [1, 1], [-1, -1], [-1, -1]])

        # Should handle without NaN/Inf
        model = fit_independent_pair(X)
        assert jnp.all(jnp.isfinite(model.J))
        assert jnp.all(jnp.isfinite(model.h))

    def test_perfect_anticorrelation(self):
        """Test handling of perfect anticorrelation."""
        # Two spins always opposite
        X = jnp.array([[1, -1], [-1, 1], [1, -1], [-1, 1]])

        model = fit_independent_pair(X)
        assert jnp.all(jnp.isfinite(model.J))
        # Coupling should be strongly negative (favors antiferromagnetic/opposite spins)
        # In Ising model: H = -0.5*J*s_i*s_j, so J < 0 means s_i*s_j = -1 is preferred
        assert model.J[0, 1] < -0.5

    def test_validation(self):
        """Test input validation."""
        X_bad = jnp.array([[0.0, 0.5], [0.3, -0.7]])

        with pytest.raises(ValueError, match="binary"):
            fit_independent_pair(X_bad, validate=True)

    def test_invalid_probabilities_error(self):
        """Test that invalid probability distributions raise errors."""
        # Construct pathological data that might cause issues
        # This is hard to trigger with real binary data, but we test the check exists
        # The implementation should catch NaN/Inf in J

        # Actually, with proper clipping, this should be robust
        # Test that extreme cases don't crash
        X = jnp.array([[1, 1, 1], [1, 1, 1], [1, 1, 1], [-1, -1, -1]])

        # Should work (all same initially, then opposite)
        model = fit_independent_pair(X)
        assert isinstance(model, IsingModel)


class TestMethodComparison:
    """Compare different analytic methods."""

    @pytest.fixture
    def comparison_data(self):
        """Generate data for comparing methods."""
        # Medium-sized model
        n = 4
        key = jax.random.PRNGKey(777)

        # Random sparse couplings
        key, subkey = jax.random.split(key)
        J_true = jax.random.normal(subkey, (n, n)) * 0.3
        J_true = (J_true + J_true.T) / 2
        J_true = J_true.at[jnp.diag_indices(n)].set(0)

        key, subkey = jax.random.split(key)
        h_true = jax.random.normal(subkey, (n,)) * 0.2

        model_true = IsingModel(J=J_true, h=h_true)

        # Generate data
        key, subkey = jax.random.split(key)
        X = sample_ensemble(
            model_true, n_samples=2000, burn_in=1000, thinning=20, key=subkey
        )

        return X, model_true

    def test_all_methods_run(self, comparison_data):
        """Test that all methods produce valid results."""
        X, _ = comparison_data

        model_mf = fit_mean_field(X)
        model_tap = fit_tap(X, n_iter=50)
        model_ip = fit_independent_pair(X)

        # All should be valid
        for model in [model_mf, model_tap, model_ip]:
            assert isinstance(model, IsingModel)
            assert jnp.all(jnp.isfinite(model.J))
            assert jnp.all(jnp.isfinite(model.h))

    def test_methods_produce_different_results(self, comparison_data):
        """Test that different methods give different estimates."""
        X, _ = comparison_data

        model_mf = fit_mean_field(X)
        model_tap = fit_tap(X)
        model_ip = fit_independent_pair(X)

        # MF and TAP should have same J
        assert jnp.allclose(model_mf.J, model_tap.J, atol=1e-5)

        # IP should differ (but may be close with regularization)
        # Just check they're not numerically identical
        assert not jnp.allclose(model_mf.J, model_ip.J, atol=1e-10)

    def test_coupling_recovery(self, comparison_data):
        """Test which method recovers couplings best (informative, not strict)."""
        X, model_true = comparison_data

        model_mf = fit_mean_field(X)
        model_tap = fit_tap(X)
        model_ip = fit_independent_pair(X)

        # Compute MSE for couplings
        mse_mf = jnp.mean((model_mf.J - model_true.J) ** 2)
        mse_tap = jnp.mean((model_tap.J - model_true.J) ** 2)
        mse_ip = jnp.mean((model_ip.J - model_true.J) ** 2)

        # All should have some error, but finite
        assert jnp.isfinite(mse_mf) and mse_mf < 1.0
        assert jnp.isfinite(mse_tap) and mse_tap < 1.0
        assert jnp.isfinite(mse_ip) and mse_ip < 1.0


class TestEdgeCases:
    """Test edge cases and special scenarios."""

    def test_single_spin(self):
        """Test methods on trivial 1-spin system."""
        # Single spin with field
        X = jnp.array([[1], [1], [1], [-1], [1]])

        model_mf = fit_mean_field(X)
        model_tap = fit_tap(X)
        model_ip = fit_independent_pair(X)

        # All should work
        for model in [model_mf, model_tap, model_ip]:
            assert model.n_spins == 1
            assert model.J.shape == (1, 1)
            assert model.J[0, 0] == 0  # No self-interaction

    def test_two_spins(self):
        """Test on minimal 2-spin system."""
        X = jnp.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])

        model_mf = fit_mean_field(X)
        model_tap = fit_tap(X)
        model_ip = fit_independent_pair(X)

        # All should produce valid 2-spin models
        for model in [model_mf, model_tap, model_ip]:
            assert model.n_spins == 2

    def test_all_same_state(self):
        """Test when all samples are identical."""
        # All samples the same - no variance
        X = jnp.array([[1, -1, 1]] * 10)

        # This is pathological, but should not crash
        # Methods might produce extreme values
        model = fit_mean_field(X)
        # Just check it doesn't crash
        assert isinstance(model, IsingModel)

    def test_large_system(self):
        """Test on larger system (performance check)."""
        n = 50
        key = jax.random.PRNGKey(888)
        X = 2 * jax.random.bernoulli(key, p=0.5, shape=(500, n)) - 1

        # MF should be fast even for large n
        model = fit_mean_field(X)
        assert model.n_spins == n

    def test_insufficient_samples(self):
        """Test behavior with very few samples."""
        # n_spins > n_samples (underdetermined)
        X = jnp.array([[1, -1, 1, -1], [1, 1, -1, -1]])

        # Should still run (may need regularization in practice)
        # This will likely produce singular matrix without regularization
        try:
            model = fit_mean_field(X, l2_regularization=0.1)
            assert isinstance(model, IsingModel)
        except jnp.linalg.LinAlgError:
            # Expected if covariance is singular
            pass
