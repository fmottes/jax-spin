"""Tests for gradient-based inference methods."""

import jax
import jax.numpy as jnp
import pytest

from jax_spin.inference import (
    InferenceResult,
    fit_mcmc_mle,
    fit_pseudolikelihood,
    fit_snis_mle,
)
from jax_spin.models import IsingModel
from jax_spin.sampling import gibbs_ensemble


class TestInferenceResult:
    """Tests for InferenceResult dataclass."""

    def test_creation(self):
        """Test creating InferenceResult."""
        model = IsingModel(J=jnp.zeros((3, 3)), h=jnp.zeros(3))
        losses = jnp.array([1.0, 0.5, 0.1])

        result = InferenceResult(model=model, losses=losses, n_epochs_completed=3)

        assert isinstance(result.model, IsingModel)
        assert result.losses.shape == (3,)
        assert result.n_epochs_completed == 3


class TestPseudolikelihood:
    """Tests for pseudolikelihood inference."""

    def test_basic_inference(self):
        """Test that pseudolikelihood runs and produces a model."""
        key = jax.random.PRNGKey(42)

        # Simple synthetic data
        X = jnp.array(
            [
                [1, 1, 1],
                [1, 1, -1],
                [1, -1, 1],
                [-1, 1, 1],
                [-1, -1, -1],
            ]
        )

        result = fit_pseudolikelihood(
            X,
            n_epochs=50,
            learning_rate=0.01,
            key=key,
            verbose=False,
        )

        assert isinstance(result, InferenceResult)
        assert isinstance(result.model, IsingModel)
        assert result.model.J.shape == (3, 3)
        assert result.model.h.shape == (3,)
        assert result.losses.shape[0] == 50
        assert result.n_epochs_completed == 50

    def test_loss_decreases(self):
        """Test that loss generally decreases during training."""
        key = jax.random.PRNGKey(123)

        # Generate data from a known model
        true_model = IsingModel(
            J=jnp.array([[0, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0]]),
            h=jnp.array([0.1, -0.1, 0.2]),
        )

        # Sample data
        X = gibbs_ensemble(
            true_model,
            n_samples=200,
            burn_in=100,
            thinning=5,
            key=key,
        )

        # Fit model
        result = fit_pseudolikelihood(
            X,
            n_epochs=100,
            learning_rate=0.01,
            key=key,
            verbose=False,
        )

        # Check loss decreases (compare first 10 and last 10 epochs)
        early_loss = jnp.mean(result.losses[:10])
        late_loss = jnp.mean(result.losses[-10:])
        assert late_loss < early_loss

    def test_j_symmetry_preserved(self):
        """Test that J remains symmetric during optimization."""
        key = jax.random.PRNGKey(456)

        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]])

        result = fit_pseudolikelihood(
            X,
            n_epochs=20,
            key=key,
            verbose=False,
        )

        # Check symmetry
        assert jnp.allclose(result.model.J, result.model.J.T, atol=1e-6)

    def test_j_diagonal_zero(self):
        """Test that J diagonal remains zero."""
        key = jax.random.PRNGKey(789)

        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]])

        result = fit_pseudolikelihood(
            X,
            n_epochs=20,
            key=key,
            verbose=False,
        )

        # Check diagonal is zero
        assert jnp.allclose(jnp.diag(result.model.J), 0.0, atol=1e-10)

    def test_regularization(self):
        """Test that L1/L2 regularization affects parameters."""
        key = jax.random.PRNGKey(101)

        X = jnp.array(
            [
                [1, 1, 1],
                [1, 1, -1],
                [1, -1, 1],
                [-1, 1, 1],
            ]
        )

        # Without regularization
        result_noreg = fit_pseudolikelihood(
            X,
            n_epochs=50,
            l1_reg=0.0,
            l2_reg=0.0,
            key=key,
            verbose=False,
        )

        # With L2 regularization
        key = jax.random.PRNGKey(101)  # Same seed for fair comparison
        result_l2 = fit_pseudolikelihood(
            X,
            n_epochs=50,
            l1_reg=0.0,
            l2_reg=0.1,
            key=key,
            verbose=False,
        )

        # L2 regularization should shrink parameters
        norm_noreg = jnp.linalg.norm(result_noreg.model.J) + jnp.linalg.norm(result_noreg.model.h)
        norm_l2 = jnp.linalg.norm(result_l2.model.J) + jnp.linalg.norm(result_l2.model.h)

        assert norm_l2 < norm_noreg

    def test_initial_model(self):
        """Test using an initial model."""
        key = jax.random.PRNGKey(202)

        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]])

        # Create initial model
        initial = IsingModel(
            J=jnp.array([[0, 0.1, 0], [0.1, 0, 0.1], [0, 0.1, 0]]),
            h=jnp.array([0.0, 0.0, 0.0]),
        )

        result = fit_pseudolikelihood(
            X,
            n_epochs=10,
            initial_model=initial,
            key=key,
            verbose=False,
        )

        # Should produce a different model (parameters should have changed)
        assert not jnp.allclose(result.model.J, initial.J)

    def test_validates_input(self):
        """Test that invalid input is rejected."""
        key = jax.random.PRNGKey(303)

        # Non-binary data
        X_invalid = jnp.array([[1.5, 0.5, -0.5]])

        with pytest.raises(ValueError, match="binary spins"):
            fit_pseudolikelihood(X_invalid, n_epochs=10, key=key)

    def test_verbose_flag(self):
        """Test that verbose flag controls output (no errors)."""
        key = jax.random.PRNGKey(404)

        X = jnp.array([[1, 1, -1], [1, -1, 1]])

        # Should run without errors
        result1 = fit_pseudolikelihood(X, n_epochs=5, key=key, verbose=True)
        result2 = fit_pseudolikelihood(X, n_epochs=5, key=key, verbose=False)

        assert result1.n_epochs_completed == 5
        assert result2.n_epochs_completed == 5


class TestMCMCMLE:
    """Tests for MCMC-MLE inference."""

    def test_basic_inference(self):
        """Test that MCMC-MLE runs and produces a model."""
        key = jax.random.PRNGKey(42)

        X = jnp.array(
            [
                [1, 1, 1],
                [1, 1, -1],
                [1, -1, 1],
                [-1, 1, 1],
            ]
        )

        result = fit_mcmc_mle(
            X,
            n_epochs=10,
            burn_in=20,
            thinning=2,
            n_samples=20,
            key=key,
            verbose=False,
        )

        assert isinstance(result, InferenceResult)
        assert isinstance(result.model, IsingModel)
        assert result.model.J.shape == (3, 3)
        assert result.losses.shape[0] == 10

    def test_j_constraints(self):
        """Test J symmetry and zero diagonal."""
        key = jax.random.PRNGKey(123)

        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]])

        result = fit_mcmc_mle(
            X,
            n_epochs=10,
            n_samples=20,
            key=key,
            verbose=False,
        )

        # Check symmetry and diagonal
        assert jnp.allclose(result.model.J, result.model.J.T, atol=1e-6)
        assert jnp.allclose(jnp.diag(result.model.J), 0.0, atol=1e-10)

    def test_sampling_parameters(self):
        """Test different sampling parameters."""
        key = jax.random.PRNGKey(456)

        X = jnp.array([[1, 1, -1], [1, -1, 1]])

        # Should run with different parameters
        result = fit_mcmc_mle(
            X,
            n_epochs=5,
            burn_in=10,
            thinning=1,
            n_samples=10,
            key=key,
            verbose=False,
        )

        assert result.n_epochs_completed == 5

    def test_regularization(self):
        """Test L1/L2 regularization."""
        key = jax.random.PRNGKey(789)

        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]] * 3)  # More data

        # With L2 regularization
        result_l2 = fit_mcmc_mle(
            X,
            n_epochs=10,
            l2_reg=0.1,
            n_samples=20,
            key=key,
            verbose=False,
        )

        # Parameters should be finite
        assert jnp.all(jnp.isfinite(result_l2.model.J))
        assert jnp.all(jnp.isfinite(result_l2.model.h))

    def test_validates_input(self):
        """Test input validation."""
        key = jax.random.PRNGKey(101)

        X_invalid = jnp.array([[1.5, 0.5, -0.5]])

        with pytest.raises(ValueError, match="binary spins"):
            fit_mcmc_mle(X_invalid, n_epochs=5, key=key)


class TestSNISMLE:
    """Tests for SNIS-MLE inference."""

    def test_basic_inference(self):
        """Test that SNIS-MLE runs."""
        key = jax.random.PRNGKey(42)

        X = jnp.array(
            [
                [1, 1, 1],
                [1, 1, -1],
                [1, -1, 1],
                [-1, 1, 1],
            ]
        )

        result = fit_snis_mle(
            X,
            n_epochs=10,
            burn_in=20,
            n_samples=20,
            ess_threshold=0.5,
            key=key,
            verbose=False,
        )

        assert isinstance(result, InferenceResult)
        assert result.model.J.shape == (3, 3)
        assert result.losses.shape[0] == 10

    def test_ess_types(self):
        """Test different ESS metrics."""
        key = jax.random.PRNGKey(123)

        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]])

        # Variance ESS
        result_var = fit_snis_mle(
            X,
            n_epochs=5,
            n_samples=20,
            ess_type="variance",
            key=key,
            verbose=False,
        )

        # Perplexity ESS
        key = jax.random.PRNGKey(123)
        result_perp = fit_snis_mle(
            X,
            n_epochs=5,
            n_samples=20,
            ess_type="perplexity",
            key=key,
            verbose=False,
        )

        assert result_var.n_epochs_completed == 5
        assert result_perp.n_epochs_completed == 5

    def test_invalid_ess_type(self):
        """Test that invalid ESS type raises error."""
        key = jax.random.PRNGKey(456)

        X = jnp.array([[1, 1, -1], [1, -1, 1]])

        with pytest.raises(ValueError, match="ess_type must be"):
            fit_snis_mle(
                X,
                n_epochs=5,
                ess_type="invalid",
                key=key,
            )

    def test_j_constraints(self):
        """Test J symmetry and zero diagonal."""
        key = jax.random.PRNGKey(789)

        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]])

        result = fit_snis_mle(
            X,
            n_epochs=10,
            n_samples=20,
            key=key,
            verbose=False,
        )

        assert jnp.allclose(result.model.J, result.model.J.T, atol=1e-6)
        assert jnp.allclose(jnp.diag(result.model.J), 0.0, atol=1e-10)

    def test_ess_threshold(self):
        """Test different ESS thresholds."""
        key = jax.random.PRNGKey(101)

        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]] * 2)

        # Low threshold (fewer resamples)
        result_low = fit_snis_mle(
            X,
            n_epochs=10,
            n_samples=20,
            ess_threshold=0.1,
            key=key,
            verbose=False,
        )

        # High threshold (more resamples)
        key = jax.random.PRNGKey(101)
        result_high = fit_snis_mle(
            X,
            n_epochs=10,
            n_samples=20,
            ess_threshold=0.9,
            key=key,
            verbose=False,
        )

        assert result_low.n_epochs_completed == 10
        assert result_high.n_epochs_completed == 10

    def test_regularization(self):
        """Test regularization effects."""
        key = jax.random.PRNGKey(202)

        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]] * 3)

        result = fit_snis_mle(
            X,
            n_epochs=10,
            n_samples=20,
            l1_reg=0.01,
            l2_reg=0.01,
            key=key,
            verbose=False,
        )

        # Should still produce finite parameters
        assert jnp.all(jnp.isfinite(result.model.J))
        assert jnp.all(jnp.isfinite(result.model.h))


class TestMethodComparison:
    """Compare different gradient-based methods."""

    def test_all_methods_converge(self):
        """Test that all methods can fit a simple model."""
        key = jax.random.PRNGKey(42)

        # Generate data from simple model
        true_model = IsingModel(
            J=jnp.array([[0, 0.3, 0], [0.3, 0, 0.3], [0, 0.3, 0]]),
            h=jnp.array([0.1, -0.1, 0.0]),
        )

        X = gibbs_ensemble(
            true_model,
            n_samples=100,
            burn_in=50,
            key=key,
        )

        # Fit with pseudolikelihood (fastest)
        key, subkey = jax.random.split(key)
        result_pl = fit_pseudolikelihood(
            X,
            n_epochs=100,
            learning_rate=0.01,
            key=subkey,
            verbose=False,
        )

        # Fit with MCMC-MLE (more epochs for convergence)
        key, subkey = jax.random.split(key)
        result_mcmc = fit_mcmc_mle(
            X,
            n_epochs=50,
            n_samples=50,
            burn_in=20,
            learning_rate=0.01,
            key=subkey,
            verbose=False,
        )

        # Fit with SNIS-MLE
        key, subkey = jax.random.split(key)
        result_snis = fit_snis_mle(
            X,
            n_epochs=50,
            n_samples=50,
            burn_in=20,
            ess_threshold=0.5,
            learning_rate=0.01,
            key=subkey,
            verbose=False,
        )

        # All should recover parameters reasonably well (coarse check)
        # Note: Perfect recovery not expected with limited data/epochs
        for result in [result_pl, result_mcmc, result_snis]:
            # Check J signs are roughly correct (same sign as true model)
            J_signs_match = jnp.sign(result.model.J) == jnp.sign(true_model.J)
            # Allow some sign errors due to limited data
            assert jnp.mean(J_signs_match) > 0.6

    def test_pseudolikelihood_fastest(self):
        """Verify pseudolikelihood is faster (no sampling)."""
        # This is more of a design check than a timing test
        # Pseudolikelihood should not require burn_in/thinning parameters

        key = jax.random.PRNGKey(123)
        X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1]])

        # Pseudolikelihood has no sampling parameters
        result = fit_pseudolikelihood(
            X,
            n_epochs=10,
            key=key,
            verbose=False,
        )

        assert result.n_epochs_completed == 10
        # No assertion on speed, just verify it runs


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_single_sample(self):
        """Test with minimal data (may not converge but shouldn't crash)."""
        key = jax.random.PRNGKey(42)

        X = jnp.array([[1, -1, 1]])

        # Should run without crashing
        result = fit_pseudolikelihood(
            X,
            n_epochs=5,
            key=key,
            verbose=False,
        )

        assert result.n_epochs_completed == 5

    def test_small_system(self):
        """Test on very small system (2 spins)."""
        key = jax.random.PRNGKey(123)

        X = jnp.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])

        result = fit_pseudolikelihood(
            X,
            n_epochs=20,
            key=key,
            verbose=False,
        )

        assert result.model.J.shape == (2, 2)
        assert result.model.h.shape == (2,)

    def test_large_batch(self):
        """Test with larger dataset."""
        key = jax.random.PRNGKey(456)

        # 100 samples, 5 spins
        X = 2 * jax.random.bernoulli(key, p=0.5, shape=(100, 5)) - 1

        result = fit_pseudolikelihood(
            X,
            n_epochs=10,
            key=key,
            verbose=False,
        )

        assert result.model.J.shape == (5, 5)
        assert result.n_epochs_completed == 10
