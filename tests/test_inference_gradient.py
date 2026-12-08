"""Tests for gradient-based inference methods."""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pytest

import jax_spin as jxs
import jax_spin.inference._mle_kernels as mle_kernels
import jax_spin.inference.mle as mle_mod
from jax_spin.estimation import all_states, moments, nll
from jax_spin.inference import (
    FISTA,
    LBFGS,
    MLE,
    NCE,
    SNIS,
    FitResult,
    Optax,
    Penalty,
    Pseudolikelihood,
)
from jax_spin.inference._utils import (
    project_model_gradient,
    run_chunked_scan,
    validate_training_data,
)
from jax_spin.models import Ising
from jax_spin.sampling import Gibbs
from jax_spin.stats import magnetizations, second_moments

# Shared sampling settings for JIT cache reuse across gradient-inference tests.
_MLE_N_SAMPLES = 24
_MLE_BURN_IN = 5
_MLE_THINNING = 1
_MLE_SAMPLER = Gibbs(
    n_samples=_MLE_N_SAMPLES,
    burn_in=_MLE_BURN_IN,
    thinning=_MLE_THINNING,
)
_TINY_X = jnp.array(
    [
        [1, 1, 1],
        [1, 1, -1],
        [1, -1, 1],
        [-1, 1, 1],
    ],
    dtype=jnp.float32,
)


def _exact_samples(model: Ising, n_samples: int, key: jnp.ndarray) -> jnp.ndarray:
    states = all_states(model.n_spins)
    probs = jax.nn.softmax(-eqx.filter_vmap(model.energy)(states))
    idx = jax.random.choice(key, states.shape[0], shape=(n_samples,), p=probs)
    return states[idx]


class TestFitResult:
    """Tests for FitResult dataclass."""

    def test_creation(self):
        """Test creating FitResult."""
        model = Ising(J=jnp.zeros((3, 3)), h=jnp.zeros(3))
        history = jnp.array([1.0, 0.5, 0.1])

        result = FitResult(model=model, history=history, metric='penalized_nlpl')

        assert isinstance(result.model, Ising)
        assert result.history is not None
        assert result.history.shape == (3,)
        assert result.metric == 'penalized_nlpl'
        assert result.n_steps == 3
        assert result.converged is None
        assert result.diagnostics == {}

    def test_compact_repr(self):
        """FitResult.__repr__ is compact and does not dump full arrays."""
        model = Ising(J=jnp.zeros((3, 3)), h=jnp.zeros(3))
        res = FitResult(
            model=model, history=jnp.array([1.0, 0.5, 0.1]), metric='penalized_nlpl'
        )
        rep = repr(res)
        assert 'FitResult(' in rep
        assert 'n_steps=3' in rep
        assert 'penalized_nlpl=0.1' in rep
        assert 'Array(' not in rep

        res_empty = FitResult(
            model=model, history=jnp.array([]), metric='penalized_nlpl'
        )
        rep_empty = repr(res_empty)
        assert 'FitResult(' in rep_empty
        assert 'n_steps=0' in rep_empty
        assert 'penalized_nlpl=' not in rep_empty

        res_closed_form = FitResult(model=model)
        assert res_closed_form.n_steps == 0
        assert 'n_steps' not in repr(res_closed_form)


class TestPseudolikelihood:
    """Tests for pseudolikelihood inference."""

    def test_basic_inference(self):
        """Test that pseudolikelihood runs without key and produces a model."""
        result = jxs.fit(
            _TINY_X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=20, tol=None),
                verbose=False,
            ),
        )

        assert isinstance(result, FitResult)
        assert isinstance(result.model, Ising)
        assert result.model.J.shape == (3, 3)
        assert result.model.h.shape == (3,)
        assert result.history is not None
        assert result.history.shape[0] == 20
        assert result.n_steps == 20
        assert result.metric == 'penalized_nlpl'
        assert jnp.array_equal(result.model.J, result.model.J.T)
        assert jnp.array_equal(jnp.diag(result.model.J), jnp.zeros(3))

    def test_loss_decreases(self):
        """Test that loss generally decreases during training."""
        key = jax.random.PRNGKey(123)

        # Generate data from a known model
        true_model = Ising(
            J=jnp.array([[0, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0]]),
            h=jnp.array([0.1, -0.1, 0.2]),
        )

        # Sample data directly from exact distribution to avoid extra sampler JIT compilation
        X = _exact_samples(true_model, 100, key)

        # Fit model (default solver -> L-BFGS, no key required)
        result = jxs.fit(
            X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=20, tol=None),
                verbose=False,
            ),
        )

        # Check loss decreases (compare first 3 and last 3 steps)
        assert result.history is not None
        early_loss = jnp.mean(result.history[:3])
        late_loss = jnp.mean(result.history[-3:])
        assert late_loss < early_loss

    def test_regularization(self):
        """Test that L1/L2 regularization shrinks couplings (and fields when penalize_fields=True)."""
        # Without regularization
        result_noreg = jxs.fit(
            _TINY_X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=20, tol=None),
                penalty=Penalty(l1=0.0, l2=0.0),
                verbose=False,
            ),
        )

        # With default L2 regularization (penalize_fields=False)
        result_l2 = jxs.fit(
            _TINY_X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=20, tol=None),
                penalty=Penalty(l1=0.0, l2=0.1),
                verbose=False,
            ),
        )
        assert jnp.linalg.norm(result_l2.model.J) < jnp.linalg.norm(
            result_noreg.model.J
        )

        # With penalize_fields=True, total parameter norm also shrinks
        result_l2_fields = jxs.fit(
            _TINY_X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=20, tol=None),
                penalty=Penalty(l1=0.0, l2=0.1, penalize_fields=True),
                verbose=False,
            ),
        )
        norm_noreg = jnp.linalg.norm(result_noreg.model.J) + jnp.linalg.norm(
            result_noreg.model.h
        )
        norm_l2_fields = jnp.linalg.norm(result_l2_fields.model.J) + jnp.linalg.norm(
            result_l2_fields.model.h
        )
        assert norm_l2_fields < norm_noreg

    def test_initial_model(self):
        """Test using an initial model."""
        # Create initial model
        initial = Ising(
            J=jnp.array([[0, 0.1, 0], [0.1, 0, 0.1], [0, 0.1, 0]]),
            h=jnp.array([0.0, 0.0, 0.0]),
        )

        result = jxs.fit(
            _TINY_X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=20, tol=None),
                verbose=False,
            ),
            init_model=initial,
        )

        # Should produce a different model (parameters should have changed)
        assert not jnp.allclose(result.model.J, initial.J)

    def test_validates_input(self):
        """Test that invalid input is rejected."""
        # Non-binary data
        X_invalid = jnp.array([[1.5, 0.5, -0.5]])

        with pytest.raises(ValueError, match='binary spins'):
            jxs.fit(X_invalid, Pseudolikelihood(solver=LBFGS(max_steps=20)))

    def test_verbose_flag(self):
        """Test that verbose flag controls output (no errors)."""
        # Should run without errors (verbose=False reuses max_steps=20 cache)
        result1 = jxs.fit(
            _TINY_X, Pseudolikelihood(solver=LBFGS(max_steps=2, tol=None), verbose=True)
        )
        result2 = jxs.fit(
            _TINY_X,
            Pseudolikelihood(solver=LBFGS(max_steps=20, tol=None), verbose=False),
        )

        assert result1.n_steps == 2
        assert result2.n_steps == 20


class TestMCMCMLE:
    """Tests for MCMC-MLE inference."""

    def test_basic_inference(self):
        """Test that MCMC-MLE runs and produces a model."""
        key = jax.random.PRNGKey(42)

        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                verbose=False,
            ),
            key=key,
        )

        assert isinstance(result, FitResult)
        assert isinstance(result.model, Ising)
        assert result.model.J.shape == (3, 3)
        assert result.history is not None
        assert result.history.shape[0] == 5
        assert result.n_steps == 5
        assert result.metric == 'penalized_gradient_norm_sq'
        assert result.diagnostics == {}

    def test_j_constraints(self):
        """Test J symmetry and zero diagonal."""
        key = jax.random.PRNGKey(123)

        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                verbose=False,
            ),
            key=key,
        )

        # Check symmetry and diagonal
        assert jnp.allclose(result.model.J, result.model.J.T, atol=1e-6)
        assert jnp.allclose(jnp.diag(result.model.J), 0.0, atol=1e-10)

    def test_sampling_parameters(self):
        """Test different sampling parameters."""
        key = jax.random.PRNGKey(456)

        # Should run with explicit non-default sampling parameters
        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                verbose=False,
            ),
            key=key,
        )

        assert result.n_steps == 5

    def test_regularization(self):
        """Test L1/L2 regularization."""
        key = jax.random.PRNGKey(789)

        # With L2 regularization
        result_l2 = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                penalty=Penalty(l2=0.1),
                verbose=False,
            ),
            key=key,
        )

        # Parameters should be finite
        assert jnp.all(jnp.isfinite(result_l2.model.J))
        assert jnp.all(jnp.isfinite(result_l2.model.h))

    def test_validates_input(self):
        """Test input validation."""
        key = jax.random.PRNGKey(101)

        X_invalid = jnp.array([[1.5, 0.5, -0.5]])

        with pytest.raises(ValueError, match='binary spins'):
            jxs.fit(X_invalid, MLE(solver=Optax.adam(max_steps=5)), key=key)

    def test_zero_steps_skips_burn_in_and_default_init_is_zeros(self, monkeypatch):
        """MLE with max_steps=0 skips burn-in and model=None initializes Ising.zeros."""
        called = False

        def _fail_if_called(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError('gibbs_chain should not be called when max_steps == 0')

        monkeypatch.setattr(mle_kernels, '_gibbs_ensemble_core', _fail_if_called)
        init = Ising.zeros(3)
        res = jxs.fit(
            _TINY_X,
            MLE(
                sampler=Gibbs(n_samples=_MLE_N_SAMPLES, burn_in=50, thinning=1),
                solver=Optax.adam(max_steps=0),
                verbose=False,
            ),
            init_model=init,
            key=jax.random.PRNGKey(0),
        )
        assert not called
        assert res.n_steps == 0
        assert res.metric == 'penalized_gradient_norm_sq'
        assert res.history is not None
        assert res.history.shape == (0,)
        assert jnp.array_equal(res.model.J, init.J)
        assert jnp.array_equal(res.model.h, init.h)

        # model=None initializes Ising.zeros(n_spins) (consistent with PL and NCE)
        res_default = jxs.fit(
            _TINY_X,
            MLE(
                sampler=Gibbs(n_samples=_MLE_N_SAMPLES, burn_in=50, thinning=1),
                solver=Optax.adam(max_steps=0),
                verbose=False,
            ),
            key=jax.random.PRNGKey(0),
        )
        assert not called
        assert isinstance(res_default.model, Ising)
        assert jnp.array_equal(res_default.model.J, jnp.zeros((3, 3)))
        assert jnp.array_equal(res_default.model.h, jnp.zeros(3))

    def test_regularized_mle_gradient_matches_exact_likelihood(self):
        """Compare the dense MLE update with an exact likelihood gradient."""
        X = _TINY_X
        l1_reg = 0.05
        l2_reg = 0.2
        test_model = Ising(
            J=jnp.array(
                [[0.0, 0.3, -0.2], [0.3, 0.0, 0.1], [-0.2, 0.1, 0.0]], dtype=jnp.float32
            ),
            h=jnp.array([0.1, -0.2, 0.05], dtype=jnp.float32),
        )

        m_data = magnetizations(X)
        corr_data = second_moments(X)
        m_model, corr_model = moments(test_model)
        sgd1 = optax.sgd(learning_rate=1.0)
        grads_h: dict[bool, jnp.ndarray] = {}

        for penalize_fields in (False, True):

            def reg_nll(m: Ising, *, _pen_h: bool = penalize_fields) -> jnp.ndarray:
                reg = l1_reg * jnp.sum(jnp.abs(m.J)) + 0.5 * l2_reg * jnp.sum(m.J**2)
                if _pen_h:
                    reg = (
                        reg
                        + l1_reg * jnp.sum(jnp.abs(m.h))
                        + 0.5 * l2_reg * jnp.sum(m.h**2)
                    )
                return nll(X, m) + reg

            grad_exact = project_model_gradient(
                test_model, eqx.filter_grad(reg_nll)(test_model)
            )
            l1_h = l1_reg if penalize_fields else 0.0
            l2_h = l2_reg if penalize_fields else 0.0
            next_model, _, _ = mle_kernels._apply_mle_gradient(
                test_model,
                sgd1.init(test_model),
                m_data,
                corr_data,
                m_model,
                corr_model,
                jnp.asarray(l1_reg, dtype=jnp.float32),
                jnp.asarray(l2_reg, dtype=jnp.float32),
                jnp.asarray(l1_h, dtype=jnp.float32),
                jnp.asarray(l2_h, dtype=jnp.float32),
                sgd1,
            )
            # Under SGD(lr=1.0), next_model = test_model - grad_mle => grad_mle = test_model - next_model
            assert jnp.allclose(test_model.J - next_model.J, grad_exact.J, atol=1e-6)
            assert jnp.allclose(test_model.h - next_model.h, grad_exact.h, atol=1e-6)
            grads_h[penalize_fields] = test_model.h - next_model.h

        assert not jnp.allclose(grads_h[False], grads_h[True])


class TestSNISMLE:
    """Tests for SNIS-MLE inference."""

    def test_basic_inference(self):
        """Test that SNIS-MLE runs and populates diagnostics."""
        key = jax.random.PRNGKey(42)

        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                reweight=SNIS(ess_threshold=0.5),
                verbose=False,
            ),
            key=key,
        )

        assert isinstance(result, FitResult)
        assert result.model.J.shape == (3, 3)
        assert result.history is not None
        assert result.history.shape[0] == 5
        assert result.n_steps == 5
        assert result.metric == 'penalized_gradient_norm_sq'
        assert isinstance(result.diagnostics['n_resamples'], int)
        assert result.diagnostics['n_resamples'] >= 1
        assert isinstance(result.diagnostics['final_ess'], float)
        assert 0.0 < result.diagnostics['final_ess'] <= _MLE_N_SAMPLES + 1e-4

    def test_ess_types(self):
        """Test different ESS metrics."""
        key = jax.random.PRNGKey(123)

        # Variance ESS
        result_var = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                reweight=SNIS(ess_type='variance'),
                verbose=False,
            ),
            key=key,
        )

        # Perplexity ESS
        key = jax.random.PRNGKey(123)
        result_perp = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                reweight=SNIS(ess_type='perplexity'),
                verbose=False,
            ),
            key=key,
        )

        assert result_var.n_steps == 5
        assert result_perp.n_steps == 5
        assert isinstance(result_var.diagnostics['n_resamples'], int)
        assert isinstance(result_var.diagnostics['final_ess'], float)
        assert isinstance(result_perp.diagnostics['n_resamples'], int)
        assert isinstance(result_perp.diagnostics['final_ess'], float)

    def test_invalid_ess_type(self):
        """Test that invalid ESS type raises error."""
        with pytest.raises(ValueError, match='ess_type must be'):
            SNIS(ess_type='invalid')  # type: ignore[arg-type]

    def test_j_constraints(self):
        """Test J symmetry and zero diagonal."""
        key = jax.random.PRNGKey(789)

        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                reweight=SNIS(),
                verbose=False,
            ),
            key=key,
        )

        assert jnp.allclose(result.model.J, result.model.J.T, atol=1e-6)
        assert jnp.allclose(jnp.diag(result.model.J), 0.0, atol=1e-10)
        assert 'n_resamples' in result.diagnostics
        assert 'final_ess' in result.diagnostics

    def test_ess_threshold(self):
        """Test different ESS thresholds."""
        key = jax.random.PRNGKey(101)

        # Low threshold (fewer resamples)
        result_low = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                reweight=SNIS(ess_threshold=0.1),
                verbose=False,
            ),
            key=key,
        )

        # High threshold (more resamples)
        key = jax.random.PRNGKey(101)
        result_high = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                reweight=SNIS(ess_threshold=0.9),
                verbose=False,
            ),
            key=key,
        )

        assert result_low.n_steps == 5
        assert result_high.n_steps == 5
        assert (
            result_high.diagnostics['n_resamples']
            >= result_low.diagnostics['n_resamples']
        )

    def test_regularization(self):
        """Test regularization effects."""
        key = jax.random.PRNGKey(202)

        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                penalty=Penalty(l1=0.01, l2=0.01),
                reweight=SNIS(),
                verbose=False,
            ),
            key=key,
        )

        # Should still produce finite parameters
        assert jnp.all(jnp.isfinite(result.model.J))
        assert jnp.all(jnp.isfinite(result.model.h))

    def test_immediate_resample_after_large_update(self):
        """ESS is checked against current model weights so step 1 resamples after a large update."""
        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=Gibbs(n_samples=_MLE_N_SAMPLES, burn_in=1, thinning=1),
                solver=Optax.adam(5.0, max_steps=2),
                reweight=SNIS(ess_threshold=0.9999),
                verbose=False,
            ),
            key=jax.random.PRNGKey(303),
        )
        # Step 0 draws initial samples; step 1 must detect collapsed ESS and resample immediately
        assert result.diagnostics['n_resamples'] == 2
        assert isinstance(result.diagnostics['final_ess'], float)
        assert result.diagnostics['final_ess'] > 0.0

        # Zero steps reports zero resamples and 0.0 final_ess
        result_zero = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=0),
                reweight=SNIS(),
                verbose=False,
            ),
            key=jax.random.PRNGKey(303),
        )
        assert result_zero.diagnostics == {'n_resamples': 0, 'final_ess': 0.0}


class TestMethodComparison:
    """Compare different gradient-based methods."""

    def test_all_methods_converge(self):
        """Test that all methods can fit a simple model."""
        key = jax.random.PRNGKey(42)

        # Generate data from simple model
        true_model = Ising(
            J=jnp.array([[0, 0.3, 0], [0.3, 0, 0.3], [0, 0.3, 0]]),
            h=jnp.array([0.1, -0.1, 0.0]),
        )

        X = _exact_samples(true_model, 100, key)

        # Fit with pseudolikelihood (fastest, reuses (100, 3) L-BFGS JIT cache)
        result_pl = jxs.fit(
            X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=20, tol=None),
                verbose=False,
            ),
        )

        # Fit with MCMC-MLE (reuses shared n=3 sampler JIT shape)
        key, subkey = jax.random.split(key)
        result_mcmc = jxs.fit(
            X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(0.05, max_steps=25),
                verbose=False,
            ),
            key=subkey,
        )

        # Fit with SNIS-MLE (reuses shared n=3 sampler JIT shape)
        key, subkey = jax.random.split(key)
        result_snis = jxs.fit(
            X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(0.05, max_steps=25),
                reweight=SNIS(ess_threshold=0.5),
                verbose=False,
            ),
            key=subkey,
        )

        # All should recover parameters reasonably well (coarse check)
        # Note: Perfect recovery not expected with limited data/steps
        for result in [result_pl, result_mcmc, result_snis]:
            # Check J signs are roughly correct (same sign as true model)
            J_signs_match = jnp.sign(result.model.J) == jnp.sign(true_model.J)
            # Allow some sign errors due to limited data
            assert jnp.mean(J_signs_match) > 0.6


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_single_sample(self):
        """Test with minimal data (may not converge but shouldn't crash)."""
        X = jnp.array([[1, -1, 1]])

        # Should run without crashing
        result = jxs.fit(
            X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=20, tol=None),
                verbose=False,
            ),
        )

        assert result.n_steps == 20

    def test_small_system(self):
        """Test on very small system (2 spins)."""
        X = jnp.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])

        result = jxs.fit(
            X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=20, tol=None),
                verbose=False,
            ),
        )

        assert result.model.J.shape == (2, 2)
        assert result.model.h.shape == (2,)


class TestRaoBlackwellFlag:
    """Tests for the rao_blackwell option on gradient-based MLE fits."""

    def test_mcmc_mle_rao_blackwell_flag(self):
        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                rao_blackwell=True,
                verbose=False,
            ),
            key=jax.random.PRNGKey(1),
        )
        assert jnp.all(jnp.isfinite(result.model.J))
        assert result.n_steps == 5

    def test_snis_mle_rao_blackwell_flag(self):
        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                reweight=SNIS(),
                rao_blackwell=True,
                verbose=False,
            ),
            key=jax.random.PRNGKey(3),
        )
        assert jnp.all(jnp.isfinite(result.model.J))
        assert isinstance(result.diagnostics['n_resamples'], int)
        assert isinstance(result.diagnostics['final_ess'], float)

    def test_mcmc_mle_rao_blackwell_false(self):
        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                rao_blackwell=False,
                verbose=False,
            ),
            key=jax.random.PRNGKey(1),
        )
        assert jnp.all(jnp.isfinite(result.model.J))
        assert jnp.all(jnp.isfinite(result.model.h))

    def test_snis_mle_rao_blackwell_false(self):
        result = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(max_steps=5),
                reweight=SNIS(),
                rao_blackwell=False,
                verbose=False,
            ),
            key=jax.random.PRNGKey(3),
        )
        assert jnp.all(jnp.isfinite(result.model.J))
        assert jnp.all(jnp.isfinite(result.model.h))

    def test_snis_defaults_recalibrated(self):
        mle_default = MLE()
        snis_default = SNIS()
        pl_default = Pseudolikelihood()

        assert snis_default.ess_type == 'variance'
        assert snis_default.ess_threshold == 0.95

        assert mle_default.sampler.n_samples == 500
        assert mle_default.sampler.burn_in == 10
        assert mle_default.sampler.thinning == 1
        assert mle_default.sampler.n_chains == 1
        assert mle_default.sampler.sweep_units is True
        assert mle_default.rao_blackwell is True
        assert mle_default.reweight is None
        assert mle_default.penalty.penalize_fields is False
        assert pl_default.penalty.penalize_fields is False

        params = inspect.signature(jxs.fit).parameters
        assert list(params) == ['X', 'method', 'init_model', 'key']
        assert params['init_model'].kind is inspect.Parameter.KEYWORD_ONLY
        assert params['key'].kind is inspect.Parameter.KEYWORD_ONLY


class TestFitterParallelChains:
    def _data(self, n=3, n_samples=4, seed=0):
        if n == 3 and n_samples == 4 and seed == 0:
            return _TINY_X
        key = jax.random.PRNGKey(seed)
        return (
            2 * jax.random.bernoulli(key, 0.5, (n_samples, n)).astype(jnp.float32) - 1
        )

    def test_defaults_and_validation(self):
        assert MLE().sampler.n_chains == 1
        assert Gibbs().n_chains == 1

    def test_thinning_less_than_one_raises(self):
        with pytest.raises(ValueError, match='thinning'):
            Gibbs(n_samples=_MLE_N_SAMPLES, burn_in=0, thinning=0)

    def test_n_chains_less_than_one_raises(self):
        with pytest.raises(ValueError, match='n_chains'):
            Gibbs(n_samples=50, n_chains=0)

    def test_n_samples_not_divisible_by_n_chains_raises(self):
        with pytest.raises(ValueError, match='n_chains'):
            Gibbs(n_samples=50, n_chains=4)

    def test_mcmc_mle_multichain_runs(self):
        X = self._data()
        result = jxs.fit(
            X,
            MLE(
                sampler=Gibbs(
                    n_samples=_MLE_N_SAMPLES,
                    n_chains=4,
                    burn_in=_MLE_BURN_IN,
                    thinning=_MLE_THINNING,
                ),
                solver=Optax.adam(max_steps=8),
                verbose=False,
            ),
            key=jax.random.PRNGKey(2),
        )
        assert jnp.all(jnp.isfinite(result.model.J)) and jnp.all(
            jnp.isfinite(result.model.h)
        )
        assert result.n_steps == 8

    def test_snis_mle_multichain_runs(self):
        X = self._data()
        result = jxs.fit(
            X,
            MLE(
                sampler=Gibbs(
                    n_samples=_MLE_N_SAMPLES,
                    n_chains=4,
                    burn_in=_MLE_BURN_IN,
                    thinning=_MLE_THINNING,
                ),
                solver=Optax.adam(max_steps=8),
                reweight=SNIS(),
                verbose=False,
            ),
            key=jax.random.PRNGKey(3),
        )
        assert jnp.all(jnp.isfinite(result.model.J)) and jnp.all(
            jnp.isfinite(result.model.h)
        )
        assert isinstance(result.diagnostics['n_resamples'], int)
        assert isinstance(result.diagnostics['final_ess'], float)

    def test_default_matches_explicit_single_chain(self):
        """Default n_chains matches explicit n_chains=1."""
        X = self._data()
        r1 = jxs.fit(
            X,
            MLE(
                sampler=Gibbs(
                    n_samples=_MLE_N_SAMPLES,
                    burn_in=_MLE_BURN_IN,
                    thinning=_MLE_THINNING,
                ),
                solver=Optax.adam(max_steps=5),
                verbose=False,
            ),
            key=jax.random.PRNGKey(4),
        )
        r2 = jxs.fit(
            X,
            MLE(
                sampler=Gibbs(
                    n_samples=_MLE_N_SAMPLES,
                    burn_in=_MLE_BURN_IN,
                    thinning=_MLE_THINNING,
                    n_chains=1,
                ),
                solver=Optax.adam(max_steps=5),
                verbose=False,
            ),
            key=jax.random.PRNGKey(4),
        )
        assert jnp.array_equal(r1.model.J, r2.model.J) and jnp.array_equal(
            r1.model.h, r2.model.h
        )

    def test_invalid_hyperparams_and_model_mismatch_raise(self):
        """Shared validation rejects bad hyperparameters and mismatched initial models."""
        X = self._data(n=4, n_samples=10)
        key = jax.random.PRNGKey(5)

        with pytest.raises(ValueError, match='max_steps'):
            Optax.adam(max_steps=-1)
        with pytest.raises(ValueError, match='max_steps'):
            LBFGS(max_steps=-1)
        with pytest.raises(ValueError, match='max_steps'):
            FISTA(max_steps=-1)
        with pytest.raises(ValueError, match='learning_rate'):
            Optax.adam(0.0, max_steps=1)

        wrong_model = Ising(J=jnp.zeros((3, 3)), h=jnp.zeros(3))
        with pytest.raises(ValueError, match='spins'):
            jxs.fit(
                X, MLE(solver=Optax.adam(max_steps=1)), init_model=wrong_model, key=key
            )
        with pytest.raises(ValueError, match='spins'):
            jxs.fit(
                X,
                MLE(solver=Optax.adam(max_steps=1), reweight=SNIS()),
                init_model=wrong_model,
                key=key,
            )
        with pytest.raises(ValueError, match='spins'):
            jxs.fit(
                X,
                Pseudolikelihood(solver=LBFGS(max_steps=1)),
                init_model=wrong_model,
                key=key,
            )

    @pytest.mark.parametrize('bad_val', [float('nan'), float('inf'), -float('inf')])
    def test_nonfinite_hyperparams_raise(self, bad_val):
        """NaN/inf values in learning_rate, l1, and l2 are rejected."""
        with pytest.raises(ValueError, match='learning_rate'):
            Optax.adam(bad_val, max_steps=0)
        with pytest.raises(ValueError, match='l1'):
            Penalty(l1=bad_val)
        with pytest.raises(ValueError, match='l2'):
            Penalty(l2=bad_val)

    @pytest.mark.parametrize(
        'bad_ess', [0.0, -0.1, 1.01, float('nan'), float('inf'), -float('inf')]
    )
    def test_snis_invalid_ess_threshold_raises(self, bad_ess):
        """SNIS validates 0 < ess_threshold <= 1 and finiteness."""
        with pytest.raises(ValueError, match='ess_threshold'):
            SNIS(ess_threshold=bad_ess)

    def test_zero_spin_training_data_rejected(self):
        """validate_training_data and fitters reject 0-spin matrices like shape (4, 0)."""
        X_empty_spins = jnp.ones((4, 0))
        with pytest.raises(ValueError, match='non-empty 2D'):
            validate_training_data(X_empty_spins)
        with pytest.raises(ValueError, match='non-empty 2D'):
            jxs.fit(
                X_empty_spins,
                Pseudolikelihood(solver=LBFGS(max_steps=0)),
                key=jax.random.PRNGKey(0),
            )

    def test_mle_under_disable_jit_handles_float32_diagonal_roundoff(self):
        """MLE and SNIS-MLE(rao_blackwell=False) run cleanly with jax.disable_jit()."""
        with jax.disable_jit():
            res_mcmc = jxs.fit(
                _TINY_X,
                MLE(
                    sampler=Gibbs(
                        n_samples=1, burn_in=0, thinning=1, sweep_units=False
                    ),
                    solver=Optax.adam(max_steps=1),
                    rao_blackwell=False,
                    verbose=False,
                ),
                key=jax.random.PRNGKey(10),
            )
            res_snis = jxs.fit(
                _TINY_X,
                MLE(
                    sampler=Gibbs(
                        n_samples=1, burn_in=0, thinning=1, sweep_units=False
                    ),
                    solver=Optax.adam(max_steps=1),
                    reweight=SNIS(),
                    rao_blackwell=False,
                    verbose=False,
                ),
                key=jax.random.PRNGKey(11),
            )
        assert jnp.array_equal(jnp.diag(res_mcmc.model.J), jnp.zeros(3))
        assert jnp.array_equal(jnp.diag(res_snis.model.J), jnp.zeros(3))

    def test_run_chunked_scan_keyboard_interrupt_keeps_state_and_losses_consistent(
        self,
    ):
        """KeyboardInterrupt during a chunk leaves state at the last committed chunk."""

        def chunk_fn(state: int, chunk_len: int):
            if state >= 2:
                raise KeyboardInterrupt
            hist = jnp.full((chunk_len,), float(state), dtype=jnp.float32)
            return state + chunk_len, hist, chunk_len, False, {}

        final_state, losses = run_chunked_scan(
            10,
            0,
            chunk_fn,
            dtype=jnp.float32,
            desc='test',
            verbose=True,
        )
        assert final_state == 2
        assert len(losses) == 2

    def test_full_batch_mle_reuses_jit_cache_across_learning_rates_and_data_sizes(self):
        """The full-batch scans only depend on empirical moments, optimizer, and sampling shapes."""
        assert Optax.adam(1e-3).optimizer is Optax.adam(5e-3).optimizer

        initial = Ising.zeros(3)
        key = jax.random.PRNGKey(99)

        jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(1e-3, max_steps=2),
                verbose=False,
            ),
            init_model=initial,
            key=key,
        )
        updated_inputs = (
            (1e-3, _TINY_X),
            (5e-3, _TINY_X),
            (5e-3, jnp.concatenate((_TINY_X, _TINY_X[:1]))),
        )
        mcmc_cache = mle_mod._mcmc_mle_scan._cached._cache_size()
        assert mcmc_cache >= 1
        for lr, X in updated_inputs:
            jxs.fit(
                X,
                MLE(
                    sampler=_MLE_SAMPLER,
                    solver=Optax.adam(lr, max_steps=2),
                    verbose=False,
                ),
                init_model=initial,
                key=key,
            )
        assert mle_mod._mcmc_mle_scan._cached._cache_size() == mcmc_cache

        jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=Optax.adam(1e-3, max_steps=2),
                reweight=SNIS(),
                verbose=False,
            ),
            init_model=initial,
            key=key,
        )
        snis_cache = mle_mod._snis_mle_scan._cached._cache_size()
        assert snis_cache >= 1
        for lr, X in updated_inputs:
            jxs.fit(
                X,
                MLE(
                    sampler=_MLE_SAMPLER,
                    solver=Optax.adam(lr, max_steps=2),
                    reweight=SNIS(),
                    verbose=False,
                ),
                init_model=initial,
                key=key,
            )
        assert mle_mod._snis_mle_scan._cached._cache_size() == snis_cache

    def test_snis_max_reuse_validation_and_refresh_semantics(self):
        """SNIS(max_reuse=...) validates inputs, enforces periodic refreshes, and preserves JIT cache."""
        for bad in (-1, True, 1.5):
            with pytest.raises(ValueError, match='max_reuse'):
                SNIS(max_reuse=bad)  # type: ignore[arg-type]

        key = jax.random.PRNGKey(123)
        initial = Ising.zeros(3)

        # Tiny LR + tiny ess_threshold ensures ESS never triggers on its own
        low_ess_solver = Optax.adam(1e-6, max_steps=7)
        res_unbounded = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=low_ess_solver,
                reweight=SNIS(ess_threshold=0.01, max_reuse=None),
            ),
            init_model=initial,
            key=key,
        )
        assert res_unbounded.diagnostics['n_resamples'] == 1

        # max_reuse=0 forces a resample on every single step
        res_zero = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=low_ess_solver,
                reweight=SNIS(ess_threshold=0.01, max_reuse=0),
            ),
            init_model=initial,
            key=key,
        )
        assert res_zero.diagnostics['n_resamples'] == 7

        # max_reuse=2 allows 1 fresh + 2 reuse steps per cycle => ceil(7 / 3) == 3 resamples
        res_two = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=low_ess_solver,
                reweight=SNIS(ess_threshold=0.01, max_reuse=2),
            ),
            init_model=initial,
            key=key,
        )
        assert res_two.diagnostics['n_resamples'] == 3

        # Verbose chunked scan preserves reuse_count across chunks
        res_two_verbose = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=low_ess_solver,
                reweight=SNIS(ess_threshold=0.01, max_reuse=2),
                verbose=True,
            ),
            init_model=initial,
            key=key,
        )
        assert res_two_verbose.diagnostics['n_resamples'] == 3
        assert jnp.allclose(res_two_verbose.model.J, res_two.model.J, atol=1e-6)
        assert jnp.allclose(res_two_verbose.model.h, res_two.model.h, atol=1e-6)

        # Sparse and generic SNIS paths also enforce max_reuse
        from jax_spin.models import Independent, SparseIsing

        sparse_init = SparseIsing.from_edges(3, jnp.array([[0, 1], [1, 2]]))
        res_sparse = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=low_ess_solver,
                reweight=SNIS(ess_threshold=0.01, max_reuse=2),
            ),
            init_model=sparse_init,
            key=key,
        )
        assert res_sparse.diagnostics['n_resamples'] == 3

        res_generic = jxs.fit(
            _TINY_X,
            MLE(
                sampler=_MLE_SAMPLER,
                solver=low_ess_solver,
                reweight=SNIS(ess_threshold=0.01, max_reuse=2),
            ),
            init_model=Independent(jnp.zeros(3)),
            key=key,
        )
        assert res_generic.diagnostics['n_resamples'] == 3


class TestMLEAndNCERegressions:
    """Targeted regression tests for CD-k spin rounding, persistent MLE burn-in/cache, and NCE."""

    def test_cd_perturbed_float_spins_round_to_pm_one(self, monkeypatch):
        """CD-k rounds slightly perturbed float spins to ±1 instead of truncating to 0."""
        true_model = Ising(
            J=jnp.array(
                [[0.0, 0.6, 0.0], [0.6, 0.0, 0.6], [0.0, 0.6, 0.0]], dtype=jnp.float32
            ),
            h=jnp.array([0.1, -0.1, 0.15], dtype=jnp.float32),
        )
        X_exact = _exact_samples(true_model, 80, jax.random.PRNGKey(401)).astype(
            jnp.float32
        )
        X_perturbed = jnp.where(X_exact > 0, 1.0 - 1e-7, -1.0 + 1e-7).astype(
            jnp.float32
        )
        # Confirm naive int8 truncation would collapse every entry to 0
        assert jnp.all(X_perturbed.astype(jnp.int8) == 0)

        cd_sampler = Gibbs(n_samples=16, n_chains=4, burn_in=0, thinning=1)
        cd_solver = Optax.adam(0.05, max_steps=15)
        res_exact = jxs.fit(
            X_exact,
            MLE(
                sampler=cd_sampler,
                solver=cd_solver,
                persistent=False,
                validate=True,
            ),
            key=jax.random.PRNGKey(402),
        )
        res_pert = jxs.fit(
            X_perturbed,
            MLE(
                sampler=cd_sampler,
                solver=cd_solver,
                persistent=False,
                validate=True,
            ),
            key=jax.random.PRNGKey(402),
        )

        assert jnp.all(jnp.isfinite(res_pert.model.J))
        assert jnp.all(jnp.isfinite(res_pert.model.h))
        assert jnp.allclose(res_pert.model.J, res_exact.model.J, atol=1e-5)
        assert jnp.allclose(res_pert.model.h, res_exact.model.h, atol=1e-5)
        assert float(res_pert.model.J[0, 1]) > 0.1
        assert float(res_pert.model.J[1, 2]) > 0.1

        # Verify no zero spins are ever passed into _gibbs_ensemble_core (fast & generic paths)
        real_core = mle_kernels._gibbs_ensemble_core
        seen_init_states: list[jnp.ndarray] = []

        def _recording_core(model, init_states, *args, **kwargs):
            seen_init_states.append(init_states)
            return real_core(model, init_states, *args, **kwargs)

        with monkeypatch.context() as mp, jax.disable_jit():
            mp.setattr(mle_kernels, '_gibbs_ensemble_core', _recording_core)
            jxs.fit(
                X_perturbed,
                MLE(
                    sampler=Gibbs(n_samples=8, n_chains=4, burn_in=0, thinning=1),
                    solver=Optax.adam(0.05, max_steps=2),
                    persistent=False,
                    validate=True,
                ),
                key=jax.random.PRNGKey(403),
            )
            jxs.fit(
                X_perturbed,
                MLE(
                    sampler=Gibbs(n_samples=8, n_chains=4, burn_in=0, thinning=1),
                    solver=Optax.adam(0.05, max_steps=2, batch_size=32),
                    persistent=False,
                    validate=True,
                ),
                key=jax.random.PRNGKey(404),
            )

        assert len(seen_init_states) == 4
        for init_st in seen_init_states:
            assert init_st.dtype == jnp.int8
            assert jnp.all((init_st == 1) | (init_st == -1))

    def test_persistent_mle_burn_in_reuses_jit_cache_and_runs_single_burn_in(
        self, monkeypatch
    ):
        """Persistent MLE with burn_in=5 reuses JIT cache and avoids redundant pre-scan burn-in."""
        assert not hasattr(mle_mod, '_gibbs_advance')

        sampler = Gibbs(n_samples=_MLE_N_SAMPLES, n_chains=2, burn_in=5, thinning=1)
        initial = Ising.zeros(3)
        jxs.fit(
            _TINY_X,
            MLE(
                sampler=sampler,
                solver=Optax.adam(1e-3, max_steps=4),
                persistent=True,
                verbose=False,
            ),
            init_model=initial,
            key=jax.random.PRNGKey(410),
        )
        cache_size = mle_mod._mcmc_mle_scan._cached._cache_size()
        assert cache_size >= 1

        jit_calls = 0
        real_filter_jit = eqx.filter_jit

        def _counting_filter_jit(*args, **kwargs):
            nonlocal jit_calls
            jit_calls += 1
            return real_filter_jit(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(eqx, 'filter_jit', _counting_filter_jit)
            for idx, lr in enumerate((1e-3, 5e-3)):
                jxs.fit(
                    _TINY_X,
                    MLE(
                        sampler=sampler,
                        solver=Optax.adam(lr, max_steps=4),
                        persistent=True,
                        verbose=False,
                    ),
                    init_model=initial,
                    key=jax.random.PRNGKey(411 + idx),
                )
        assert jit_calls == 0
        assert mle_mod._mcmc_mle_scan._cached._cache_size() == cache_size

        # Exactly 1 call to _gibbs_ensemble_core per step (no extra pre-scan burn-in)
        real_core = mle_kernels._gibbs_ensemble_core
        burn_ins_seen: list[int] = []

        def _counting_core(
            model,
            init_states,
            chain_keys,
            is_clamped,
            beta,
            burn_in,
            *args,
            **kwargs,
        ):
            burn_ins_seen.append(int(burn_in))
            return real_core(
                model,
                init_states,
                chain_keys,
                is_clamped,
                beta,
                burn_in,
                *args,
                **kwargs,
            )

        n_steps = 4
        with monkeypatch.context() as mp, jax.disable_jit():
            mp.setattr(mle_kernels, '_gibbs_ensemble_core', _counting_core)
            res = jxs.fit(
                _TINY_X,
                MLE(
                    sampler=Gibbs(n_samples=8, n_chains=2, burn_in=5, thinning=1),
                    solver=Optax.adam(1e-2, max_steps=n_steps),
                    persistent=True,
                    verbose=False,
                ),
                init_model=initial,
                key=jax.random.PRNGKey(415),
            )
        assert res.n_steps == n_steps
        assert len(burn_ins_seen) == n_steps
        assert burn_ins_seen == [5] * n_steps

    def test_nce_fit_key_none_raises(self):
        """Fitting with NCE and key=None raises a clear ValueError."""
        with pytest.raises(ValueError, match='key'):
            jxs.fit(_TINY_X, NCE(solver=Optax.adam(max_steps=2)), key=None)  # type: ignore[arg-type]

    def test_nce_custom_python_noise_tol_casts_dtypes(self):
        """Custom Python noise with resample_noise=True and tol casts noise & log_probs to dtype."""

        class _TypedPythonNoise:
            def __init__(self, n_spins: int, out_dtype: jnp.dtype) -> None:
                self._n_spins = n_spins
                self._out_dtype = out_dtype
                self._log_p = jnp.asarray(-n_spins * jnp.log(2.0), dtype=out_dtype)

            def sample(self, n_samples: int, *, key: jnp.ndarray) -> jnp.ndarray:
                return (
                    2
                    * jax.random.bernoulli(key, 0.5, (n_samples, self._n_spins)).astype(
                        self._out_dtype
                    )
                    - 1
                ).astype(self._out_dtype)

            def log_prob(self, state: jnp.ndarray) -> jnp.ndarray:
                del state
                return self._log_p

        with jax.enable_x64():
            # float32 model with custom Python noise returning float64
            X_f32 = _TINY_X.astype(jnp.float32)
            res_f32 = jxs.fit(
                X_f32,
                NCE(
                    noise=_TypedPythonNoise(3, jnp.float64),
                    resample_noise=True,
                    solver=Optax.adam(1e-2, max_steps=6, tol=1e-6, patience=2),
                ),
                init_model=Ising.zeros(3, dtype=jnp.float32),
                key=jax.random.PRNGKey(420),
            )
            assert res_f32.model.J.dtype == jnp.float32
            assert res_f32.model.h.dtype == jnp.float32
            assert res_f32.log_z.dtype == jnp.float32
            assert res_f32.history is not None
            assert res_f32.history.dtype == jnp.float32
            assert jnp.all(jnp.isfinite(res_f32.history))

            # float64 model with custom Python noise returning float32 + tol early stopping
            X_f64 = _TINY_X.astype(jnp.float64)
            res_f64 = jxs.fit(
                X_f64,
                NCE(
                    noise=_TypedPythonNoise(3, jnp.float32),
                    resample_noise=True,
                    solver=Optax.adam(1e-2, max_steps=10, tol=1e3, patience=2),
                ),
                init_model=Ising.zeros(3, dtype=jnp.float64),
                key=jax.random.PRNGKey(421),
            )
            assert res_f64.model.J.dtype == jnp.float64
            assert res_f64.model.h.dtype == jnp.float64
            assert res_f64.log_z.dtype == jnp.float64
            assert res_f64.history is not None
            assert res_f64.history.dtype == jnp.float64
            assert res_f64.converged is True
            assert res_f64.n_steps == 2
            assert jnp.all(jnp.isfinite(res_f64.history))

    def test_nce_l1_penalty_uses_zero_subgradient_at_zero(self):
        """NCE with Penalty(l1=...) uses unbiased zero subgradient at zero parameters."""
        from jax_spin.inference.nce import _batched_log_prob, _nce_loss_from_log_probs
        from jax_spin.models import (
            Independent,
            default_filter_spec,
            default_penalty_filter_spec,
        )

        model = Ising(
            J=jnp.array(
                [[0.0, 0.3, 0.0], [0.3, 0.0, -0.2], [0.0, -0.2, 0.0]],
                dtype=jnp.float32,
            ),
            h=jnp.array([0.0, 0.15, -0.1], dtype=jnp.float32),
        )
        noise = Independent(jnp.zeros(3, dtype=jnp.float32))
        X_all = all_states(3).astype(jnp.float32)
        log_p = _batched_log_prob(noise, X_all)
        trainable, static = eqx.partition(model, default_filter_spec(model))
        log_z = jnp.asarray(3.0 * jnp.log(2.0), dtype=jnp.float32)
        l1_reg = 0.5

        for penalize_fields in (False, True):
            pen_spec = default_penalty_filter_spec(
                model, penalize_fields=penalize_fields
            )
            g0_model, g0_lz = eqx.filter_grad(_nce_loss_from_log_probs)(
                (trainable, log_z),
                static,
                pen_spec,
                X_all,
                log_p,
                X_all,
                log_p,
                1.0,
                0.0,
                0.0,
            )
            gl1_model, gl1_lz = eqx.filter_grad(_nce_loss_from_log_probs)(
                (trainable, log_z),
                static,
                pen_spec,
                X_all,
                log_p,
                X_all,
                log_p,
                1.0,
                l1_reg,
                0.0,
            )
            assert jnp.allclose(
                gl1_model.J - g0_model.J, l1_reg * jnp.sign(model.J), atol=1e-6
            )
            assert float(gl1_model.J[0, 2] - g0_model.J[0, 2]) == 0.0
            expected_dh = (
                l1_reg * jnp.sign(model.h)
                if penalize_fields
                else jnp.zeros_like(model.h)
            )
            assert jnp.allclose(gl1_model.h - g0_model.h, expected_dh, atol=1e-6)
            if penalize_fields:
                assert float(gl1_model.h[0] - g0_model.h[0]) == 0.0
            assert jnp.allclose(gl1_lz, g0_lz, atol=1e-6)

        # End-to-end check: exact uniform data == noise at Ising.zeros stays at zero (no negative drift)
        class _ExactUniformNoise:
            def sample(self, n_samples: int, *, key: jnp.ndarray) -> jnp.ndarray:
                del n_samples, key
                return X_all

            def log_prob(self, state: jnp.ndarray) -> jnp.ndarray:
                del state
                return jnp.asarray(-3.0 * jnp.log(2.0), dtype=jnp.float32)

        res = jxs.fit(
            X_all,
            NCE(
                noise=_ExactUniformNoise(),
                resample_noise=False,
                penalty=Penalty(l1=0.5, penalize_fields=True),
                solver=Optax.adam(0.05, max_steps=5),
            ),
            init_model=Ising.zeros(3),
            key=jax.random.PRNGKey(425),
        )
        assert jnp.allclose(res.model.J, 0.0, atol=1e-6)
        assert jnp.allclose(res.model.h, 0.0, atol=1e-6)
