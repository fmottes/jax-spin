"""Tests for analytic & closed-form inference methods and top-level fit() dispatch."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import jax_spin as jxs
from jax_spin.estimation import all_states, moments
from jax_spin.inference import (
    TAP,
    Bethe,
    FitResult,
    IndependentMLE,
    IndependentPair,
    MeanField,
    SessakMonasson,
)
from jax_spin.models import Independent, Ising
from jax_spin.stats import (
    covariance,
    denoise_covariance,
    magnetizations,
)


def _exact_samples(model: Ising, n_samples: int, key: jnp.ndarray) -> jnp.ndarray:
    """Draw exact i.i.d. Boltzmann samples from a small Ising model (float32)."""
    states = all_states(model.n_spins)
    probs = jax.nn.softmax(-eqx.filter_vmap(model.energy)(states))
    idx = jax.random.choice(key, states.shape[0], shape=(n_samples,), p=probs)
    return states[idx].astype(jnp.float32)


def _assert_closed_form_result(
    res: FitResult, expected_model_type: type = Ising
) -> None:
    """Verify the FitResult contract for closed-form estimators."""
    assert isinstance(res, FitResult)
    assert isinstance(res.model, expected_model_type)
    assert res.history is None
    assert res.metric is None
    assert res.converged is None
    assert res.n_steps == 0


@pytest.fixture(scope='module')
def mf_simple_data():
    """Generate simple synthetic data for Mean Field tests."""
    J_true = jnp.array([[0.0, -0.5], [-0.5, 0.0]])
    h_true = jnp.array([0.3, -0.3])
    model_true = Ising(J=J_true, h=h_true)
    X = _exact_samples(model_true, n_samples=1000, key=jax.random.PRNGKey(42))
    return X, model_true


@pytest.fixture(scope='module')
def tap_simple_data():
    """Generate simple synthetic data for TAP tests."""
    J_true = jnp.array([[0.0, -0.5], [-0.5, 0.0]])
    h_true = jnp.array([0.2, -0.2])
    model_true = Ising(J=J_true, h=h_true)
    X = _exact_samples(model_true, n_samples=1000, key=jax.random.PRNGKey(42))
    return X, model_true


@pytest.fixture(scope='module')
def ip_simple_data():
    """Generate simple synthetic data for Independent Pair tests."""
    J_true = jnp.array([[0.0, -0.4, 0.0], [-0.4, 0.0, -0.4], [0.0, -0.4, 0.0]])
    h_true = jnp.array([0.1, 0.0, -0.1])
    model_true = Ising(J=J_true, h=h_true)
    X = _exact_samples(model_true, n_samples=1000, key=jax.random.PRNGKey(42))
    return X, model_true


@pytest.fixture(scope='module')
def comparison_data():
    """Generate data for comparing analytic methods."""
    n = 4
    key = jax.random.PRNGKey(777)
    key, subkey = jax.random.split(key)
    J_true = jax.random.normal(subkey, (n, n)) * 0.3
    J_true = (J_true + J_true.T) / 2
    J_true = J_true.at[jnp.diag_indices(n)].set(0)
    key, subkey = jax.random.split(key)
    h_true = jax.random.normal(subkey, (n,)) * 0.2
    model_true = Ising(J=J_true, h=h_true)
    key, subkey = jax.random.split(key)
    X = _exact_samples(model_true, n_samples=1000, key=subkey)
    return X, model_true


class TestMeanField:
    """Test suite for Mean Field inference."""

    def test_basic_functionality(self, mf_simple_data):
        """Test that MF runs without errors and returns a closed-form FitResult."""
        X, _ = mf_simple_data
        res = jxs.fit(X, MeanField())
        _assert_closed_form_result(res)
        model = res.model

        assert model.n_spins == 2
        assert model.J.shape == (2, 2)
        assert model.h.shape == (2,)

    def test_j_is_symmetric(self, mf_simple_data):
        """Test that inferred J is symmetric."""
        X, _ = mf_simple_data
        model = jxs.fit(X, MeanField()).model

        assert jnp.allclose(model.J, model.J.T), 'J should be symmetric'

    def test_j_diagonal_is_zero(self, mf_simple_data):
        """Test that J has zero diagonal."""
        X, _ = mf_simple_data
        model = jxs.fit(X, MeanField()).model

        assert jnp.allclose(jnp.diag(model.J), 0.0), 'J diagonal should be zero'

    def test_parameter_recovery(self, mf_simple_data):
        """Test that MF recovers parameters approximately."""
        X, model_true = mf_simple_data
        model_inferred = jxs.fit(X, MeanField()).model

        # MF underestimates couplings, but should get signs right
        J_corr = jnp.corrcoef(model_true.J.flatten(), model_inferred.J.flatten())[0, 1]
        assert J_corr > 0.5, f'J correlation should be positive, got {J_corr}'

    def test_regularization(self, mf_simple_data):
        """Test covariance ridge damping effect."""
        X, _ = mf_simple_data

        model_noreg = jxs.fit(X, MeanField(ridge=0.0)).model
        model_reg = jxs.fit(X, MeanField(ridge=0.1)).model

        # Ridge damping should reduce coupling magnitudes
        norm_noreg = jnp.linalg.norm(model_noreg.J)
        norm_reg = jnp.linalg.norm(model_reg.J)

        assert norm_reg < norm_noreg, 'Ridge damping should reduce J norm'

    def test_validation_errors(self):
        """Test that validation catches invalid data."""
        # Non-binary data
        X_bad = jnp.array([[0.5, 0.3], [0.1, -0.2]])

        with pytest.raises(ValueError, match='binary spins'):
            jxs.fit(X_bad, MeanField(validate=True))

    def test_skip_validation(self):
        """Test that validation can be skipped."""
        X = jnp.array([[1, -1], [-1, 1], [1, 1], [-1, -1]], dtype=jnp.float32)

        res = jxs.fit(X, MeanField(validate=False))
        _assert_closed_form_result(res)

    def test_extreme_magnetizations(self):
        """Test handling of extreme magnetizations."""
        # Data with one spin always +1
        X = jnp.array([[1, 1], [1, -1], [1, 1], [1, -1]], dtype=jnp.float32)

        # Should not crash due to arctanh(1)
        model = jxs.fit(X, MeanField()).model
        assert jnp.all(jnp.isfinite(model.h))

    def test_no_correlations(self):
        """Test on uncorrelated data."""
        # Independent spins (N=4 reuses 4x4 inv shape with comparison_data)
        key = jax.random.PRNGKey(123)
        X = 2 * jax.random.bernoulli(key, p=0.5, shape=(100, 4)).astype(jnp.float32) - 1

        model = jxs.fit(X, MeanField()).model

        # J should be small (close to zero) for independent spins
        assert jnp.max(jnp.abs(model.J)) < 1.0


class TestTAP:
    """Test suite for TAP inference."""

    def test_basic_functionality(self, tap_simple_data):
        """Test that TAP runs without errors and returns a closed-form FitResult."""
        X, _ = tap_simple_data
        res = jxs.fit(X, TAP())
        _assert_closed_form_result(res)
        model = res.model

        assert model.n_spins == 2
        assert jnp.all(jnp.isfinite(model.J))
        assert jnp.all(jnp.isfinite(model.h))

    def test_j_properties(self, tap_simple_data):
        """Test J matrix properties."""
        X, _ = tap_simple_data
        model = jxs.fit(X, TAP()).model

        # Symmetric
        assert jnp.allclose(model.J, model.J.T)
        # Zero diagonal
        assert jnp.allclose(jnp.diag(model.J), 0.0)

    def test_tap_vs_mf(self, tap_simple_data):
        """Test that TAP differs from MF in both J (quadratic correction) and h (Onsager term)."""
        X, model_true = tap_simple_data

        model_mf = jxs.fit(X, MeanField()).model
        model_tap = jxs.fit(X, TAP()).model

        # With nonzero magnetizations, TAP quadratic J differs from MF J = -C^-1
        assert not jnp.allclose(model_mf.J, model_tap.J, atol=1e-4)
        # TAP coupling should be closer to the true coupling than MF here
        assert jnp.abs(model_tap.J[0, 1] - model_true.J[0, 1]) < jnp.abs(
            model_mf.J[0, 1] - model_true.J[0, 1]
        )
        # h also differs due to Onsager reaction term and updated J
        assert not jnp.allclose(model_mf.h, model_tap.h, atol=1e-4)

    def test_tap_quadratic_couplings_nonzero_fields(self):
        """TAP solves -(C^-1)_ij = J_ij + 2 m_i m_j J_ij^2 with nonzero fields, and matches MF at m=0."""
        J_true = jnp.array([[0.0, 0.4, -0.3], [0.4, 0.0, 0.35], [-0.3, 0.35, 0.0]])
        h_true = jnp.array([0.4, -0.3, 0.25])
        model_true = Ising(J=J_true, h=h_true)
        X = _exact_samples(model_true, n_samples=2000, key=jax.random.PRNGKey(101))

        ridge = 1e-8
        model_tap = jxs.fit(X, TAP(ridge=ridge)).model
        m = magnetizations(X)
        C = covariance(X)
        K = jnp.linalg.inv(C + ridge * jnp.eye(3, dtype=C.dtype))
        off = ~jnp.eye(3, dtype=bool)
        # Verify exact TAP quadratic residual: J_ij + 2 m_i m_j J_ij^2 == -K_ij
        lhs = model_tap.J + 2.0 * jnp.outer(m, m) * (model_tap.J**2)
        assert jnp.allclose(lhs[off], -K[off], atol=1e-5)

        # Spin-flip-symmetric data (m == 0): TAP reduces identically to MF
        X_sym = jnp.concatenate([X, -X], axis=0)
        assert jnp.allclose(
            jxs.fit(X_sym, TAP()).model.J,
            jxs.fit(X_sym, MeanField()).model.J,
            atol=1e-6,
        )
        assert jnp.allclose(
            jxs.fit(X_sym, TAP()).model.h,
            jxs.fit(X_sym, MeanField()).model.h,
            atol=1e-6,
        )

    def test_tap_negative_discriminant_raises(self):
        """TAP.fit raises ValueError when 1 - 8 m_i m_j (C^-1)_ij < 0."""
        # Strong antiferromagnet + uniform positive field gives m_i m_j > 0 and K_ij > 0
        n = 3
        J = -2.0 * (jnp.ones((n, n)) - jnp.eye(n))
        h = 1.5 * jnp.ones(n)
        X = _exact_samples(Ising(J=J, h=h), n_samples=1000, key=jax.random.PRNGKey(12))
        with pytest.raises(ValueError, match='TAP'):
            jxs.fit(X, TAP())

    def test_deterministic(self, tap_simple_data):
        """Test that TAP is deterministic (no iteration randomness)."""
        X, _ = tap_simple_data

        model_1 = jxs.fit(X, TAP()).model
        model_2 = jxs.fit(X, TAP()).model

        assert jnp.allclose(model_1.J, model_2.J)
        assert jnp.allclose(model_1.h, model_2.h)

    def test_validation(self):
        """Test input validation."""
        X_bad = jnp.array([[0.0, 0.5], [0.3, -0.7]])

        with pytest.raises(ValueError, match='binary'):
            jxs.fit(X_bad, TAP(validate=True))

    def test_regularization(self, tap_simple_data):
        """Test covariance ridge damping effect on J."""
        X, _ = tap_simple_data

        model_noreg = jxs.fit(X, TAP(ridge=0.0)).model
        model_reg = jxs.fit(X, TAP(ridge=0.1)).model

        assert not jnp.allclose(model_noreg.J, model_reg.J)


class TestIndependentPair:
    """Test suite for Independent Pair inference."""

    def test_basic_functionality(self, ip_simple_data):
        """Test that IP runs without errors and returns a closed-form FitResult."""
        X, _ = ip_simple_data
        res = jxs.fit(X, IndependentPair())
        _assert_closed_form_result(res)
        model = res.model

        assert model.n_spins == 3
        assert jnp.all(jnp.isfinite(model.J))
        assert jnp.all(jnp.isfinite(model.h))

    def test_j_properties(self, ip_simple_data):
        """Test J matrix properties."""
        X, _ = ip_simple_data
        model = jxs.fit(X, IndependentPair()).model

        assert jnp.allclose(model.J, model.J.T)
        assert jnp.allclose(jnp.diag(model.J), 0.0)

    def test_parameter_recovery(self, ip_simple_data):
        """Test parameter recovery from synthetic data."""
        X, model_true = ip_simple_data
        model_inferred = jxs.fit(X, IndependentPair()).model

        J_true_flat = model_true.J[jnp.triu_indices(3, k=1)]
        J_inf_flat = model_inferred.J[jnp.triu_indices(3, k=1)]

        corr = jnp.corrcoef(J_true_flat, J_inf_flat)[0, 1]
        assert corr > 0.3, f'J correlation should be positive, got {corr}'

    def test_isolated_pairs(self):
        """Test on truly independent pairs."""
        key = jax.random.PRNGKey(99)
        key1, key2 = jax.random.split(key)

        J1 = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        h1 = jnp.zeros(2)
        X1 = _exact_samples(Ising(J=J1, h=h1), n_samples=1000, key=key1)

        J2 = jnp.array([[0.0, 1.0], [1.0, 0.0]])
        h2 = jnp.zeros(2)
        X2 = _exact_samples(Ising(J=J2, h=h2), n_samples=1000, key=key2)

        X = jnp.concatenate([X1, X2], axis=1)
        model = jxs.fit(X, IndependentPair()).model

        assert jnp.abs(model.J[0, 1]) > 0.3  # Within pair 1
        assert jnp.abs(model.J[2, 3]) > 0.3  # Within pair 2
        assert jnp.abs(model.J[0, 2]) < 0.2  # Between pairs

    def test_perfect_correlation(self):
        """Test handling of perfect correlation."""
        X = jnp.array([[1, 1], [1, 1], [-1, -1], [-1, -1]], dtype=jnp.float32)

        model = jxs.fit(X, IndependentPair()).model
        assert jnp.all(jnp.isfinite(model.J))
        assert jnp.all(jnp.isfinite(model.h))

    def test_perfect_anticorrelation(self):
        """Test handling of perfect anticorrelation."""
        X = jnp.array([[1, -1], [-1, 1], [1, -1], [-1, 1]], dtype=jnp.float32)

        model = jxs.fit(X, IndependentPair()).model
        assert jnp.all(jnp.isfinite(model.J))
        assert model.J[0, 1] < -0.5

    def test_validation(self):
        """Test input validation."""
        X_bad = jnp.array([[0.0, 0.5], [0.3, -0.7]])

        with pytest.raises(ValueError, match='binary'):
            jxs.fit(X_bad, IndependentPair(validate=True))

    def test_invalid_probabilities_error(self):
        """Test that extreme cases remain finite with probability floor clipping."""
        X = jnp.array(
            [[1, 1, 1], [1, 1, 1], [1, 1, 1], [-1, -1, -1]], dtype=jnp.float32
        )

        res = jxs.fit(X, IndependentPair())
        _assert_closed_form_result(res)

    def test_independent_pair_frozen_spin_finite(self):
        """A frozen (constant) spin must not produce infinite fields (float32 clip bug)."""
        key = jax.random.PRNGKey(0)
        X = 2 * jax.random.bernoulli(key, p=0.5, shape=(200, 4)).astype(jnp.float32) - 1
        X = X.at[:, 1].set(1.0)  # frozen spin
        model = jxs.fit(X, IndependentPair()).model
        assert jnp.all(jnp.isfinite(model.h))
        assert jnp.all(jnp.isfinite(model.J))


class TestMethodComparison:
    """Compare different analytic methods."""

    def test_all_methods_run(self, comparison_data):
        """Test that all five analytic methods produce valid FitResults."""
        X, _ = comparison_data

        results = [
            jxs.fit(X, MeanField()),
            jxs.fit(X, TAP()),
            jxs.fit(X, IndependentPair()),
            jxs.fit(X, SessakMonasson()),
            jxs.fit(X, Bethe()),
        ]

        for res in results:
            _assert_closed_form_result(res)
            assert jnp.all(jnp.isfinite(res.model.J))
            assert jnp.all(jnp.isfinite(res.model.h))

    def test_methods_produce_different_results(self, comparison_data):
        """Test that different methods give different estimates."""
        X, _ = comparison_data

        model_mf = jxs.fit(X, MeanField()).model
        model_tap = jxs.fit(X, TAP()).model
        model_ip = jxs.fit(X, IndependentPair()).model

        # MF, TAP (quadratic couplings), and IP should all differ when m != 0
        assert not jnp.allclose(model_mf.J, model_tap.J, atol=1e-5)
        assert not jnp.allclose(model_mf.J, model_ip.J, atol=1e-10)

    def test_coupling_recovery(self, comparison_data):
        """Test that analytic methods recover couplings with finite bounded MSE."""
        X, model_true = comparison_data

        model_mf = jxs.fit(X, MeanField()).model
        model_tap = jxs.fit(X, TAP()).model
        model_ip = jxs.fit(X, IndependentPair()).model

        mse_mf = jnp.mean((model_mf.J - model_true.J) ** 2)
        mse_tap = jnp.mean((model_tap.J - model_true.J) ** 2)
        mse_ip = jnp.mean((model_ip.J - model_true.J) ** 2)

        assert jnp.isfinite(mse_mf) and mse_mf < 1.0
        assert jnp.isfinite(mse_tap) and mse_tap < 1.0
        assert jnp.isfinite(mse_ip) and mse_ip < 1.0


class TestEdgeCases:
    """Test edge cases and special scenarios."""

    def test_single_spin(self):
        """Test methods on trivial 1-spin system."""
        X = jnp.array([[1], [1], [1], [-1], [1]], dtype=jnp.float32)

        models = [
            jxs.fit(X, MeanField()).model,
            jxs.fit(X, TAP()).model,
            jxs.fit(X, IndependentPair()).model,
            jxs.fit(X, SessakMonasson()).model,
            jxs.fit(X, Bethe()).model,
        ]

        for model in models:
            assert model.n_spins == 1
            assert model.J.shape == (1, 1)
            assert model.J[0, 0] == 0

    def test_two_spins(self):
        """Test on minimal 2-spin system."""
        X = jnp.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=jnp.float32)

        for est in (MeanField(), TAP(), IndependentPair(), SessakMonasson(), Bethe()):
            res = jxs.fit(X, est)
            _assert_closed_form_result(res)
            assert res.model.n_spins == 2

    def test_all_same_state(self):
        """Test when all samples are identical."""
        X = jnp.array([[1, -1, 1, -1]] * 10, dtype=jnp.float32)

        res = jxs.fit(X, MeanField())
        _assert_closed_form_result(res)

    def test_large_system(self):
        """Test on larger system (performance check)."""
        n = 20
        key = jax.random.PRNGKey(888)
        X = 2 * jax.random.bernoulli(key, p=0.5, shape=(200, n)).astype(jnp.float32) - 1

        model = jxs.fit(X, MeanField()).model
        assert model.n_spins == n

    def test_insufficient_samples(self):
        """Test behavior with very few samples (underdetermined with ridge damping)."""
        X = jnp.array([[1, -1, 1, -1], [1, 1, -1, -1]], dtype=jnp.float32)

        res = jxs.fit(X, MeanField(ridge=0.1))
        _assert_closed_form_result(res)
        assert jnp.all(jnp.isfinite(res.model.J))
        assert jnp.all(jnp.isfinite(res.model.h))


class TestSessakMonasson:
    def _sample_data(self, J, h, n_samples=2000, seed=0):
        model = Ising(J=J, h=h)
        return _exact_samples(model, n_samples=n_samples, key=jax.random.PRNGKey(seed))

    def test_two_spins_reduces_to_independent_pair(self):
        """For n_spins=2 the nMF term cancels the loop term exactly: SM == IP."""
        X = self._sample_data(
            J=jnp.array([[0.0, 0.8], [0.8, 0.0]]),
            h=jnp.array([0.3, -0.2]),
            n_samples=1000,
        )
        J_sm = jxs.fit(X, SessakMonasson()).model.J
        J_ip = jxs.fit(X, IndependentPair()).model.J
        assert jnp.allclose(J_sm[0, 1], J_ip[0, 1], atol=1e-4)

    def test_weak_coupling_recovery(self):
        """In the weak-coupling regime SM must recover the true couplings."""
        n = 6
        key = jax.random.PRNGKey(3)
        J_true = 0.15 * jax.random.normal(key, (n, n))
        J_true = (J_true + J_true.T) / 2
        J_true = J_true.at[jnp.diag_indices(n)].set(0.0)
        X = self._sample_data(J_true, jnp.zeros(n), n_samples=2000, seed=4)
        J_sm = jxs.fit(X, SessakMonasson()).model.J
        off = ~jnp.eye(n, dtype=bool)
        assert jnp.max(jnp.abs(J_sm[off] - J_true[off])) < 0.15

    def test_invariants(self):
        n = 6
        J_chain = jnp.zeros((n, n))
        for i in range(n - 1):
            J_chain = J_chain.at[i, i + 1].set(0.5).at[i + 1, i].set(0.5)
        X = self._sample_data(
            J=J_chain,
            h=jnp.array([0.1, 0.0, -0.1, 0.05, -0.05, 0.0]),
            n_samples=2000,
        )
        res = jxs.fit(X, SessakMonasson())
        _assert_closed_form_result(res)
        model = res.model
        assert jnp.allclose(model.J, model.J.T, atol=1e-5)
        assert jnp.allclose(jnp.diag(model.J), 0.0)
        assert jnp.all(jnp.isfinite(model.J)) and jnp.all(jnp.isfinite(model.h))

    def test_frozen_spin_finite(self):
        key = jax.random.PRNGKey(5)
        X = 2 * jax.random.bernoulli(key, p=0.5, shape=(500, 4)).astype(jnp.float32) - 1
        X = X.at[:, 2].set(1.0)
        model = jxs.fit(X, SessakMonasson()).model
        assert jnp.all(jnp.isfinite(model.J)) and jnp.all(jnp.isfinite(model.h))

    def test_denoise_via_fit_moments(self):
        """Explicit covariance denoising via stats.denoise_covariance + fit_moments."""
        key = jax.random.PRNGKey(6)
        # Reuses 6x6 eigh/inv shape with TestBethe.test_invariants_and_denoise
        X = 2 * jax.random.bernoulli(key, p=0.5, shape=(30, 6)).astype(jnp.float32) - 1
        m = magnetizations(X)
        C_dn = denoise_covariance(covariance(X), n_samples=X.shape[0])
        res_dn = jxs.inference.fit_moments(
            SessakMonasson(validate=False), magnetizations=m, covariance=C_dn
        )
        res_raw = jxs.fit(X, SessakMonasson())
        _assert_closed_form_result(res_dn)
        assert jnp.all(jnp.isfinite(res_dn.model.J)) and jnp.all(
            jnp.isfinite(res_dn.model.h)
        )
        assert not jnp.allclose(res_dn.model.J, res_raw.model.J)


class TestBethe:
    def _sample_data(self, J, h, n_samples=2000, seed=0):
        model = Ising(J=J, h=h)
        return _exact_samples(model, n_samples=n_samples, key=jax.random.PRNGKey(seed))

    def test_zero_magnetization_closed_form(self):
        """With exactly zero empirical magnetizations, J must equal -0.5*arcsinh(2*(C^-1))
        and h must be exactly zero (deterministic reduction of RT12 eq. 34/17)."""
        n = 6
        key = jax.random.PRNGKey(7)
        J_true = 0.4 * jax.random.normal(key, (n, n))
        J_true = (J_true + J_true.T) / 2
        J_true = J_true.at[jnp.diag_indices(n)].set(0.0)
        X = self._sample_data(J_true, jnp.zeros(n), n_samples=1000, seed=8)
        X_sym = jnp.concatenate(
            [X, -X]
        )  # spin-flip symmetrization: shape (2000, 6), m == 0

        res = jxs.fit(X_sym, Bethe())
        _assert_closed_form_result(res)
        model = res.model

        C_reg = jnp.cov(X_sym.T, bias=True) + 1e-8 * jnp.eye(n)
        K = jnp.linalg.inv(C_reg)
        expected_J = -0.5 * jnp.arcsinh(2 * K)
        expected_J = expected_J.at[jnp.diag_indices(n)].set(0.0)
        assert jnp.allclose(model.J, (expected_J + expected_J.T) / 2, atol=1e-5)
        assert jnp.allclose(model.h, 0.0, atol=1e-5)

    def test_exact_on_tree(self):
        """Bethe is exact on trees: on a chain it must beat Mean Field."""
        n = 6
        J_true = jnp.zeros((n, n))
        for i in range(n - 1):
            J_true = J_true.at[i, i + 1].set(0.7).at[i + 1, i].set(0.7)
        X = self._sample_data(J_true, jnp.zeros(n), n_samples=2000, seed=9)
        off = ~jnp.eye(n, dtype=bool)
        err_bethe = jnp.max(jnp.abs(jxs.fit(X, Bethe()).model.J[off] - J_true[off]))
        err_mf = jnp.max(jnp.abs(jxs.fit(X, MeanField()).model.J[off] - J_true[off]))
        assert err_bethe < err_mf
        assert err_bethe < 0.2

    def test_weak_coupling_matches_mean_field(self):
        n = 6
        key = jax.random.PRNGKey(10)
        J_true = 0.1 * jax.random.normal(key, (n, n))
        J_true = (J_true + J_true.T) / 2
        J_true = J_true.at[jnp.diag_indices(n)].set(0.0)
        X = self._sample_data(J_true, jnp.zeros(n), n_samples=2000, seed=11)
        off = ~jnp.eye(n, dtype=bool)
        assert (
            jnp.max(
                jnp.abs(
                    jxs.fit(X, Bethe()).model.J[off]
                    - jxs.fit(X, MeanField()).model.J[off]
                )
            )
            < 0.05
        )

    def test_no_real_solution_raises(self):
        """Strong antiferromagnet + field: Bethe discriminant < 0 (RT12 App. A);
        exact-statistics discriminant for this model is ~ -33, far from sampling noise."""
        n = 3
        J = -2.0 * (jnp.ones((n, n)) - jnp.eye(n))
        h = 1.5 * jnp.ones(n)
        X = self._sample_data(J, h, n_samples=1000, seed=12)
        with pytest.raises(ValueError, match='Bethe'):
            jxs.fit(X, Bethe())

    def test_invariants_and_denoise(self):
        n = 6
        J_chain = jnp.zeros((n, n))
        for i in range(n - 1):
            J_chain = J_chain.at[i, i + 1].set(0.4).at[i + 1, i].set(0.4)
        X = self._sample_data(
            J=J_chain,
            h=jnp.array([0.1, 0.0, -0.1, 0.05, -0.05, 0.0]),
            n_samples=2000,
        )
        model = jxs.fit(X, Bethe()).model
        assert jnp.allclose(model.J, model.J.T, atol=1e-5)
        assert jnp.allclose(jnp.diag(model.J), 0.0)
        assert jnp.all(jnp.isfinite(model.J)) and jnp.all(jnp.isfinite(model.h))

        X_noisy = self._sample_data(J_chain, jnp.zeros(n), n_samples=200, seed=0)
        model_raw = jxs.fit(X_noisy, Bethe()).model
        m_noisy = magnetizations(X_noisy)
        C_dn = denoise_covariance(covariance(X_noisy), n_samples=X_noisy.shape[0])
        model_dn = jxs.inference.fit_moments(
            Bethe(validate=False), magnetizations=m_noisy, covariance=C_dn
        ).model
        assert jnp.all(jnp.isfinite(model_dn.J)) and jnp.all(jnp.isfinite(model_dn.h))
        assert not jnp.allclose(model_dn.J, model_raw.J)

        # Verify ridge parameter works on Sessak-Monasson and Bethe too
        model_sm_ridge = jxs.fit(X_noisy, SessakMonasson(ridge=0.1)).model
        model_ba_ridge = jxs.fit(X_noisy, Bethe(ridge=0.1)).model
        assert not jnp.allclose(
            model_sm_ridge.J, jxs.fit(X_noisy, SessakMonasson(ridge=1e-8)).model.J
        )
        assert not jnp.allclose(model_ba_ridge.J, model_raw.J)

    def test_float32_exact_two_spin_tree_nonzero_field(self):
        """Rationalized Bethe recovers exact 2-spin tree J and h in float32 without cancellation."""
        J_true = jnp.array([[0.0, 0.5], [0.5, 0.0]], dtype=jnp.float32)
        h_true = jnp.array([0.0, 0.6], dtype=jnp.float32)
        true_model = Ising(J=J_true, h=h_true)

        m_exact, corr_exact = moments(true_model)
        m_exact = m_exact.astype(jnp.float32)
        C_exact = (corr_exact - jnp.outer(m_exact, m_exact)).astype(jnp.float32)

        inferred = jxs.inference.fit_moments(
            Bethe(ridge=0.0), magnetizations=m_exact, covariance=C_exact
        ).model
        assert jnp.allclose(inferred.J, J_true, atol=1e-5)
        assert jnp.allclose(inferred.h, h_true, atol=1e-5)

    def test_float32_nearly_independent_spins_no_cancellation(self):
        """Rationalized Bethe avoids float32 cancellation for tiny correlations and frozen spins."""
        m = jnp.array([0.5, 0.5], dtype=jnp.float32)
        var = 1.0 - m**2
        for c12 in (0.0, 1e-10, 1e-8, 1e-6):
            C = jnp.array([[var[0], c12], [c12, var[1]]], dtype=jnp.float32)
            inferred = jxs.inference.fit_moments(
                Bethe(ridge=0.0), magnetizations=m, covariance=C
            ).model
            assert jnp.all(jnp.isfinite(inferred.J))
            assert jnp.all(jnp.isfinite(inferred.h))
            assert float(jnp.abs(inferred.J[0, 1])) < 1e-5
            assert jnp.allclose(inferred.h, jnp.arctanh(m), atol=1e-5)

        # Frozen spins (m = ±1) must stay finite with zero NaNs
        X_frozen = jnp.array(
            [[1.0, -1.0], [1.0, -1.0], [1.0, -1.0], [1.0, -1.0]], dtype=jnp.float32
        )
        model_frozen = jxs.fit(X_frozen, Bethe()).model
        assert jnp.all(jnp.isfinite(model_frozen.J))
        assert jnp.all(jnp.isfinite(model_frozen.h))


def test_ip_and_sm_high_field_independent_and_frozen_spins():
    """IP and SM avoid float32 cancellation on high-field independent and frozen spins."""
    # High-field independent spins (m = 0.9999, C_01 = 0 -> true J = 0)
    m_hi = jnp.array([0.9999, 0.9999], dtype=jnp.float32)
    C_hi = jnp.diag(1.0 - m_hi**2)
    ip_hi = jxs.inference.fit_moments(
        IndependentPair(), magnetizations=m_hi, covariance=C_hi
    ).model
    sm_hi = jxs.inference.fit_moments(
        SessakMonasson(ridge=1e-8), magnetizations=m_hi, covariance=C_hi
    ).model
    assert float(jnp.abs(ip_hi.J[0, 1])) <= 6e-8
    assert float(jnp.abs(sm_hi.J[0, 1])) <= 6e-8

    # Frozen spins (C == 0 identically) must give exact zero couplings
    X_frozen = jnp.ones((10, 3), dtype=jnp.float32)
    ip_fr = jxs.fit(X_frozen, IndependentPair()).model
    sm_fr = jxs.fit(X_frozen, SessakMonasson()).model
    assert jnp.array_equal(ip_fr.J, jnp.zeros((3, 3), dtype=jnp.float32))
    assert jnp.array_equal(sm_fr.J, jnp.zeros((3, 3), dtype=jnp.float32))
    assert jnp.all(jnp.isfinite(ip_fr.h)) and jnp.all(jnp.isfinite(sm_fr.h))


def test_mean_field_collinear_float32_raises():
    """MeanField.fit raises ValueError when collinear float32 covariance yields non-finite J."""
    X_col = jnp.array(
        [[1.0, 1.0], [-1.0, -1.0], [1.0, 1.0], [-1.0, -1.0]],
        dtype=jnp.float32,
    )
    with pytest.raises(ValueError, match='ridge'):
        jxs.fit(X_col, MeanField())


class TestFitMomentsAndConfigValidation:
    """Tests for fit_moments(m, C) equivalence, validation, and estimator config checks."""

    def test_fit_moments_matches_fit(self, comparison_data):
        """Calling fit_moments(m, C) with empirical moments matches fit(X) for all five estimators."""
        X, _ = comparison_data
        m = magnetizations(X)
        C = covariance(X)

        for est in (MeanField(), TAP(), IndependentPair(), SessakMonasson(), Bethe()):
            res_x = jxs.fit(X, est)
            res_mc = jxs.inference.fit_moments(est, magnetizations=m, covariance=C)
            _assert_closed_form_result(res_mc)
            assert jnp.allclose(res_mc.model.J, res_x.model.J, atol=1e-6)
            assert jnp.allclose(res_mc.model.h, res_x.model.h, atol=1e-6)

    def test_fit_moments_validation_errors(self):
        """fit_moments validates shapes, real numeric dtypes, and finiteness."""
        est = MeanField()
        # Non-1D or empty m
        with pytest.raises(ValueError, match='1D'):
            jxs.inference.fit_moments(
                est, magnetizations=jnp.zeros((2, 2)), covariance=jnp.eye(2)
            )
        with pytest.raises(ValueError, match='1D'):
            jxs.inference.fit_moments(
                est, magnetizations=jnp.zeros((0,)), covariance=jnp.zeros((0, 0))
            )

        # Mismatched or non-2D C
        with pytest.raises(ValueError, match='shape'):
            jxs.inference.fit_moments(
                est, magnetizations=jnp.zeros((3,)), covariance=jnp.eye(2)
            )
        with pytest.raises(ValueError, match='shape'):
            jxs.inference.fit_moments(
                est, magnetizations=jnp.zeros((2,)), covariance=jnp.zeros((2,))
            )

        # Bool or complex dtypes
        with pytest.raises(ValueError, match='real numeric'):
            jxs.inference.fit_moments(
                est, magnetizations=jnp.array([True, False]), covariance=jnp.eye(2)
            )
        with pytest.raises(ValueError, match='real numeric'):
            jxs.inference.fit_moments(
                est, magnetizations=jnp.zeros(2), covariance=jnp.eye(2, dtype=bool)
            )
        with pytest.raises(ValueError, match='real numeric'):
            jxs.inference.fit_moments(
                est,
                magnetizations=jnp.array([1.0 + 0j, 0.0 + 0j]),
                covariance=jnp.eye(2),
            )
        with pytest.raises(ValueError, match='real numeric'):
            jxs.inference.fit_moments(
                est,
                magnetizations=jnp.zeros(2),
                covariance=jnp.eye(2, dtype=jnp.complex64),
            )

        # Non-finite m or C when validate=True
        with pytest.raises(ValueError, match='finite'):
            jxs.inference.fit_moments(
                est,
                magnetizations=jnp.array([0.0, float('nan')]),
                covariance=jnp.eye(2),
            )
        with pytest.raises(ValueError, match='finite'):
            jxs.inference.fit_moments(
                est,
                magnetizations=jnp.zeros(2),
                covariance=jnp.array([[1.0, float('inf')], [0.0, 1.0]]),
            )

    def test_estimator_config_validation(self):
        """Analytic estimators validate ridge and validate flags at construction time."""
        for cls in (MeanField, TAP, SessakMonasson, Bethe):
            for bad_ridge in (-0.1, float('nan'), float('inf'), True):
                with pytest.raises(ValueError, match='ridge'):
                    cls(ridge=bad_ridge)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match='validate'):
                cls(validate='yes')  # type: ignore[arg-type]

        with pytest.raises(TypeError, match='validate'):
            IndependentPair(validate=1)  # type: ignore[arg-type]


class TestIndependentMLE:
    """Test suite for IndependentMLE closed-form estimator."""

    def test_basic_recovery_and_fit_result_contract(self):
        """IndependentMLE returns FitResult[Independent] and recovers fields accurately."""
        h_true = jnp.array([0.6, -0.4, 0.0, 0.25], dtype=jnp.float32)
        p_plus = jax.nn.sigmoid(2.0 * h_true)
        X = 2.0 * jax.random.bernoulli(jax.random.key(7), p_plus, shape=(4000, 4)) - 1.0

        res = jxs.fit(X, IndependentMLE())
        _assert_closed_form_result(res, expected_model_type=Independent)
        assert res.model.n_spins == 4
        assert jnp.allclose(res.model.h, h_true, atol=0.08)

    def test_exact_formula_and_laplace_smoothing(self):
        """Exact closed-form h_i = 0.5 * log(p_i / (1 - p_i)) with and without pseudocount."""
        # 3 of 4 samples are +1 on spin 0, 1 of 4 on spin 1
        X = jnp.array(
            [[1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, -1.0]],
            dtype=jnp.float32,
        )

        # Unsmoothed (pseudocount=0.0): p = [0.75, 0.25] -> h = arctanh([0.5, -0.5])
        res_unsmoothed = jxs.fit(X, IndependentMLE(pseudocount=0.0))
        expected_unsmoothed = jnp.arctanh(jnp.array([0.5, -0.5], dtype=jnp.float32))
        assert jnp.allclose(res_unsmoothed.model.h, expected_unsmoothed, atol=1e-6)

        # Default Laplace smoothing (pseudocount=1.0): p = [4/6, 2/6]
        res_smoothed = jxs.fit(X, IndependentMLE(pseudocount=1.0))
        p_sm = jnp.array([4.0 / 6.0, 2.0 / 6.0], dtype=jnp.float32)
        expected_smoothed = 0.5 * (jnp.log(p_sm) - jnp.log1p(-p_sm))
        assert jnp.allclose(res_smoothed.model.h, expected_smoothed, atol=1e-6)
        assert float(jnp.linalg.norm(res_smoothed.model.h)) < float(
            jnp.linalg.norm(res_unsmoothed.model.h)
        )

    def test_saturated_spin_with_and_without_pseudocount(self):
        """Saturated spins stay finite with pseudocount > 0 and raise with pseudocount=0.0."""
        X_sat = jnp.array([[1.0, -1.0], [1.0, 1.0], [1.0, -1.0]], dtype=jnp.float32)

        res_ok = jxs.fit(X_sat, IndependentMLE(pseudocount=1.0))
        assert jnp.all(jnp.isfinite(res_ok.model.h))
        assert float(res_ok.model.h[0]) > 0.0

        with pytest.raises(ValueError, match='pseudocount'):
            jxs.fit(X_sat, IndependentMLE(pseudocount=0.0))

    def test_validation_and_config_errors(self):
        """IndependentMLE validates config parameters, shapes, and spin values."""
        for bad_pc in (-0.5, float('nan'), float('inf'), True):
            with pytest.raises(ValueError, match='pseudocount'):
                IndependentMLE(pseudocount=bad_pc)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='validate'):
            IndependentMLE(validate='yes')  # type: ignore[arg-type]

        est = IndependentMLE()
        with pytest.raises(ValueError, match='2D'):
            jxs.fit(jnp.ones((4,)), est)
        with pytest.raises(ValueError, match='2D'):
            jxs.fit(jnp.ones((0, 3)), est)
        with pytest.raises(ValueError, match='binary spins'):
            jxs.fit(jnp.array([[0.5, -0.5], [1.0, -1.0]]), est)

        # validate=False skips binary spin check
        res_skip = jxs.fit(
            jnp.array([[1.0, -1.0], [-1.0, 1.0]]), IndependentMLE(validate=False)
        )
        _assert_closed_form_result(res_skip, expected_model_type=Independent)
