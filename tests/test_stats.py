"""Tests for statistics utilities."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import jax_spin as jxs
import jax_spin.estimation as estimation_mod
import jax_spin.stats as stats_mod
from jax_spin.estimation import all_states, rao_blackwell_moments
from jax_spin.estimation import moments as exact_moments
from jax_spin.models import Ising, LatticeIsing
from jax_spin.stats import (
    covariance,
    denoise_covariance,
    magnetizations,
    second_moments,
    validate_spin_data,
)


def _iid_cov(n_samples=200, n_spins=20, seed=0):
    key = jax.random.PRNGKey(seed)
    X = (
        2
        * jax.random.bernoulli(key, p=0.5, shape=(n_samples, n_spins)).astype(
            jnp.float32
        )
        - 1
    )
    return covariance(X)


def _rb_model_and_samples(n=8, n_samples=300, seed=0):
    key = jax.random.PRNGKey(seed)
    J = (0.6 / jnp.sqrt(n)) * jax.random.normal(key, (n, n))
    J = (J + J.T) / 2
    J = J.at[jnp.diag_indices(n)].set(0.0)
    model = Ising(J=J, h=0.2 * jnp.ones(n))
    states = all_states(n)
    probs = jax.nn.softmax(-eqx.filter_vmap(model.energy)(states))
    idx = jax.random.choice(
        jax.random.PRNGKey(seed + 100), states.shape[0], shape=(n_samples,), p=probs
    )
    return model, states[idx]


@pytest.fixture(scope='module')
def default_cov():
    return _iid_cov()


@pytest.fixture(scope='module')
def default_rb_model_and_samples():
    return _rb_model_and_samples()


class TestDenoiseCovariance:
    def test_output_shape_symmetry_finite(self, default_cov):
        C = default_cov
        C_den = denoise_covariance(C, n_samples=200)
        assert C_den.shape == C.shape
        assert jnp.allclose(C_den, C_den.T, atol=1e-5)
        assert jnp.all(jnp.isfinite(C_den))

    def test_preserves_variances(self, default_cov):
        """Diagonal (variances) must be preserved exactly (up to float error)."""
        C = default_cov
        C_den = denoise_covariance(C, n_samples=200)
        assert jnp.allclose(jnp.diag(C_den), jnp.diag(C), atol=1e-4)

    def test_shrinks_noise_off_diagonal(self):
        """For iid spins all off-diagonal correlation is noise: denoising must shrink it."""
        C = _iid_cov(n_samples=100, n_spins=50)
        C_den = denoise_covariance(C, n_samples=100)
        off = ~jnp.eye(50, dtype=bool)
        assert jnp.sum(C_den[off] ** 2) < jnp.sum(C[off] ** 2)

    def test_keeps_strong_signal(self):
        """A strong rank-1 (ferromagnetic-like) mode must survive denoising."""
        key = jax.random.PRNGKey(1)
        # rank-1 signal + noise, in spin-like scale (n_spins=20 reuses eigh(20x20))
        z = 2 * jax.random.bernoulli(key, p=0.5, shape=(200, 1)).astype(jnp.float32) - 1
        key, sub = jax.random.split(key)
        flip = jax.random.bernoulli(sub, p=0.1, shape=(200, 20)).astype(jnp.float32)
        X = z * (1 - 2 * flip)  # 20 spins strongly aligned with common factor z
        C = covariance(X)
        C_den = denoise_covariance(C, n_samples=200)
        top_raw = jnp.linalg.eigvalsh(C)[-1]
        top_den = jnp.linalg.eigvalsh(C_den)[-1]
        assert top_den > 0.5 * top_raw

    def test_unknown_method_raises(self, default_cov):
        C = default_cov
        with pytest.raises(ValueError, match='method'):
            denoise_covariance(C, n_samples=200, method='banana')

    @pytest.mark.parametrize('seed', [5, 0, 1, 3])
    def test_preserves_variances_q_ge_1_with_frozen_spin(self, seed):
        """With n_spins >= n_samples (q >= 1) and a zero-variance (frozen) spin,
        the output diagonal must still match the input exactly, including the
        frozen spin's zero variance (rather than fabricating variance 1.0).

        Seeds 0, 1, 3 are reviewer-verified to trigger eigenvector mixing
        between the frozen spin's degenerate zero eigenvalue and the q >= 1
        null space, which (pre-fix) leaked spurious weight into the frozen
        spin's row/column and made the output grossly non-PSD."""
        n_samples, n_spins = 30, 50
        frozen_idx = 3
        key = jax.random.PRNGKey(seed)
        X = (
            2
            * jax.random.bernoulli(key, p=0.5, shape=(n_samples, n_spins)).astype(
                jnp.float32
            )
            - 1
        )
        X = X.at[:, frozen_idx].set(1.0)  # constant (frozen) spin: zero variance
        C = covariance(X)
        C_den = denoise_covariance(C, n_samples=n_samples)
        assert jnp.allclose(jnp.diag(C_den), jnp.diag(C), atol=1e-6)
        assert jnp.isclose(jnp.diag(C_den)[frozen_idx], 0.0, atol=1e-6)
        assert jnp.all(jnp.isfinite(C_den))
        assert jnp.allclose(C_den, C_den.T, atol=1e-5)
        assert jnp.allclose(C_den[frozen_idx], 0.0, atol=1e-6)
        min_eig = jnp.linalg.eigvalsh(C_den).min()
        assert min_eig >= -1e-5

    def test_psd_output(self, default_cov):
        """The denoised matrix must be (numerically) PSD in correlation scale,
        for both the q < 1 and q >= 1 regimes."""
        # Reuse (200, 20) for q < 1 and (30, 50) for q >= 1 to share eigh shapes
        for C, n_samples in [
            (default_cov, 200),
            (_iid_cov(n_samples=30, n_spins=50), 30),
        ]:
            C_den = denoise_covariance(C, n_samples=n_samples)
            std_den = jnp.sqrt(jnp.diag(C_den))
            corr_den = C_den / jnp.outer(std_den, std_den)
            evals = jnp.linalg.eigvalsh(corr_den)
            assert jnp.all(evals >= -1e-6)

    @pytest.mark.parametrize('seed', [0, 1, 2, 3, 4])
    def test_q_ge_1_preserves_null_space_rank_deterministically(self, seed):
        """With q >= 1, numerical null-space eigenvalues must remain 0 without rank inflation."""
        n_samples, n_spins = 10, 20
        C = _iid_cov(n_samples=n_samples, n_spins=n_spins, seed=seed)
        C_den = denoise_covariance(C, n_samples=n_samples)
        evals_den = jnp.linalg.eigvalsh(C_den)
        rank_den = int(jnp.sum(evals_den > 1e-4))
        # Centered n_samples rows have rank at most n_samples - 1 = 9
        assert rank_den <= n_samples - 1
        assert jnp.all(evals_den >= -1e-5)

    def test_large_correlated_float32_preserves_full_rank_and_jit(self):
        """Regression: large correlated float32 systems (q < 1) must not collapse to rank 1."""
        n_spins, n_samples = 500, 5000
        # Equicorrelated matrix with r = 0.8: top eig = 400.2, 499 bulk eigs = 0.2.
        # Old heuristic tol = 10 * eps_f32 * N * max_eig ≈ 0.24 > 0.2 wiped out all 499 modes.
        r = 0.8
        C = (1.0 - r) * jnp.eye(n_spins, dtype=jnp.float32) + r * jnp.ones(
            (n_spins, n_spins), dtype=jnp.float32
        )
        jitted_denoise = jax.jit(
            denoise_covariance, static_argnames=('n_samples', 'method')
        )
        C_den = jitted_denoise(C, n_samples=n_samples)
        evals_den = jnp.linalg.eigvalsh(C_den)
        assert int(jnp.sum(evals_den > 1e-3)) == n_spins
        assert float(evals_den[0]) > 0.1
        assert float(evals_den[-1]) > 350.0
        assert jnp.allclose(jnp.diag(C_den), 1.0, atol=1e-5)

    def test_jit_frozen_spin_and_float64(self):
        """denoise_covariance stays JIT-compatible with frozen spins, q=1, and float64."""
        jitted_denoise = jax.jit(
            denoise_covariance, static_argnames=('n_samples', 'method')
        )
        key = jax.random.PRNGKey(11)
        X = 2 * jax.random.bernoulli(key, p=0.5, shape=(20, 20)).astype(jnp.float32) - 1
        X = X.at[:, 0].set(1.0)
        C = covariance(X)
        C_den = jitted_denoise(C, n_samples=20)
        assert jnp.allclose(C_den[0], 0.0, atol=1e-6)
        assert jnp.allclose(jnp.diag(C_den), jnp.diag(C), atol=1e-5)
        assert float(jnp.linalg.eigvalsh(C_den).min()) >= -1e-5

        prev_x64 = jax.config.jax_enable_x64
        jax.config.update('jax_enable_x64', True)
        try:
            C64 = C.astype(jnp.float64)
            C64_den = jitted_denoise(C64, n_samples=20)
            assert C64_den.dtype == jnp.float64
            assert jnp.all(jnp.isfinite(C64_den))
            assert jnp.allclose(jnp.diag(C64_den), jnp.diag(C64), atol=1e-12)
        finally:
            jax.config.update('jax_enable_x64', prev_x64)


class TestSecondMomentsAndMoments:
    @pytest.mark.parametrize('dtype', [jnp.int8, jnp.int16])
    def test_integer_spin_arrays_do_not_overflow(self, dtype):
        """Regression: int8/int16 spin arrays must promote before X.T @ X to avoid overflow."""
        key = jax.random.PRNGKey(42)
        X_f32 = (
            2 * jax.random.bernoulli(key, p=0.5, shape=(200, 12)).astype(jnp.float32)
            - 1
        )
        X_int = X_f32.astype(dtype)
        corr_int = second_moments(X_int)
        corr_f32 = second_moments(X_f32)
        assert jnp.issubdtype(corr_int.dtype, jnp.floating)
        assert jnp.allclose(jnp.diag(corr_int), 1.0, atol=1e-6)
        assert jnp.allclose(corr_int, corr_f32, atol=1e-6)

    def test_moments_matches_magnetizations_and_second_moments(self):
        X_list = [[1, -1, 1], [-1, 1, 1], [1, 1, -1], [-1, -1, 1]]
        X = jnp.asarray(X_list, dtype=jnp.int8)
        m, s2 = stats_mod.moments(X)
        assert m.shape == (3,) and s2.shape == (3, 3)
        assert jnp.allclose(m, magnetizations(X), atol=1e-6)
        assert jnp.allclose(s2, second_moments(X), atol=1e-6)
        assert jnp.allclose(jnp.diag(s2), 1.0, atol=1e-6)
        m_list, s2_list = stats_mod.moments(X_list)  # type: ignore[arg-type]
        assert jnp.allclose(m_list, m, atol=1e-6)
        assert jnp.allclose(s2_list, s2, atol=1e-6)


class TestCovariances:
    def test_ddof0_diagonal_matches_1_minus_m_squared(self):
        """Pins the library-wide population-covariance (ddof=0) convention:
        for binary +-1 data, C_ii == 1 - m_i**2 exactly (up to float error)."""
        key = jax.random.PRNGKey(9)
        X = (
            2 * jax.random.bernoulli(key, p=0.3, shape=(200, 20)).astype(jnp.float32)
            - 1
        )
        C = covariance(X)
        m = jnp.mean(X, axis=0)
        assert jnp.allclose(jnp.diag(C), 1 - m**2, atol=1e-5)

    def test_single_spin_returns_2d_1x1(self):
        """N=1 spin data returns shape (1, 1) rather than a 0D scalar."""
        X = jnp.array([[1.0], [-1.0], [1.0], [1.0]])
        C = covariance(X)
        assert C.shape == (1, 1)
        m = jnp.mean(X, axis=0)
        assert jnp.allclose(C[0, 0], 1.0 - m[0] ** 2, atol=1e-6)

    def test_list_coercion_for_magnetizations_and_covariance(self):
        X_list = [[1, -1], [-1, 1], [1, 1], [1, -1]]
        X_arr = jnp.asarray(X_list, dtype=jnp.float32)
        assert jnp.allclose(
            magnetizations(X_list),
            magnetizations(X_arr),
            atol=1e-6,  # type: ignore[arg-type]
        )
        assert jnp.allclose(
            covariance(X_list),
            covariance(X_arr),
            atol=1e-6,  # type: ignore[arg-type]
        )


class TestValidateSpinData:
    def test_coerces_sequence_and_rejects_empty_arrays(self):
        validate_spin_data([[1, -1], [-1, 1]])
        with pytest.raises(ValueError, match='non-empty'):
            validate_spin_data(jnp.empty((0, 3)))
        with pytest.raises(ValueError, match='non-empty'):
            validate_spin_data(jnp.empty((3, 0)))

    def test_int8_validation_accepts_binary_and_rejects_int8_min(self):
        validate_spin_data(jnp.array([[1, -1], [-1, 1]], dtype=jnp.int8))
        with pytest.raises(ValueError, match='binary spins'):
            validate_spin_data(jnp.array([[1, -128], [-1, 1]], dtype=jnp.int8))
        with pytest.raises(ValueError, match='binary spins'):
            validate_spin_data(jnp.array([[1, 0], [-1, 1]], dtype=jnp.int8))

    def test_jit_safe_on_traced_input(self):
        @jax.jit
        def _checked_mean(x):
            validate_spin_data(x)
            return magnetizations(x)

        X = jnp.array([[1.0, -1.0], [-1.0, 1.0]], dtype=jnp.float32)
        assert jnp.allclose(_checked_mean(X), jnp.zeros(2), atol=1e-6)


class TestRaoBlackwellMoments:
    def test_shapes_and_invariants(self, default_rb_model_and_samples):
        model, X = default_rb_model_and_samples
        m, corr = rao_blackwell_moments(model, X=X)
        assert m.shape == (8,) and corr.shape == (8, 8)
        assert jnp.allclose(corr, corr.T, atol=1e-6)
        assert jnp.allclose(jnp.diag(corr), 1.0)
        assert jnp.all(jnp.abs(m) <= 1.0) and jnp.all(jnp.abs(corr) <= 1.0 + 1e-6)

    def test_reduces_error_vs_raw_moments(self):
        """RB estimates must beat raw sample moments against exact moments on average."""
        raw_errs, rb_errs = [], []
        for seed in range(5):
            model, X = _rb_model_and_samples(seed=seed)
            m_ex, c_ex = exact_moments(model)
            m_rb, c_rb = rao_blackwell_moments(model, X)
            c_raw = X.T @ X / X.shape[0]
            off = ~jnp.eye(8, dtype=bool)
            raw_errs.append(float(jnp.linalg.norm(c_raw[off] - c_ex[off])))
            rb_errs.append(float(jnp.linalg.norm(c_rb[off] - c_ex[off])))
        assert sum(rb_errs) < sum(raw_errs)

    def test_uniform_weights_equal_default(self, default_rb_model_and_samples):
        model, X = default_rb_model_and_samples
        w = jnp.full(X.shape[0], 1.0 / X.shape[0])
        m1, c1 = rao_blackwell_moments(model, X)
        m2, c2 = rao_blackwell_moments(model, X, weights=w)
        assert jnp.allclose(m1, m2, atol=1e-6) and jnp.allclose(c1, c2, atol=1e-6)

    def test_filter_vmap_and_public_exports(self):
        conv = LatticeIsing.grid_2d(2, 2, radius=1, weights=0.2, h=0.1)
        X = all_states(4)
        m_conv, c_conv = rao_blackwell_moments(conv, X)
        m_dense, c_dense = rao_blackwell_moments(conv.to_dense(), X)
        assert jnp.allclose(m_conv, m_dense, atol=1e-5)
        assert jnp.allclose(c_conv, c_dense, atol=1e-5)
        assert set(stats_mod.__all__) == {
            'binary_to_spins',
            'covariance',
            'denoise_covariance',
            'magnetizations',
            'moments',
            'second_moments',
            'spins_to_binary',
            'validate_spin_data',
        }
        assert not hasattr(stats_mod, 'covariances')
        assert 'rao_blackwell_moments' in estimation_mod.__all__
        assert not hasattr(stats_mod, 'rao_blackwell_moments')


class TestDenoiseWithFitMoments:
    def test_explicit_denoised_covariance_with_analytic_fit_moments(self):
        from jax_spin.inference import TAP, MeanField

        key = jax.random.PRNGKey(2)
        X = (
            2 * jax.random.bernoulli(key, p=0.5, shape=(200, 20)).astype(jnp.float32)
            - 1
        )
        m = magnetizations(X)
        C_raw = covariance(X)
        C_den = denoise_covariance(C_raw, n_samples=X.shape[0])
        for est in (MeanField(), TAP()):
            res_den = jxs.inference.fit_moments(
                replace(est, validate=False), magnetizations=m, covariance=C_den
            )
            assert jnp.all(jnp.isfinite(res_den.model.J)) and jnp.all(
                jnp.isfinite(res_den.model.h)
            )
            assert jnp.allclose(res_den.model.J, res_den.model.J.T, atol=1e-5)
            assert jnp.allclose(jnp.diag(res_den.model.J), 0.0)
            res_raw = jxs.fit(X, est)
            assert not jnp.allclose(res_den.model.J, res_raw.model.J)


def test_validate_spin_data_rejects_bool_and_complex():
    with pytest.raises(ValueError, match='real numeric'):
        validate_spin_data(jnp.ones((4, 2), dtype=jnp.bool_))
    with pytest.raises(ValueError, match='real numeric'):
        validate_spin_data(jnp.array([[1j, -1j], [-1j, 1j]], dtype=jnp.complex64))


def test_denoise_covariance_validation_and_integer_coercion():
    with pytest.raises(ValueError, match='square 2D'):
        denoise_covariance(jnp.ones((4,)), n_samples=10)
    with pytest.raises(ValueError, match='square 2D'):
        denoise_covariance(jnp.ones((2, 3)), n_samples=10)
    with pytest.raises(ValueError, match='square 2D'):
        denoise_covariance(jnp.zeros((0, 0)), n_samples=10)
    with pytest.raises(ValueError, match='real numeric'):
        denoise_covariance(jnp.eye(2, dtype=jnp.bool_), n_samples=10)
    with pytest.raises(ValueError, match='real numeric'):
        denoise_covariance(jnp.eye(2, dtype=jnp.complex64), n_samples=10)
    with pytest.raises(ValueError, match='positive integer'):
        denoise_covariance(jnp.eye(2), n_samples=True)

    # Integer covariance matrix is coerced cleanly to floating dtype
    C_int = jnp.eye(3, dtype=jnp.int32)
    C_den = denoise_covariance(C_int, n_samples=20)
    assert jnp.issubdtype(C_den.dtype, jnp.floating)
    assert jnp.allclose(C_den, jnp.eye(3), atol=1e-5)


@pytest.mark.parametrize('dtype', [jnp.float16, jnp.bfloat16])
def test_denoise_covariance_upcasts_low_precision(dtype):
    C = jnp.asarray([[1.0, 0.25], [0.25, 1.0]], dtype=dtype)
    cleaned = denoise_covariance(C, 200)
    assert cleaned.dtype == jnp.float32
    assert jnp.array_equal(cleaned, denoise_covariance(C.astype(jnp.float32), 200))
