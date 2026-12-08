"""Tests for sampling algorithms."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin.sampling as sampling_mod
from jax_spin import sampling as smp
from jax_spin.estimation import moments as exact_moments
from jax_spin.models import Ising
from jax_spin.sampling import (
    DiagnosticsSummary,
    Gibbs,
    Metropolis,
    acceptance_rate,
    autocorrelation,
    ess,
    integrated_autocorr_time,
    rhat,
    sample,
    summarize_diagnostics,
)

# Shared sampling shapes to maximize XLA JIT cache reuse across tests.
_CHAIN_STEPS = 50
_ENS_SAMPLES = 100
_ENS_BURN_IN = 50
_ENS_THINNING = 2
_DIAG_STEPS = 100
_DIAG_MAX_LAG = 10


@pytest.fixture(scope='module')
def ferromagnetic_model():
    """Create a ferromagnetic Ising model."""
    J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    h = jnp.zeros(2)
    return Ising(J=J, h=h)


@pytest.fixture(scope='module')
def diag_simple_model():
    """Create a simple 3-spin Ising model for diagnostics tests."""
    J = jnp.array([[0.0, -0.5, 0.0], [-0.5, 0.0, -0.5], [0.0, -0.5, 0.0]])
    h = jnp.zeros(3)
    return Ising(J=J, h=h)


@pytest.fixture(scope='module')
def diag_trajectory(diag_simple_model):
    """Generate a sample trajectory of shape (101, 3) for diagnostics tests."""
    key = jax.random.PRNGKey(42)
    return smp.advance_chain(
        diag_simple_model,
        n_steps=_DIAG_STEPS,
        return_trajectory=True,
        key=key,
        kernel=smp.GibbsKernel(),
    )


@pytest.fixture(scope='module')
def diag_multiple_trajectories(diag_simple_model):
    """Generate 4 chains of shape (4, 101, 3) for multi-chain diagnostics tests."""
    keys = jax.random.split(jax.random.PRNGKey(123), 4)
    trajs = [
        smp.advance_chain(
            diag_simple_model,
            n_steps=_DIAG_STEPS,
            return_trajectory=True,
            key=key,
            kernel=smp.GibbsKernel(),
        )
        for key in keys
    ]
    return jnp.stack(trajs)


@pytest.fixture(scope='module')
def five_spin_model():
    """A small 5-spin model with mixed couplings and fields."""
    J = jnp.array(
        [
            [0.0, -0.5, 0.2, 0.0, 0.1],
            [-0.5, 0.0, 0.0, 0.3, -0.15],
            [0.2, 0.0, 0.0, -0.1, 0.2],
            [0.0, 0.3, -0.1, 0.0, -0.25],
            [0.1, -0.15, 0.2, -0.25, 0.0],
        ]
    )
    h = jnp.array([0.1, -0.1, 0.05, 0.0, -0.05])
    return Ising(J=J, h=h)


class TestGibbsSampling:
    """Test suite for Gibbs sampling."""

    @pytest.fixture
    def random_key(self):
        """Create a random key for testing."""
        return jax.random.PRNGKey(42)

    def test_gibbs_chain_basic(self, ferromagnetic_model, random_key):
        """Test basic Gibbs chain execution."""
        final_state = smp.advance_chain(
            ferromagnetic_model,
            n_steps=_CHAIN_STEPS,
            key=random_key,
            kernel=smp.GibbsKernel(),
        )

        assert final_state.shape == (2,)
        assert jnp.all(jnp.abs(final_state) == 1)

    def test_gibbs_chain_with_trajectory(self, ferromagnetic_model, random_key):
        """Test Gibbs chain with trajectory return (default sweep_units=True)."""
        trajectory = smp.advance_chain(
            ferromagnetic_model,
            n_steps=_CHAIN_STEPS,
            return_trajectory=True,
            key=random_key,
            kernel=smp.GibbsKernel(),
        )
        final_state = smp.advance_chain(
            ferromagnetic_model,
            n_steps=_CHAIN_STEPS,
            key=random_key,
            kernel=smp.GibbsKernel(),
        )

        assert final_state.shape == (2,)
        assert trajectory.shape == (_CHAIN_STEPS + 1, 2)
        assert jnp.all(jnp.abs(trajectory) == 1)
        assert jnp.array_equal(final_state, trajectory[-1])

    def test_gibbs_chain_with_initial_state(self, ferromagnetic_model, random_key):
        """Test Gibbs chain with custom initial state."""
        initial = jnp.array([1, 1])
        final_state = smp.advance_chain(
            ferromagnetic_model,
            n_steps=_CHAIN_STEPS,
            initial_state=initial,
            key=random_key,
            kernel=smp.GibbsKernel(),
        )

        assert final_state.shape == (2,)

    def test_gibbs_chain_with_clamped_spins(self, ferromagnetic_model, random_key):
        """Test Gibbs sampling with clamped spins."""
        clamp_spins = {0: 1}

        trajectory = smp.advance_chain(
            ferromagnetic_model,
            n_steps=_CHAIN_STEPS,
            clamp_spins=clamp_spins,
            return_trajectory=True,
            key=random_key,
            kernel=smp.GibbsKernel(),
        )

        assert trajectory.shape == (_CHAIN_STEPS + 1, 2)
        assert jnp.all(trajectory[:, 0] == 1)
        assert trajectory[-1, 0] == 1

    def test_gibbs_temperature_effect(self, random_key):
        """Test that temperature controls Gibbs sampling concentration."""
        # Antiferromagnetic model (J < 0): antiparallel spins are the ground state
        J = jnp.array([[0.0, -2.0], [-2.0, 0.0]])
        h = jnp.zeros(2)
        model = Ising(J=J, h=h)

        samples_cold = sample(
            model,
            Gibbs(
                n_samples=_ENS_SAMPLES,
                burn_in=_ENS_BURN_IN,
                thinning=_ENS_THINNING,
                temperature=0.1,
            ),
            key=random_key,
        )
        antiparallel = (samples_cold[:, 0] + samples_cold[:, 1]) == 0
        assert float(jnp.mean(antiparallel)) > 0.9

        # High temperature approaches uniform distribution (~50% antiparallel)
        samples_hot = sample(
            model,
            Gibbs(
                n_samples=_ENS_SAMPLES,
                burn_in=_ENS_BURN_IN,
                thinning=_ENS_THINNING,
                temperature=100.0,
            ),
            key=jax.random.PRNGKey(43),
        )
        antiparallel_hot = (samples_hot[:, 0] + samples_hot[:, 1]) == 0
        assert 0.25 < float(jnp.mean(antiparallel_hot)) < 0.75

    def test_gibbs_ensemble_shape(self, ferromagnetic_model, random_key):
        """Test ensemble sampling returns correct shape."""
        samples = sample(
            ferromagnetic_model,
            Gibbs(
                n_samples=_ENS_SAMPLES,
                burn_in=_ENS_BURN_IN,
                thinning=_ENS_THINNING,
            ),
            key=random_key,
        )

        assert samples.shape == (_ENS_SAMPLES, 2)
        assert jnp.all(jnp.abs(samples) == 1)

    def test_gibbs_ensemble_with_clamping(self, ferromagnetic_model, random_key):
        """Test ensemble sampling with clamped spins."""
        clamp_spins = {1: -1}
        samples = sample(
            ferromagnetic_model,
            Gibbs(
                n_samples=_ENS_SAMPLES,
                burn_in=_ENS_BURN_IN,
                thinning=_ENS_THINNING,
            ),
            clamp_spins=clamp_spins,
            key=random_key,
        )

        assert jnp.all(samples[:, 1] == -1)

    def test_gibbs_jit_compatibility(self, ferromagnetic_model, random_key):
        """Test that Gibbs sampler is JIT-compatible."""

        @jax.jit
        def sample_jitted(model, key):
            return smp.advance_chain(
                model, n_steps=_CHAIN_STEPS, key=key, kernel=smp.GibbsKernel()
            )

        state = sample_jitted(ferromagnetic_model, random_key)
        assert state.shape == (2,)

    def test_gibbs_vmap_compatibility(self, ferromagnetic_model):
        """Test that Gibbs sampler works with vmap."""
        keys = jax.random.split(jax.random.PRNGKey(0), 10)

        def sample_one(key):
            return smp.advance_chain(
                ferromagnetic_model,
                n_steps=_CHAIN_STEPS,
                key=key,
                kernel=smp.GibbsKernel(),
            )

        states = jax.vmap(sample_one)(keys)
        assert states.shape == (10, 2)

    def test_gibbs_samples_distribution(self, random_key):
        """Test that Gibbs samples have correct statistics (smoke test)."""
        J = jnp.zeros((2, 2))
        h = jnp.array([5.0, -5.0])
        model = Ising(J=J, h=h)

        samples = sample(
            model,
            Gibbs(
                n_samples=_ENS_SAMPLES,
                burn_in=_ENS_BURN_IN,
                thinning=_ENS_THINNING,
            ),
            key=random_key,
        )

        assert jnp.mean(samples[:, 0]) > 0.5
        assert jnp.mean(samples[:, 1]) < -0.5


class TestMetropolisSampling:
    """Test suite for Metropolis-Hastings sampling."""

    @pytest.fixture
    def random_key(self):
        """Create a random key for testing."""
        return jax.random.PRNGKey(123)

    def test_metropolis_chain_basic(self, ferromagnetic_model, random_key):
        """Test basic Metropolis chain execution."""
        final_state = smp.advance_chain(
            ferromagnetic_model,
            n_steps=_CHAIN_STEPS,
            key=random_key,
            kernel=smp.MetropolisKernel(temperature=1.0),
        )

        assert final_state.shape == (2,)
        assert jnp.all(jnp.abs(final_state) == 1)

    def test_metropolis_chain_with_trajectory(self, ferromagnetic_model, random_key):
        """Test Metropolis chain with trajectory return (default sweep_units=True)."""
        trajectory = smp.advance_chain(
            ferromagnetic_model,
            n_steps=_CHAIN_STEPS,
            return_trajectory=True,
            key=random_key,
            kernel=smp.MetropolisKernel(temperature=1.0),
        )
        final_state = smp.advance_chain(
            ferromagnetic_model,
            n_steps=_CHAIN_STEPS,
            key=random_key,
            kernel=smp.MetropolisKernel(temperature=1.0),
        )

        assert final_state.shape == (2,)
        assert trajectory.shape == (_CHAIN_STEPS + 1, 2)
        assert jnp.all(jnp.abs(trajectory) == 1)
        assert jnp.array_equal(final_state, trajectory[-1])

    def test_metropolis_chain_with_clamped_spins(self, ferromagnetic_model, random_key):
        """Test Metropolis chain with clamped spins."""
        trajectory = smp.advance_chain(
            ferromagnetic_model,
            n_steps=_CHAIN_STEPS,
            clamp_spins={0: 1},
            return_trajectory=True,
            key=random_key,
            kernel=smp.MetropolisKernel(),
        )
        assert trajectory.shape == (_CHAIN_STEPS + 1, 2)
        assert jnp.all(trajectory[:, 0] == 1)
        assert trajectory[-1, 0] == 1

        # Also applies clamping when n_steps == 0
        zero_state = smp.advance_chain(
            ferromagnetic_model,
            n_steps=0,
            initial_state=jnp.array([-1, -1]),
            clamp_spins={0: 1},
            key=random_key,
            kernel=smp.MetropolisKernel(),
        )
        assert int(zero_state[0]) == 1
        zero_traj = smp.advance_chain(
            ferromagnetic_model,
            n_steps=0,
            initial_state=jnp.array([-1, -1]),
            clamp_spins={0: 1},
            return_trajectory=True,
            key=random_key,
            kernel=smp.MetropolisKernel(),
        )
        assert zero_traj.shape == (1, 2)
        assert int(zero_traj[0, 0]) == 1

    def test_metropolis_ensemble_with_clamping(self, ferromagnetic_model, random_key):
        """Test Metropolis ensemble with clamped spins."""
        samples = sample(
            ferromagnetic_model,
            Metropolis(
                n_samples=_ENS_SAMPLES,
                burn_in=_ENS_BURN_IN,
                thinning=_ENS_THINNING,
            ),
            clamp_spins={1: -1},
            key=random_key,
        )
        assert jnp.all(samples[:, 1] == -1)

    def test_metropolis_temperature_effect(self, random_key):
        """Test that temperature affects sampling."""
        J = jnp.array([[0.0, -2.0], [-2.0, 0.0]])
        h = jnp.zeros(2)
        model = Ising(J=J, h=h)

        samples_cold = sample(
            model,
            Metropolis(
                n_samples=_ENS_SAMPLES,
                burn_in=_ENS_BURN_IN,
                thinning=_ENS_THINNING,
                temperature=0.1,
            ),
            key=random_key,
        )

        antiparallel = jnp.abs(samples_cold[:, 0] + samples_cold[:, 1]) == 0
        assert jnp.mean(antiparallel) > 0.7

    def test_metropolis_ensemble_shape(self, ferromagnetic_model, random_key):
        """Test ensemble sampling returns correct shape."""
        samples = sample(
            ferromagnetic_model,
            Metropolis(
                n_samples=_ENS_SAMPLES,
                burn_in=_ENS_BURN_IN,
                thinning=_ENS_THINNING,
                temperature=1.0,
            ),
            key=random_key,
        )

        assert samples.shape == (_ENS_SAMPLES, 2)
        assert jnp.all(jnp.abs(samples) == 1)

    def test_metropolis_acceptance_rate(self, ferromagnetic_model, random_key):
        """Test acceptance rate computation in both sweep and single-site modes."""
        acc_sweep = acceptance_rate(
            ferromagnetic_model, n_steps=200, key=random_key, temperature=1.0
        )
        assert 0.1 < acc_sweep <= 1.0

        acc_site = acceptance_rate(
            ferromagnetic_model,
            n_steps=400,
            key=random_key,
            temperature=1.0,
            sweep_units=False,
        )
        assert 0.1 < acc_site <= 1.0

    def test_metropolis_acceptance_varies_with_temperature(self, ferromagnetic_model):
        """Test that acceptance rate varies with temperature."""
        key = jax.random.PRNGKey(456)
        key1, key2 = jax.random.split(key)

        acc_hot = acceptance_rate(
            ferromagnetic_model, n_steps=200, key=key1, temperature=10.0
        )
        acc_cold = acceptance_rate(
            ferromagnetic_model, n_steps=200, key=key2, temperature=0.1
        )
        assert acc_hot > acc_cold

    @pytest.mark.parametrize('sweep_units', [True, False])
    def test_metropolis_acceptance_rate_burn_in_initial_state_and_clamping(
        self, ferromagnetic_model, random_key, sweep_units
    ):
        """acceptance_rate supports burn_in, initial_state, and clamp_spins (all clamped -> 0.0)."""
        init = jnp.array([1, -1], dtype=jnp.int8)
        acc_burned = acceptance_rate(
            ferromagnetic_model,
            n_steps=100,
            burn_in=20,
            initial_state=init,
            key=random_key,
            temperature=1.0,
            sweep_units=sweep_units,
        )
        assert 0.0 < float(acc_burned) <= 1.0

        acc_partial_clamp = acceptance_rate(
            ferromagnetic_model,
            n_steps=100,
            burn_in=10,
            initial_state=init,
            clamp_spins={0: 1},
            key=random_key,
            temperature=1.0,
            sweep_units=sweep_units,
        )
        assert 0.0 < float(acc_partial_clamp) <= 1.0

        acc_all_clamped = acceptance_rate(
            ferromagnetic_model,
            n_steps=50,
            burn_in=5,
            initial_state=init,
            clamp_spins={0: 1, 1: -1},
            key=random_key,
            sweep_units=sweep_units,
        )
        assert float(acc_all_clamped) == 0.0

        with pytest.raises(ValueError, match='burn_in'):
            acceptance_rate(
                ferromagnetic_model,
                n_steps=10,
                burn_in=-1,
                key=random_key,
                sweep_units=sweep_units,
            )
        with pytest.raises(ValueError, match='1D'):
            acceptance_rate(
                ferromagnetic_model,
                n_steps=10,
                initial_state=jnp.ones((1, 2)),
                key=random_key,
                sweep_units=sweep_units,
            )

    def test_metropolis_jit_compatibility(self, ferromagnetic_model, random_key):
        """Test that Metropolis sampler is JIT-compatible."""

        @jax.jit
        def sample_jitted(model, key):
            return smp.advance_chain(
                model,
                n_steps=_CHAIN_STEPS,
                key=key,
                kernel=smp.MetropolisKernel(temperature=1.0),
            )

        state = sample_jitted(ferromagnetic_model, random_key)
        assert state.shape == (2,)

    def test_metropolis_zero_temperature_freezes(self, random_key):
        """Test behavior at very low temperature."""
        J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        h = jnp.zeros(2)
        model = Ising(J=J, h=h)

        final_state = smp.advance_chain(
            model,
            n_steps=_CHAIN_STEPS,
            key=random_key,
            kernel=smp.MetropolisKernel(temperature=0.01),
        )
        energy = model.energy(final_state)
        anti_energy = model.energy(jnp.array([1, -1]))
        assert energy <= anti_energy + 0.1

    def test_metropolis_ensemble_matches_exact_moments(self):
        """Stationarity regression: Metropolis moments should match exact ground truth."""
        n = 5
        key = jax.random.PRNGKey(2024)
        key_J, key_h, key_sample = jax.random.split(key, 3)

        A = jax.random.normal(key_J, (n, n)) * 0.4
        J = (A + A.T) / 2
        J = J.at[jnp.diag_indices(n)].set(0.0)
        h = jax.random.normal(key_h, (n,)) * 0.1
        model = Ising(J=J, h=h)

        samples = sample(
            model,
            Metropolis(n_samples=1000, burn_in=100, thinning=2, temperature=1.0),
            key=key_sample,
        )

        m_sampled = jnp.mean(samples, axis=0)
        samples_f = samples.astype(jnp.float32)
        corr_sampled = jnp.einsum('si,sj->ij', samples_f, samples_f) / samples.shape[0]
        m_exact, corr_exact = exact_moments(model)

        assert jnp.max(jnp.abs(m_sampled - m_exact)) < 0.12
        assert jnp.max(jnp.abs(corr_sampled - corr_exact)) < 0.12


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_single_spin_model(self):
        """Test samplers on trivial 1-spin model."""
        model = Ising(J=jnp.array([[0.0]]), h=jnp.array([1.0]))
        key1, key2 = jax.random.split(jax.random.PRNGKey(999))

        gibbs_state = smp.advance_chain(
            model, n_steps=10, key=key1, kernel=smp.GibbsKernel()
        )
        metro_state = smp.advance_chain(
            model, n_steps=10, key=key2, kernel=smp.MetropolisKernel()
        )

        assert gibbs_state.shape == (1,)
        assert metro_state.shape == (1,)

    def test_zero_steps(self):
        """Test behavior with zero steps (both return_trajectory=False and True)."""
        model = Ising(J=jnp.array([[0.0, -1.0], [-1.0, 0.0]]), h=jnp.zeros(2))
        key = jax.random.PRNGKey(333)
        initial = jnp.array([1, -1], dtype=jnp.int8)

        gibbs_state = smp.advance_chain(
            model, n_steps=0, initial_state=initial, key=key, kernel=smp.GibbsKernel()
        )
        assert jnp.array_equal(gibbs_state, initial)

        gibbs_traj = smp.advance_chain(
            model,
            n_steps=0,
            initial_state=initial,
            return_trajectory=True,
            key=key,
            kernel=smp.GibbsKernel(),
        )
        assert gibbs_traj.shape == (1, 2)
        assert jnp.array_equal(gibbs_traj[0], initial)

        batched_traj = smp.advance_chain(
            model,
            n_steps=0,
            initial_state=initial,
            n_trajectories=3,
            return_trajectory=True,
            key=key,
            kernel=smp.MetropolisKernel(),
        )
        assert batched_traj.shape == (3, 1, 2)
        assert jnp.array_equal(batched_traj[:, 0, :], jnp.broadcast_to(initial, (3, 2)))

    @pytest.mark.parametrize(
        'kernel', [smp.GibbsKernel, smp.MetropolisKernel], ids=['gibbs', 'metropolis']
    )
    @pytest.mark.parametrize('sweep_units', [True, False])
    def test_evolve_batched_trajectories_and_parity(
        self, five_spin_model, kernel, sweep_units
    ):
        """Batched advance_chain returns (B, n_steps + 1, N) and matches return_trajectory=False."""
        key = jax.random.PRNGKey(808)
        n_steps = 8
        n_trajectories = 4

        traj = smp.advance_chain(
            five_spin_model,
            n_steps=n_steps,
            n_trajectories=n_trajectories,
            return_trajectory=True,
            key=key,
            kernel=kernel(sweep_units=sweep_units),
        )
        final = smp.advance_chain(
            five_spin_model,
            n_steps=n_steps,
            n_trajectories=n_trajectories,
            return_trajectory=False,
            key=key,
            kernel=kernel(sweep_units=sweep_units),
        )
        assert traj.shape == (n_trajectories, n_steps + 1, 5)
        assert final.shape == (n_trajectories, 5)
        assert jnp.array_equal(traj[:, -1, :], final)

        init_2d = jnp.array(
            [
                [1, -1, 1, -1, 1],
                [-1, 1, -1, 1, -1],
                [1, 1, -1, -1, 1],
            ],
            dtype=jnp.int8,
        )
        traj_2d = smp.advance_chain(
            five_spin_model,
            n_steps=n_steps,
            initial_state=init_2d,
            return_trajectory=True,
            key=key,
            kernel=kernel(sweep_units=sweep_units),
        )
        assert traj_2d.shape == (3, n_steps + 1, 5)
        assert jnp.array_equal(traj_2d[:, 0, :], init_2d)

    @pytest.mark.parametrize(
        'spec_cls', [Gibbs, Metropolis], ids=['gibbs', 'metropolis']
    )
    def test_thinning_less_than_one_raises(self, spec_cls):
        """Both sampler specs enforce thinning >= 1."""
        with pytest.raises(ValueError, match='thinning'):
            spec_cls(n_samples=10, burn_in=0, thinning=0)
        with pytest.raises(ValueError, match='thinning'):
            spec_cls(n_samples=10, burn_in=0, thinning=-2)

    def test_invalid_kernel_and_sampler_type_raise(self, ferromagnetic_model):
        key = jax.random.PRNGKey(0)
        assert 'SamplerSpec' in sampling_mod.__all__
        with pytest.raises(TypeError, match='kernel must be'):
            smp.advance_chain(ferromagnetic_model, n_steps=1, key=key, kernel='unknown')  # type: ignore[arg-type]
        for bad_update in ('sequential', 'block'):
            with pytest.raises(TypeError, match='update'):
                smp.advance_chain(
                    ferromagnetic_model,
                    n_steps=1,
                    key=key,
                    kernel=smp.MetropolisKernel(update=bad_update),
                )
        with pytest.raises(TypeError, match='sampler must be'):
            sample(ferromagnetic_model, 'bad', key=key)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='return_all_replicas'):
            sample(
                ferromagnetic_model,
                Gibbs(n_samples=4, burn_in=0, thinning=1),
                return_all_replicas=True,
                key=key,
            )


@pytest.mark.parametrize('dtype', [jnp.float16, jnp.bfloat16])
def test_narrow_float_diagnostics_match_float32(dtype):
    chain = jnp.array([[1, -1], [-1, -1]] * 4, dtype=dtype)
    chains = jnp.stack([chain, chain[::-1]])
    wide_chain = chain.astype(jnp.float32)
    wide_chains = chains.astype(jnp.float32)

    assert jnp.allclose(autocorrelation(chain), autocorrelation(wide_chain))
    result = summarize_diagnostics(chains)
    expected = summarize_diagnostics(wide_chains)
    assert jnp.allclose(result.acf, expected.acf)
    assert jnp.allclose(result.ess_per_spin, expected.ess_per_spin)
    assert jnp.allclose(result.rhat, expected.rhat, equal_nan=True)


def test_diagnostics_summary_uses_identity_comparison():
    chain = jnp.array([[1, -1], [-1, 1]] * 4, dtype=jnp.int8)
    summary = summarize_diagnostics(chain)
    other = replace(summary, acf=summary.acf.copy())
    assert summary == summary
    assert summary != other
    assert len({summary, other}) == 2


class TestMCMCDiagnostics:
    """Test suite for MCMC diagnostic functions."""

    def test_autocorrelation_shape(self, diag_trajectory):
        """Test autocorrelation returns correct shape."""
        max_lag = _DIAG_MAX_LAG
        acf = autocorrelation(diag_trajectory, max_lag=max_lag, per_spin=False)
        assert acf.shape == (max_lag + 1,)

        acf_per_spin = autocorrelation(diag_trajectory, max_lag=max_lag, per_spin=True)
        n_spins = diag_trajectory.shape[1]
        assert acf_per_spin.shape == (max_lag + 1, n_spins)

    def test_autocorrelation_lag_zero(self, diag_trajectory):
        """Test that autocorrelation at lag 0 is 1."""
        acf = autocorrelation(diag_trajectory, max_lag=10, per_spin=False)
        assert jnp.allclose(acf[0], 1.0, atol=1e-5)

        acf_per_spin = autocorrelation(diag_trajectory, max_lag=10, per_spin=True)
        assert jnp.allclose(acf_per_spin[0], 1.0, atol=1e-5)

    def test_autocorrelation_decreases(self, diag_trajectory):
        """Test that autocorrelation generally decreases with lag."""
        acf = autocorrelation(diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=False)
        assert acf[_DIAG_MAX_LAG] < acf[1]

    def test_autocorrelation_bounds(self, diag_trajectory):
        """Test that autocorrelation is bounded in [-1, 1]."""
        acf = autocorrelation(diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=False)
        assert jnp.all(acf >= -1.0)
        assert jnp.all(acf <= 1.0)

    def test_ess_positive(self, diag_trajectory):
        """Test that ESS is positive."""
        ess_value = ess(diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=False)
        assert ess_value > 0

        ess_per_spin = ess(diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=True)
        assert jnp.all(ess_per_spin > 0)

    def test_ess_less_than_n_steps(self, diag_trajectory):
        """Test that ESS is at most equal to n_steps."""
        n_steps = diag_trajectory.shape[0]
        ess_value = ess(diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=False)
        assert ess_value <= n_steps * 1.01

        ess_per_spin = ess(diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=True)
        assert jnp.all(ess_per_spin <= n_steps * 1.01)

    def test_iat_positive(self, diag_trajectory):
        """Test that integrated autocorrelation time is positive."""
        iat = integrated_autocorr_time(
            diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=False
        )
        assert iat > 0

        iat_per_spin = integrated_autocorr_time(
            diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=True
        )
        assert jnp.all(iat_per_spin > 0)

    def test_iat_ess_relationship(self, diag_trajectory):
        """Test that ESS ≈ n_steps / IAT."""
        n_steps = diag_trajectory.shape[0]
        ess_value = ess(diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=False)
        iat = integrated_autocorr_time(
            diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=False
        )

        expected_ess = n_steps / iat
        assert jnp.allclose(ess_value, expected_ess, rtol=0.15)

    def test_3d_multichain_diagnostics(self, diag_multiple_trajectories):
        """3D (C, T, N) inputs incorporate between-chain variance B in ACF/IAT/ESS and split R-hat."""
        chains = diag_multiple_trajectories  # shape (4, 101, 3)
        n_chains, n_samples, n_spins = chains.shape

        # Reference BDA3/Vehtari combined multi-chain autocorrelation
        chain_means = jnp.mean(chains, axis=1)
        overall_mean = jnp.mean(chain_means, axis=0)
        B = (n_samples / (n_chains - 1)) * jnp.sum(
            (chain_means - overall_mean) ** 2, axis=0
        )
        centered = chains - chain_means[:, None, :]
        W = jnp.mean(jnp.sum(centered**2, axis=1) / (n_samples - 1), axis=0)
        var_plus = ((n_samples - 1) / n_samples) * W + (1.0 / n_samples) * B
        padded = jnp.concatenate([centered, jnp.zeros_like(centered)], axis=1)
        spec = jnp.fft.rfft(padded, axis=1)
        raw_corr = jnp.fft.irfft(spec * jnp.conj(spec), n=2 * n_samples, axis=1)[
            :, : _DIAG_MAX_LAG + 1, :
        ]
        c_bar = jnp.mean(raw_corr / n_samples, axis=0)
        acf_expected = 1.0 - (c_bar[:1, :] - c_bar) / var_plus[None, :]

        acf_3d = autocorrelation(chains, max_lag=_DIAG_MAX_LAG, per_spin=True)
        assert acf_3d.shape == (_DIAG_MAX_LAG + 1, n_spins)
        assert jnp.allclose(acf_3d, acf_expected, atol=1e-6)
        assert jnp.allclose(
            autocorrelation(chains, max_lag=_DIAG_MAX_LAG, per_spin=False),
            jnp.mean(acf_3d, axis=1),
            atol=1e-6,
        )

        # IAT and ESS use combined multi-chain ACF with ESS = (M * N) / IAT
        iat_3d = integrated_autocorr_time(chains, max_lag=_DIAG_MAX_LAG, per_spin=True)
        ess_3d = ess(chains, max_lag=_DIAG_MAX_LAG, per_spin=True)
        assert iat_3d.shape == (n_spins,)
        assert ess_3d.shape == (n_spins,)
        assert jnp.all(iat_3d >= 1.0)
        assert jnp.allclose(ess_3d, (n_chains * n_samples) / iat_3d, rtol=1e-5)
        assert jnp.all(ess_3d <= n_chains * n_samples * 1.01)

        # Single-chain 3D (1, T, N) matches 2D (T, N) exactly
        single_3d = chains[:1]
        assert jnp.allclose(
            autocorrelation(single_3d, max_lag=_DIAG_MAX_LAG, per_spin=True),
            autocorrelation(chains[0], max_lag=_DIAG_MAX_LAG, per_spin=True),
            atol=1e-6,
        )
        assert jnp.allclose(
            integrated_autocorr_time(single_3d, max_lag=_DIAG_MAX_LAG, per_spin=True),
            integrated_autocorr_time(chains[0], max_lag=_DIAG_MAX_LAG, per_spin=True),
            atol=1e-6,
        )
        assert jnp.allclose(
            ess(single_3d, max_lag=_DIAG_MAX_LAG, per_spin=True),
            ess(chains[0], max_lag=_DIAG_MAX_LAG, per_spin=True),
            atol=1e-5,
        )

        # summarize_diagnostics on 3D uses split multi-chain rhat
        summary = summarize_diagnostics(chains, max_lag=_DIAG_MAX_LAG, verbose=False)
        assert isinstance(summary, DiagnosticsSummary)
        assert summary.n_chains == n_chains
        assert summary.n_samples == n_samples
        assert summary.n_spins == n_spins
        assert jnp.allclose(summary.rhat, rhat(chains, split_chains=True), atol=1e-6)
        assert jnp.allclose(summary.ess_per_spin, ess_3d, atol=1e-5)
        assert jnp.allclose(summary.iat_per_spin, iat_3d, atol=1e-6)
        assert jnp.isclose(summary.ess_per_sample, summary.ess / (n_chains * n_samples))
        assert jnp.isclose(summary.min_ess, float(jnp.min(ess_3d)))
        assert jnp.isclose(summary.max_rhat, float(jnp.max(summary.rhat)))
        assert summary.converged == bool(jnp.all(summary.rhat < 1.1))

    def test_rhat_multiple_chains(self, diag_multiple_trajectories):
        """Test R-hat with multiple chains."""
        rhat_values = rhat(diag_multiple_trajectories, split_chains=False)
        n_spins = diag_multiple_trajectories.shape[2]
        assert rhat_values.shape == (n_spins,)
        assert jnp.all(rhat_values > 0.9)
        assert jnp.all(rhat_values < 1.5)

    def test_rhat_split_chain_and_n_splits(self, diag_trajectory):
        """Test R-hat with split_chains=True and custom n_splits on 2D trajectories."""
        rhat_values = rhat(diag_trajectory, split_chains=True)
        n_spins = diag_trajectory.shape[1]
        assert rhat_values.shape == (n_spins,)
        assert jnp.all(rhat_values > 0)
        assert jnp.allclose(rhat_values, rhat(diag_trajectory, n_splits=2), rtol=1e-5)

        rhat_4 = rhat(diag_trajectory, split_chains=True, n_splits=4)
        assert rhat_4.shape == (n_spins,)
        assert jnp.all(rhat_4 > 0)

    def test_summarize_diagnostics_2d(self, diag_trajectory):
        """Test summarize_diagnostics returns typed DiagnosticsSummary for 2D input."""
        summary = summarize_diagnostics(
            diag_trajectory, max_lag=_DIAG_MAX_LAG, verbose=False
        )

        assert isinstance(summary, DiagnosticsSummary)
        n_samples, n_spins = diag_trajectory.shape
        assert summary.n_chains == 1
        assert summary.n_samples == n_samples
        assert summary.n_spins == n_spins
        assert isinstance(summary.ess, float)
        assert isinstance(summary.iat, float)
        assert isinstance(summary.ess_per_sample, float)
        assert isinstance(summary.min_ess, float)
        assert isinstance(summary.max_rhat, float)
        assert isinstance(summary.converged, bool)
        assert summary.ess_per_spin.shape == (n_spins,)
        assert summary.iat_per_spin.shape == (n_spins,)
        assert summary.rhat.shape == (n_spins,)
        assert summary.acf.shape == (_DIAG_MAX_LAG + 1,)
        assert jnp.allclose(
            summary.rhat,
            rhat(diag_trajectory, split_chains=True, n_splits=2),
            atol=1e-6,
        )

        # Single-chain 3D input (1, T, N) matches 2D split R-hat
        summary_1c = summarize_diagnostics(
            diag_trajectory[None, :, :], max_lag=_DIAG_MAX_LAG, verbose=False
        )
        assert summary_1c.n_chains == 1
        assert jnp.allclose(summary_1c.rhat, summary.rhat, atol=1e-6)

    def test_diagnostics_jit_compatibility(self, diag_trajectory):
        """Test that diagnostic functions are JIT-compatible."""

        @jax.jit
        def compute_all_jit(traj):
            acf = autocorrelation(traj, max_lag=_DIAG_MAX_LAG)
            ess_value = ess(traj, max_lag=_DIAG_MAX_LAG)
            iat = integrated_autocorr_time(traj, max_lag=_DIAG_MAX_LAG)
            rhat_value = rhat(traj, split_chains=True, n_splits=2)
            return acf, ess_value, iat, rhat_value

        acf, ess_value, iat, rhat_value = compute_all_jit(diag_trajectory)

        assert acf.shape == (_DIAG_MAX_LAG + 1,)
        assert isinstance(float(ess_value), float)
        assert isinstance(float(iat), float)
        assert rhat_value.shape == (diag_trajectory.shape[1],)

    def test_diagnostics_vmap_compatibility(self, diag_multiple_trajectories):
        """Test that diagnostics work with vmap."""

        def compute_ess_single(traj):
            return ess(traj, max_lag=_DIAG_MAX_LAG, per_spin=False)

        ess_per_chain = jax.vmap(compute_ess_single)(diag_multiple_trajectories)

        n_chains = diag_multiple_trajectories.shape[0]
        assert ess_per_chain.shape == (n_chains,)
        assert jnp.all(ess_per_chain > 0)

    def test_autocorrelation_constant_trajectory(self):
        """Test autocorrelation with constant trajectory."""
        constant_traj = jnp.ones((_DIAG_STEPS * 3, 3))
        acf = autocorrelation(constant_traj, max_lag=10, per_spin=False)
        assert not jnp.any(jnp.isnan(acf))

    def test_rhat_error_on_single_chain_no_split(self, diag_trajectory):
        """Test that R-hat raises error with 2D input and split_chains=False."""
        with pytest.raises(ValueError, match='split_chains'):
            rhat(diag_trajectory, split_chains=False)

    def test_rhat_error_on_insufficient_chains(self):
        """Test that R-hat raises error with less than 2 chains."""
        single_chain = jnp.ones((1, 100, 5))
        with pytest.raises(ValueError, match='at least 2 chains'):
            rhat(single_chain, split_chains=False)

    def test_split_rhat_error_insufficient_splits(self, diag_trajectory):
        """Test that split R-hat raises error with n_splits < 2."""
        with pytest.raises(ValueError, match='at least 2'):
            rhat(diag_trajectory, split_chains=True, n_splits=1)

    def test_split_rhat_error_short_trajectory(self):
        """Test that split R-hat raises error when each split segment has < 2 samples."""
        short_traj = jnp.ones((6, 5))
        with pytest.raises(ValueError, match='at least 2'):
            rhat(short_traj, split_chains=True, n_splits=4)

        # segment_length == 2 is the minimum accepted split size
        min_valid = jnp.ones((8, 5))
        assert rhat(min_valid, split_chains=True, n_splits=4).shape == (5,)

    def test_diagnostics_invalid_ndim_raises(self):
        """Diagnostic helpers reject 1D/4D arrays."""
        bad_1d = jnp.ones((20,))
        with pytest.raises(ValueError, match='2D'):
            autocorrelation(bad_1d)
        with pytest.raises(ValueError, match='2D'):
            integrated_autocorr_time(bad_1d)
        with pytest.raises(ValueError, match='2D'):
            ess(bad_1d)
        with pytest.raises(ValueError, match='2D'):
            summarize_diagnostics(bad_1d, verbose=False)

    def test_diagnostics_with_metropolis(self, diag_simple_model):
        """Test diagnostics work with Metropolis sampler."""
        key = jax.random.PRNGKey(789)
        trajectory = smp.advance_chain(
            diag_simple_model,
            n_steps=_DIAG_STEPS,
            return_trajectory=True,
            key=key,
            kernel=smp.MetropolisKernel(temperature=1.0),
        )

        ess_value = ess(trajectory, max_lag=_DIAG_MAX_LAG)
        iat = integrated_autocorr_time(trajectory, max_lag=_DIAG_MAX_LAG)
        rhat_value = rhat(trajectory, split_chains=True, n_splits=2)

        assert ess_value > 0
        assert iat > 0
        assert jnp.all(rhat_value > 0)

    def test_ess_iat_per_spin_consistency(self, diag_trajectory):
        """Test that per-spin ESS and IAT are consistent with averages."""
        ess_avg = ess(diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=False)
        ess_per_spin = ess(diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=True)
        assert jnp.allclose(ess_avg, jnp.mean(ess_per_spin), rtol=1e-5)

        iat_avg = integrated_autocorr_time(
            diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=False
        )
        iat_per_spin = integrated_autocorr_time(
            diag_trajectory, max_lag=_DIAG_MAX_LAG, per_spin=True
        )
        assert jnp.allclose(iat_avg, jnp.mean(iat_per_spin), rtol=1e-5)

    def test_short_iid_chain_iat_and_ess_bounded(self):
        """Short i.i.d. chains with n_samples <= max_lag must have IAT >= 1 and ESS <= n_samples."""
        key = jax.random.PRNGKey(0)
        n_samples, n_spins = 100, 10
        iid = 2.0 * jax.random.bernoulli(key, 0.5, shape=(n_samples, n_spins)) - 1.0

        iat_ps = integrated_autocorr_time(iid, max_lag=100, per_spin=True)
        ess_ps = ess(iid, max_lag=100, per_spin=True)

        assert jnp.all(jnp.isfinite(iat_ps))
        assert jnp.all(iat_ps >= 1.0)
        assert float(jnp.mean(iat_ps)) < 2.5
        assert jnp.all(ess_ps > 0.0)
        assert jnp.all(ess_ps <= n_samples)

    def test_frozen_constant_chains_report_not_converged(self):
        """Frozen zero-variance chains report IAT=inf, ESS=0, non-finite R-hat, converged=False."""
        frozen_same = jnp.ones((4, 100, 3))
        iat_vals = integrated_autocorr_time(frozen_same, max_lag=20, per_spin=True)
        ess_vals = ess(frozen_same, max_lag=20, per_spin=True)
        rhat_same = rhat(frozen_same, split_chains=False)
        summary_same = summarize_diagnostics(frozen_same, max_lag=20, verbose=False)

        assert jnp.all(jnp.isinf(iat_vals))
        assert jnp.all(ess_vals == 0.0)
        assert jnp.all(jnp.isnan(rhat_same))
        assert summary_same.converged is False
        assert summary_same.ess == 0.0

        # Chains frozen at different constants: W == 0, B > 0 -> acf == 1, IAT == inf, ESS == 0, rhat == inf
        frozen_diff = jnp.stack([jnp.ones((100, 3)), -jnp.ones((100, 3))])
        acf_diff = autocorrelation(frozen_diff, max_lag=20, per_spin=True)
        iat_diff = integrated_autocorr_time(frozen_diff, max_lag=20, per_spin=True)
        ess_diff = ess(frozen_diff, max_lag=20, per_spin=True)
        rhat_diff = rhat(frozen_diff, split_chains=False)
        summary_diff = summarize_diagnostics(frozen_diff, max_lag=20, verbose=False)
        assert jnp.allclose(acf_diff, 1.0, atol=1e-6)
        assert jnp.all(jnp.isinf(iat_diff))
        assert jnp.all(ess_diff == 0.0)
        assert jnp.all(jnp.isinf(rhat_diff))
        assert summary_diff.converged is False
        assert summary_diff.ess == 0.0

    def test_bimodal_stuck_ferromagnetic_chains_ess_reflects_poor_mixing(self):
        """Multi-chain ESS must drop far below M*N when chains are trapped in opposite modes."""
        n_spins = 6
        J = jnp.full((n_spins, n_spins), 0.7, dtype=jnp.float32)
        J = J.at[jnp.diag_indices(n_spins)].set(0.0)
        model = Ising(J=J, h=jnp.zeros(n_spins, dtype=jnp.float32))

        init_states = jnp.stack(
            [
                jnp.ones(n_spins, dtype=jnp.int32),
                jnp.ones(n_spins, dtype=jnp.int32),
                -jnp.ones(n_spins, dtype=jnp.int32),
                -jnp.ones(n_spins, dtype=jnp.int32),
            ]
        )
        chains = sample(
            model,
            Gibbs(n_samples=800, burn_in=10, thinning=1, n_chains=4),
            initial_state=init_states,
            return_chains=True,
            key=jax.random.PRNGKey(77),
        )
        total_samples = 4 * 200
        # Confirm chains stayed trapped in their initial modes while having non-zero thermal flips
        chain_means = jnp.mean(chains, axis=(1, 2))
        assert float(chain_means[0]) > 0.7 and float(chain_means[1]) > 0.7
        assert float(chain_means[2]) < -0.7 and float(chain_means[3]) < -0.7

        ess_val = float(ess(chains, max_lag=100, per_spin=False))
        summary = summarize_diagnostics(chains, max_lag=100, verbose=False)
        # Naive per-chain ESS sum would report ~90% efficiency; multi-chain ESS must be << M*N
        assert ess_val < 0.05 * total_samples
        assert summary.ess_per_sample < 0.05
        assert summary.converged is False

    def test_jointly_drifting_chains_detected_by_multichain_split_rhat(self):
        """4 jointly drifting chains fool unsplit R-hat but are caught by split R-hat."""
        key = jax.random.PRNGKey(314)
        n_chains, half, n_spins = 4, 100, 3
        k1, k2 = jax.random.split(key)
        # All 4 chains drift identically from mostly -1 in the first half to mostly +1 in the second
        first_half = (
            2 * jax.random.bernoulli(k1, 0.15, (n_chains, half, n_spins)) - 1
        ).astype(jnp.float32)
        second_half = (
            2 * jax.random.bernoulli(k2, 0.85, (n_chains, half, n_spins)) - 1
        ).astype(jnp.float32)
        drifting = jnp.concatenate([first_half, second_half], axis=1)

        rhat_unsplit = rhat(drifting, split_chains=False)
        rhat_split = rhat(drifting, split_chains=True)
        rhat_split_4 = rhat(drifting, split_chains=True, n_splits=4)
        summary = summarize_diagnostics(drifting, max_lag=20, verbose=False)

        assert jnp.all(rhat_unsplit < 1.05)
        assert jnp.all(rhat_split > 1.05)
        assert jnp.all(rhat_split_4 > 1.05)
        assert jnp.allclose(summary.rhat, rhat_split, atol=1e-6)
        assert summary.converged is False

        # Splitting a too-short 3D array raises; summarize_diagnostics falls back cleanly
        short_3d = jnp.array(
            [
                [[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]],
                [[-1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]],
            ],
            dtype=jnp.float32,
        )
        with pytest.raises(ValueError, match='split segment'):
            rhat(short_3d, split_chains=True, n_splits=2)
        short_summary = summarize_diagnostics(short_3d, max_lag=2, verbose=False)
        assert jnp.allclose(
            short_summary.rhat, rhat(short_3d, split_chains=False), atol=1e-6
        )

    def test_rhat_and_summarize_validation_and_repr(self, diag_trajectory):
        """rhat/summarize_diagnostics reject short or empty chains and DiagnosticsSummary repr is compact."""
        with pytest.raises(ValueError, match='at least 2 samples'):
            rhat(jnp.ones((2, 1, 3)), split_chains=False)
        with pytest.raises(ValueError, match='at least 1 chain'):
            summarize_diagnostics(jnp.ones((0, 20, 3)), verbose=False)
        with pytest.raises(ValueError, match='at least 2 samples'):
            summarize_diagnostics(jnp.ones((2, 1, 3)), verbose=False)
        with pytest.raises(ValueError, match='at least 4 samples'):
            summarize_diagnostics(jnp.ones((1, 3)), verbose=False)
        with pytest.raises(ValueError, match='at least 4 samples'):
            summarize_diagnostics(jnp.ones((3, 3)), verbose=False)
        with pytest.raises(ValueError, match='at least 4 samples'):
            summarize_diagnostics(jnp.ones((1, 3, 3)), verbose=False)

        summary = summarize_diagnostics(
            diag_trajectory, max_lag=_DIAG_MAX_LAG, verbose=False
        )
        rep = repr(summary)
        assert rep.startswith('DiagnosticsSummary(')
        assert 'Array(' not in rep
        assert 'converged=' in rep

    def test_summarize_diagnostics_default_silent_short_2d_and_numpy(self, capsys):
        """summarize_diagnostics defaults to verbose=False, handles len-6 2D chains, and accepts NumPy."""
        short_np = np.array(
            [
                [1, -1, 1],
                [-1, 1, -1],
                [1, 1, -1],
                [-1, -1, 1],
                [1, -1, -1],
                [-1, 1, 1],
            ],
            dtype=np.int8,
        )
        # Default verbose=False emits nothing to stdout
        summary = summarize_diagnostics(short_np)  # type: ignore[arg-type]
        captured = capsys.readouterr()
        assert captured.out == ''
        assert isinstance(summary, DiagnosticsSummary)
        assert summary.n_chains == 1
        assert summary.n_samples == 6
        assert summary.n_spins == 3
        assert jnp.all(jnp.isfinite(summary.rhat))
        assert summary.ess > 0.0

        # verbose=True prints formatted summary
        summarize_diagnostics(short_np, verbose=True)  # type: ignore[arg-type]
        captured_verbose = capsys.readouterr()
        assert 'MCMC Diagnostics Summary' in captured_verbose.out

        # All public diagnostics accept plain NumPy arrays and rhat uses `trajectory=`
        assert autocorrelation(short_np, max_lag=3).shape == (4,)  # type: ignore[arg-type]
        assert float(integrated_autocorr_time(short_np, max_lag=3)) >= 1.0  # type: ignore[arg-type]
        assert float(ess(short_np, max_lag=3)) > 0.0  # type: ignore[arg-type]
        r_split = rhat(short_np, n_splits=2)  # type: ignore[arg-type]
        r_kw = rhat(trajectory=short_np, split_chains=True)  # type: ignore[arg-type]
        assert jnp.allclose(r_split, r_kw, atol=1e-6)

    def test_biased_acf_bounded_and_max_lag_validation(self):
        """Biased 1/N ACF stays in [-1, 1] on short/persistent chains; invalid max_lag raises."""
        key = jax.random.PRNGKey(0)
        iid_short = 2.0 * jax.random.bernoulli(key, 0.5, shape=(10, 10)) - 1.0
        persistent = jnp.array([-1.0] + [1.0] * 18 + [-1.0])[:, None]
        for traj in (iid_short, persistent):
            acf_vals = autocorrelation(traj, max_lag=100, per_spin=True)
            assert jnp.all(jnp.abs(acf_vals) <= 1.0 + 1e-6)

        valid_traj = jnp.ones((30, 2))
        for bad_lag in (-1, -5, True, False):
            with pytest.raises(ValueError, match='max_lag'):
                autocorrelation(valid_traj, max_lag=bad_lag)
            with pytest.raises(ValueError, match='max_lag'):
                integrated_autocorr_time(valid_traj, max_lag=bad_lag)
            with pytest.raises(ValueError, match='max_lag'):
                ess(valid_traj, max_lag=bad_lag)
            with pytest.raises(ValueError, match='max_lag'):
                summarize_diagnostics(valid_traj, max_lag=bad_lag, verbose=False)


class TestParallelChains:
    """Test suite for parallel-chain sampling (`n_chains`, `return_chains`)."""

    @pytest.mark.parametrize(
        'spec_cls', [Gibbs, Metropolis], ids=['gibbs', 'metropolis']
    )
    def test_parallel_chain_layout_and_randomness(self, five_spin_model, spec_cls):
        key = jax.random.PRNGKey(1)
        spec = spec_cls(n_samples=800, burn_in=40, thinning=2, n_chains=4)
        flat = sample(five_spin_model, spec, key=key)
        chains = sample(five_spin_model, spec, return_chains=True, key=key)

        assert flat.shape == (800, 5)
        assert chains.shape == (4, 200, 5)
        assert jnp.array_equal(flat, chains.reshape(800, 5))
        assert jnp.all((flat == -1) | (flat == 1))
        assert not jnp.array_equal(chains[0], chains[1])

    @pytest.mark.parametrize(
        'spec_cls', [Gibbs, Metropolis], ids=['gibbs', 'metropolis']
    )
    def test_shapes_single_chain_return_chains(self, ferromagnetic_model, spec_cls):
        """n_chains=1 with return_chains=True keeps a leading axis of size 1."""
        key = jax.random.PRNGKey(1)
        samples = sample(
            ferromagnetic_model,
            spec_cls(n_samples=_ENS_SAMPLES, burn_in=10, thinning=1, n_chains=1),
            return_chains=True,
            key=key,
        )
        assert samples.shape == (1, _ENS_SAMPLES, 2)

    @pytest.mark.parametrize(
        'spec_cls', [Gibbs, Metropolis], ids=['gibbs', 'metropolis']
    )
    def test_initial_state_1d_broadcasts(self, five_spin_model, spec_cls):
        """A single (n_spins,) initial_state is broadcast to every chain without error."""
        key = jax.random.PRNGKey(2)
        initial_state = jnp.array([1, -1, 1, -1, 1])
        samples = sample(
            five_spin_model,
            spec_cls(n_samples=800, burn_in=40, thinning=2, n_chains=4),
            initial_state=initial_state,
            return_chains=True,
            key=key,
        )
        assert samples.shape == (4, 200, 5)
        assert not (
            jnp.array_equal(samples[0], samples[1])
            and jnp.array_equal(samples[1], samples[2])
        )

    @pytest.mark.parametrize(
        'spec_cls', [Gibbs, Metropolis], ids=['gibbs', 'metropolis']
    )
    def test_initial_state_2d_per_chain(self, five_spin_model, spec_cls):
        """A (n_chains, n_spins) initial_state gives each chain its own start."""
        key = jax.random.PRNGKey(3)
        initial_state = jnp.array(
            [
                [1, -1, 1, -1, 1],
                [-1, -1, 1, 1, -1],
                [1, 1, -1, -1, 1],
                [-1, 1, -1, 1, -1],
            ]
        )
        samples = sample(
            five_spin_model,
            spec_cls(n_samples=800, burn_in=40, thinning=2, n_chains=4),
            initial_state=initial_state,
            return_chains=True,
            key=key,
        )
        assert samples.shape == (4, 200, 5)

    @pytest.mark.parametrize(
        'spec_cls', [Gibbs, Metropolis], ids=['gibbs', 'metropolis']
    )
    def test_initial_state_wrong_shape_raises(self, five_spin_model, spec_cls):
        """An initial_state whose leading dimension doesn't match n_chains is rejected."""
        key = jax.random.PRNGKey(4)
        bad_initial_state = jnp.ones((2, 5))
        with pytest.raises(ValueError):
            sample(
                five_spin_model,
                spec_cls(n_samples=800, burn_in=40, thinning=2, n_chains=4),
                initial_state=bad_initial_state,
                key=key,
            )

    @pytest.mark.parametrize(
        'spec_cls', [Gibbs, Metropolis], ids=['gibbs', 'metropolis']
    )
    def test_n_chains_and_divisibility_validation(self, spec_cls):
        """n_chains < 1 and non-divisible n_samples are rejected eagerly."""
        with pytest.raises(ValueError, match='n_chains'):
            spec_cls(n_samples=5, n_chains=0)
        with pytest.raises(ValueError, match='divisible'):
            spec_cls(n_samples=10, n_chains=3)

    @pytest.mark.parametrize(
        'spec_cls', [Gibbs, Metropolis], ids=['gibbs', 'metropolis']
    )
    def test_single_chain_initial_state_validation(self, ferromagnetic_model, spec_cls):
        """n_chains=1 shares the same initial_state shape rules as n_chains > 1."""
        key = jax.random.PRNGKey(6)
        samples = sample(
            ferromagnetic_model,
            spec_cls(n_samples=_ENS_SAMPLES, burn_in=10, thinning=1, n_chains=1),
            initial_state=jnp.ones((1, 2)),
            return_chains=True,
            key=key,
        )
        assert samples.shape == (1, _ENS_SAMPLES, 2)

        with pytest.raises(ValueError):
            sample(
                ferromagnetic_model,
                spec_cls(n_samples=_ENS_SAMPLES, burn_in=10, thinning=1, n_chains=1),
                initial_state=jnp.ones((2, 2)),
                key=key,
            )

    @pytest.mark.parametrize(
        'spec_cls', [Gibbs, Metropolis], ids=['gibbs', 'metropolis']
    )
    def test_clamping_holds_in_all_chains(self, five_spin_model, spec_cls):
        """Both Gibbs and Metropolis clamp_spins hold identically across all parallel chains."""
        key = jax.random.PRNGKey(9)
        samples = sample(
            five_spin_model,
            spec_cls(n_samples=800, burn_in=40, thinning=2, n_chains=4),
            clamp_spins={1: -1},
            return_chains=True,
            key=key,
        )
        assert samples.shape == (4, 200, 5)
        assert jnp.all(samples[:, :, 1] == -1)

    def test_parallel_chains_rhat_well_mixed(self):
        """return_chains=True output feeds directly into rhat and summarize_diagnostics."""
        n = 5
        key_J, key_sample = jax.random.split(jax.random.PRNGKey(2027))

        A = jax.random.normal(key_J, (n, n)) * 0.2
        J = (A + A.T) / 2
        J = J.at[jnp.diag_indices(n)].set(0.0)
        model = Ising(J=J, h=jnp.zeros(n))

        samples = sample(
            model,
            Gibbs(n_samples=800, burn_in=40, thinning=2, n_chains=4),
            return_chains=True,
            key=key_sample,
        )
        assert samples.shape == (4, 200, 5)

        rhat_unsplit = rhat(samples, split_chains=False)
        rhat_split = rhat(samples, split_chains=True)
        assert jnp.all(rhat_unsplit < 1.2)
        assert jnp.all(rhat_split < 1.2)
        summary = summarize_diagnostics(samples, max_lag=10, verbose=False)
        assert summary.n_chains == 4
        assert jnp.allclose(summary.rhat, rhat_split, atol=1e-6)

    def test_metropolis_ensemble_parallel_matches_exact_moments(self):
        """Stationarity check for the vmapped multi-chain Metropolis path."""
        n = 5
        key_J, key_h, key_sample = jax.random.split(jax.random.PRNGKey(4242), 3)

        A = jax.random.normal(key_J, (n, n)) * 0.4
        J = (A + A.T) / 2
        J = J.at[jnp.diag_indices(n)].set(0.0)
        h = jax.random.normal(key_h, (n,)) * 0.1
        model = Ising(J=J, h=h)

        samples = sample(
            model,
            Metropolis(n_samples=800, burn_in=40, thinning=2, n_chains=4),
            key=key_sample,
        )
        assert samples.shape == (800, 5)

        m_sampled = jnp.mean(samples, axis=0)
        samples_f = samples.astype(jnp.float32)
        corr_sampled = jnp.einsum('si,sj->ij', samples_f, samples_f) / samples.shape[0]
        m_exact, corr_exact = exact_moments(model)

        assert jnp.max(jnp.abs(m_sampled - m_exact)) < 0.12
        assert jnp.max(jnp.abs(corr_sampled - corr_exact)) < 0.12

    @pytest.mark.parametrize(
        'bad_temp', [0.0, -1.0, float('nan'), float('inf'), -float('inf')]
    )
    def test_samplers_reject_invalid_or_nonfinite_temperature(self, bad_temp):
        """Both Gibbs and Metropolis samplers reject non-positive, NaN, and infinite temperatures."""
        model = Ising(J=jnp.zeros((2, 2)), h=jnp.zeros(2))
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match='temperature'):
            smp.advance_chain(
                model, n_steps=1, key=key, kernel=smp.GibbsKernel(temperature=bad_temp)
            )
        with pytest.raises(ValueError, match='temperature'):
            Gibbs(n_samples=1, burn_in=0, thinning=1, temperature=bad_temp)
        with pytest.raises(ValueError, match='temperature'):
            smp.advance_chain(
                model,
                n_steps=1,
                key=key,
                kernel=smp.MetropolisKernel(temperature=bad_temp),
            )
        with pytest.raises(ValueError, match='temperature'):
            Metropolis(n_samples=1, burn_in=0, thinning=1, temperature=bad_temp)
        with pytest.raises(ValueError, match='temperature'):
            acceptance_rate(model, n_steps=1, key=key, temperature=bad_temp)

    @pytest.mark.parametrize(
        'bad_clamp',
        [
            {2: 1},
            {-1: 1},
            {True: 1},
            {0: 42},
            {0: 0},
            {0: True},
            {0: False},
        ],
    )
    def test_samplers_validate_clamp_spins(self, ferromagnetic_model, bad_clamp):
        """Gibbs and Metropolis advance_chain/sample validate clamp_spins keys and binary values."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match='clamp_spins'):
            smp.advance_chain(
                ferromagnetic_model,
                n_steps=1,
                clamp_spins=bad_clamp,
                key=key,
                kernel=smp.GibbsKernel(),
            )
        with pytest.raises(ValueError, match='clamp_spins'):
            sample(
                ferromagnetic_model,
                Gibbs(n_samples=2, burn_in=0, thinning=1),
                clamp_spins=bad_clamp,
                key=key,
            )
        with pytest.raises(ValueError, match='clamp_spins'):
            smp.advance_chain(
                ferromagnetic_model,
                n_steps=1,
                clamp_spins=bad_clamp,
                key=key,
                kernel=smp.MetropolisKernel(),
            )
        with pytest.raises(ValueError, match='clamp_spins'):
            sample(
                ferromagnetic_model,
                Metropolis(n_samples=2, burn_in=0, thinning=1),
                clamp_spins=bad_clamp,
                key=key,
            )

    @pytest.mark.parametrize(
        'kernel', [smp.GibbsKernel, smp.MetropolisKernel], ids=['gibbs', 'metropolis']
    )
    def test_evolve_validates_initial_state(self, ferromagnetic_model, kernel):
        """advance_chain validates 1D/2D initial_state shape, binary spins, and rounds near-±1 floats."""
        key = jax.random.PRNGKey(0)
        with pytest.raises(ValueError, match='length'):
            smp.advance_chain(
                ferromagnetic_model,
                n_steps=1,
                initial_state=jnp.ones((3,)),
                key=key,
                kernel=kernel(),
            )
        with pytest.raises(ValueError, match='shape'):
            smp.advance_chain(
                ferromagnetic_model,
                n_steps=1,
                initial_state=jnp.ones((2, 3)),
                key=key,
                kernel=kernel(),
            )
        with pytest.raises(ValueError, match='shape'):
            smp.advance_chain(
                ferromagnetic_model,
                n_steps=1,
                initial_state=jnp.ones((1, 1, 2)),
                key=key,
                kernel=kernel(),
            )
        with pytest.raises(ValueError, match='n_trajectories'):
            smp.advance_chain(
                ferromagnetic_model,
                n_steps=1,
                initial_state=jnp.ones((2, 2)),
                n_trajectories=3,
                key=key,
                kernel=kernel(),
            )
        # Valid 2D initial_state (B, N) runs batched trajectories cleanly
        out_2d = smp.advance_chain(
            ferromagnetic_model,
            n_steps=1,
            initial_state=jnp.ones((1, 2)),
            key=key,
            kernel=kernel(),
        )
        assert out_2d.shape == (1, 2)
        with pytest.raises(ValueError, match='binary spins'):
            smp.advance_chain(
                ferromagnetic_model,
                n_steps=1,
                initial_state=jnp.array([0.5, -0.5]),
                key=key,
                kernel=kernel(),
            )
        with pytest.raises(ValueError, match='binary spins'):
            smp.advance_chain(
                ferromagnetic_model,
                n_steps=1,
                initial_state=jnp.array([True, False]),
                key=key,
                kernel=kernel(),
            )
        with pytest.raises(ValueError, match='binary spins'):
            smp.advance_chain(
                ferromagnetic_model,
                n_steps=1,
                initial_state=jnp.array([1j, -1j], dtype=jnp.complex64),
                key=key,
                kernel=kernel(),
            )
        # Float spins within 1e-6 of ±1 round cleanly to ±1 rather than truncating to 0
        near_binary = jnp.array([1.0 - 1e-7, -1.0 + 1e-7], dtype=jnp.float32)
        out = smp.advance_chain(
            ferromagnetic_model,
            n_steps=0,
            initial_state=near_binary,
            key=key,
            kernel=kernel(),
        )
        assert jnp.array_equal(out, jnp.array([1, -1], dtype=jnp.int32))
