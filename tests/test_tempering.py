"""Tests for Parallel Tempering and Thermodynamic / Stepping-Stone estimators."""

import warnings
from dataclasses import FrozenInstanceError

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import jax_spin.estimation as estimation_mod
import jax_spin.estimation._protocols as protocols_mod
import jax_spin.sampling as sampling_mod
from jax_spin import sampling as smp
from jax_spin.estimation import (
    HasLogZ,
    PTLogZResult,
    bits_per_spin,
    log_partition,
    log_partition_from_pt,
    nll,
)
from jax_spin.estimation import moments as exact_moments
from jax_spin.models import (
    Independent,
    Ising,
    NonlinearIsing,
    PiecewiseLinearPotential,
    SpinModel,
)
from jax_spin.sampling import ParallelTempering, PTResult, sample

# Shared PT shapes to maximize XLA JIT cache reuse across tests
_PT_N = 6
_PT_N_BETAS = 8
_PT_N_SAMPLES = 500
_PT_BURN_IN = 80


@pytest.fixture
def enable_x64():
    """Temporarily enable 64-bit JAX precision and restore the prior state on teardown."""
    previous = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
        yield
    finally:
        jax.config.update('jax_enable_x64', previous)


@pytest.fixture
def disable_x64():
    """Temporarily disable 64-bit JAX precision and restore the prior state on teardown."""
    previous = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', False)
    try:
        yield
    finally:
        jax.config.update('jax_enable_x64', previous)


def _make_ising(n_spins: int, coupling_scale: float = 0.3, seed: int = 0) -> Ising:
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    raw = coupling_scale * jax.random.normal(k1, (n_spins, n_spins))
    J = 0.5 * (raw + raw.T)
    J = J.at[jnp.diag_indices(n_spins)].set(0.0)
    h = 0.25 * jax.random.normal(k2, (n_spins,))
    return Ising(J=J, h=h)


def _make_custom(n_spins: int, seed: int = 1) -> NonlinearIsing:
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    J = 0.22 * jax.random.normal(k1, (n_spins, n_spins))
    J = J.at[jnp.diag_indices(n_spins)].set(0.0)
    h = 0.15 * jax.random.normal(k2, (n_spins,))
    potential = PiecewiseLinearPotential(
        jnp.array([-2.0, -0.6, 0.6, 2.0]),
        jnp.array([-0.35, 0.45, -0.25, 0.5]),
    )
    return NonlinearIsing(J=J, h=h, potential=potential)


def test_pt_stationarity_frustrated_ising(enable_x64):
    """Target replica moments match exact enumeration on a frustrated Ising model."""
    model = _make_ising(_PT_N, coupling_scale=0.35, seed=10)
    exact_m, exact_corr = exact_moments(model)

    res = sample(
        model,
        ParallelTempering(
            n_betas=_PT_N_BETAS,
            n_samples=_PT_N_SAMPLES,
            burn_in=_PT_BURN_IN,
            thinning=1,
            n_sweeps_per_round=_PT_N,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(11),
    )

    assert isinstance(res, PTResult)
    assert res.samples.shape == (_PT_N_SAMPLES, _PT_N)
    assert res.final_states.shape == (_PT_N_BETAS, _PT_N)
    assert res.swap_rates.shape == (_PT_N_BETAS - 1,)
    assert res.betas.shape == (_PT_N_BETAS,)
    assert res.delta_energies.shape == (_PT_N_BETAS, _PT_N_SAMPLES)
    assert jnp.allclose(res.base_log_z, _PT_N * jnp.log(2.0), atol=1e-12)
    assert bool(jnp.all((res.samples == -1) | (res.samples == 1)))
    assert bool(jnp.all((res.swap_rates > 0.2) & (res.swap_rates <= 1.0)))

    samples_f = res.samples.astype(jnp.float64)
    emp_m = jnp.mean(samples_f, axis=0)
    emp_corr = (samples_f.T @ samples_f) / _PT_N_SAMPLES

    assert jnp.allclose(emp_m, exact_m, atol=0.14)
    assert jnp.allclose(emp_corr, exact_corr, atol=0.14)


def test_pt_stationarity_and_log_partition_custom_potential(enable_x64):
    """Target moments and zero-recompute SS/TI log-partition match exact on NonlinearIsing."""
    model = _make_custom(_PT_N, seed=12)
    base = Independent(jnp.linspace(-0.2, 0.2, _PT_N))
    exact_m, exact_corr = exact_moments(model)
    exact_lz = log_partition(model).log_z

    res = sample(
        model,
        ParallelTempering(
            base=base,
            n_betas=_PT_N_BETAS,
            n_samples=_PT_N_SAMPLES,
            burn_in=_PT_BURN_IN,
            thinning=1,
            n_sweeps_per_round=_PT_N,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(13),
    )

    assert jnp.allclose(res.base_log_z, base.exact_log_partition(), atol=1e-12)
    samples_f = res.samples.astype(jnp.float64)
    emp_m = jnp.mean(samples_f, axis=0)
    emp_corr = (samples_f.T @ samples_f) / _PT_N_SAMPLES

    assert jnp.allclose(emp_m, exact_m, atol=0.14)
    assert jnp.allclose(emp_corr, exact_corr, atol=0.14)

    # Postprocess the same run with and without a block bootstrap
    pt_lz_point = log_partition_from_pt(res)
    assert isinstance(pt_lz_point, HasLogZ)
    pt_lz_boot = log_partition_from_pt(res, block_size=8, key=jax.random.PRNGKey(61))
    assert jnp.allclose(pt_lz_point.log_z, pt_lz_boot.log_z, atol=1e-12)
    assert jnp.allclose(pt_lz_point.log_z_ti, pt_lz_boot.log_z_ti, atol=1e-12)
    assert jnp.allclose(pt_lz_point.swap_rates, res.swap_rates, atol=1e-12)
    assert jnp.abs(pt_lz_point.log_z - exact_lz) < 0.08
    assert jnp.abs(pt_lz_point.log_z_ti - exact_lz) < 0.12

    # End-to-end chain: PTResult -> log_partition -> nll -> bits_per_spin
    nll_val = nll(res.samples, model, log_z=pt_lz_point)
    bps_val = bits_per_spin(nll_val, model)
    assert jnp.allclose(
        nll_val, nll(res.samples, model, log_z=pt_lz_point.log_z), atol=1e-12
    )
    assert jnp.allclose(bps_val, bits_per_spin(nll_val, model.n_spins), atol=1e-12)


def test_pt_bimodal_ferromagnet_mixing_vs_gibbs(enable_x64):
    """PT mixes across +1/-1 ferromagnetic modes while single-temp Gibbs gets trapped."""
    # Explicit dtype=float64 avoids weak_type=True recompile of _run_pt
    J = jnp.full((_PT_N, _PT_N), 0.8, dtype=jnp.float64)
    J = J.at[jnp.diag_indices(_PT_N)].set(0.0)
    h = jnp.zeros(_PT_N, dtype=jnp.float64)
    model = Ising(J=J, h=h)
    exact_m, exact_corr = exact_moments(model)

    # 1D initial_state broadcasts to all replicas
    all_plus_1d = jnp.ones((_PT_N,), dtype=jnp.int32)
    pt_res = sample(
        model,
        ParallelTempering(
            n_betas=_PT_N_BETAS,
            n_samples=_PT_N_SAMPLES,
            burn_in=_PT_BURN_IN,
            thinning=1,
            n_sweeps_per_round=_PT_N,
            sweep_units=False,
        ),
        initial_state=all_plus_1d,
        key=jax.random.PRNGKey(20),
    )

    # PT achieves healthy swap rates and visits both +1 and -1 modes symmetrically
    assert float(jnp.min(pt_res.swap_rates)) > 0.2
    samples_f = pt_res.samples.astype(jnp.float64)
    magnetizations = jnp.mean(samples_f, axis=1)
    frac_plus = float(jnp.mean(magnetizations > 0.5))
    frac_minus = float(jnp.mean(magnetizations < -0.5))
    assert frac_plus > 0.25
    assert frac_minus > 0.25
    assert jnp.allclose(jnp.mean(samples_f, axis=0), exact_m, atol=0.3)
    emp_corr = (samples_f.T @ samples_f) / _PT_N_SAMPLES
    assert jnp.allclose(emp_corr, exact_corr, atol=0.08)

    # Single-temperature Gibbs started in all-+1 gets trapped in the +1 mode
    gibbs_traj = smp.advance_chain(
        model,
        n_steps=80 * _PT_N,
        initial_state=jnp.ones(_PT_N, dtype=jnp.int32),
        return_trajectory=True,
        key=jax.random.PRNGKey(21),
        kernel=smp.GibbsKernel(sweep_units=False),
    )
    gibbs_mag = float(jnp.mean(gibbs_traj))
    assert gibbs_mag > 0.9


def test_base_equals_target_is_exact(enable_x64):
    """When base == target, swap rates are 1.0 and both log-Z estimators are exact."""
    h = jnp.array([0.4, -0.6, 0.2, 0.8, -0.3, 0.1], dtype=jnp.float64)
    base = Independent(h)
    # J=0 Ising has H_1(s) == H_0(s) identically and reuses the compiled Ising PT cache
    target = Ising(J=jnp.zeros((_PT_N, _PT_N), dtype=jnp.float64), h=h)
    exact_lz = base.exact_log_partition()

    pt_res = sample(
        target,
        ParallelTempering(
            base=base,
            n_betas=_PT_N_BETAS,
            n_samples=_PT_N_SAMPLES,
            burn_in=0,
            n_sweeps_per_round=_PT_N,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(30),
    )
    assert jnp.allclose(pt_res.swap_rates, 1.0, atol=1e-12)
    assert jnp.all(pt_res.delta_energies == 0.0)
    assert jnp.allclose(pt_res.base_log_z, exact_lz, atol=1e-12)

    result = log_partition_from_pt(pt_res, block_size=4, key=jax.random.key(31))
    assert jnp.allclose(result.log_z, exact_lz, atol=1e-12)
    assert jnp.allclose(result.log_z_ti, exact_lz, atol=1e-12)
    assert float(result.log_z_std) == 0.0
    assert float(result.log_z_ti_std) == 0.0


def test_two_betas_all_replicas_initial_state_and_thinning(enable_x64):
    """Cover n_betas=2 (no div-by-zero), return_all_replicas, 2D initial_state, thinning>1."""
    model = _make_ising(_PT_N, coupling_scale=0.25, seed=40)
    base = Independent(jnp.linspace(-0.2, 0.2, _PT_N))
    init_states = jnp.array(
        [
            [1, -1, 1, -1, 1, -1],
            [-1, 1, -1, 1, -1, 1],
        ],
        dtype=jnp.int32,
    )

    res = sample(
        model,
        ParallelTempering(
            base=base,
            n_betas=2,
            n_samples=20,
            burn_in=0,
            thinning=2,
            sweep_units=False,
        ),
        initial_state=init_states,
        return_all_replicas=True,
        key=jax.random.PRNGKey(41),
    )

    assert res.samples.shape == (2, 20, _PT_N)
    assert res.final_states.shape == (2, _PT_N)
    assert res.swap_rates.shape == (1,)
    assert res.betas.shape == (2,)
    assert res.delta_energies.shape == (2, 20)
    assert bool(jnp.isfinite(res.swap_rates[0]))
    assert 0.0 <= float(res.swap_rates[0]) <= 1.0
    assert jnp.array_equal(res.final_states, res.samples[:, -1, :])

    # Verify delta_energies matches H_1(s) - H_0(s) after swaps at every replica and sample
    flat_samples = res.samples.reshape(-1, _PT_N)
    expected_dh = (
        eqx.filter_vmap(model.energy)(flat_samples)
        - eqx.filter_vmap(base.energy)(flat_samples)
    ).reshape(2, 20)
    assert jnp.allclose(res.delta_energies, expected_dh, atol=1e-12)


def test_pt_log_partition_accuracy_ising(enable_x64):
    """Both Stepping-Stone and TI agree with exact log_partition on Ising."""
    model = _make_ising(_PT_N, coupling_scale=0.25, seed=50)
    exact_lz = log_partition(model).log_z

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        # Reuses exact same Ising PT JIT cache as stationarity test
        pt_res = log_partition(
            model,
            ParallelTempering(
                n_betas=_PT_N_BETAS,
                n_samples=_PT_N_SAMPLES,
                burn_in=_PT_BURN_IN,
                thinning=1,
                n_sweeps_per_round=_PT_N,
                sweep_units=False,
            ),
            key=jax.random.PRNGKey(51),
        )
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) == 0
    assert isinstance(pt_res, PTLogZResult)
    assert pt_res.log_z.dtype == jnp.float64
    assert pt_res.log_z_ti.dtype == jnp.float64
    assert pt_res.swap_rates.shape == (_PT_N_BETAS - 1,)
    assert pt_res.betas.shape == (_PT_N_BETAS,)
    assert pt_res.log_z_std is None
    assert pt_res.log_z_ti_std is None

    assert jnp.abs(pt_res.log_z - exact_lz) < 0.08
    assert jnp.abs(pt_res.log_z_ti - exact_lz) < 0.1


def test_float32_warnings_single_emission(disable_x64):
    """Convenience and post-processing routes each warn once in float32."""
    model = _make_ising(4, coupling_scale=0.2, seed=70)
    with warnings.catch_warnings(record=True) as caught_pt:
        warnings.simplefilter('always')
        res = log_partition(
            model,
            ParallelTempering(n_betas=2, n_samples=10, burn_in=0, sweep_units=False),
            key=jax.random.PRNGKey(71),
        )
    pt_warnings = [w for w in caught_pt if issubclass(w.category, UserWarning)]
    assert len(pt_warnings) == 1
    assert 'jax_enable_x64' in str(pt_warnings[0].message)
    assert res.log_z.dtype == jnp.float32
    assert res.log_z_ti.dtype == jnp.float32
    assert res.betas.dtype == jnp.float32

    pt_raw = sample(
        model,
        ParallelTempering(
            n_betas=2,
            n_samples=10,
            burn_in=0,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(72),
    )
    with warnings.catch_warnings(record=True) as caught_pt_reuse:
        warnings.simplefilter('always')
        res_reuse = log_partition_from_pt(pt_raw)
    assert len([w for w in caught_pt_reuse if issubclass(w.category, UserWarning)]) == 1
    assert res_reuse.log_z.dtype == jnp.float32


def test_pt_results_are_frozen_with_compact_repr(enable_x64):
    """PTResult and PTLogZResult have compact reprs without dumping raw arrays."""
    model = _make_ising(4, seed=95)
    pt_res = sample(
        model,
        ParallelTempering(
            n_betas=3,
            n_samples=10,
            burn_in=0,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(96),
    )
    with pytest.raises(FrozenInstanceError):
        pt_res.base_log_z = jnp.asarray(0.0)  # type: ignore[misc]
    pt_repr = repr(pt_res)
    assert pt_repr.startswith('PTResult(')
    assert 'Array(' not in pt_repr
    assert 'mean_swap_rate=' in pt_repr

    lz_res = log_partition_from_pt(pt_res)
    with pytest.raises(FrozenInstanceError):
        lz_res.log_z = jnp.asarray(0.0)  # type: ignore[misc]
    lz_repr = repr(lz_res)
    assert lz_repr.startswith('PTLogZResult(')
    assert 'Array(' not in lz_repr
    assert 'log_z=' in lz_repr
    assert 'log_z_std=None' in lz_repr

    lz_boot = log_partition_from_pt(pt_res, block_size=2, key=jax.random.PRNGKey(97))
    lz_boot_repr = repr(lz_boot)
    assert f'log_z_std={float(lz_boot.log_z_std):.4f}' in lz_boot_repr
    assert f'log_z_ti_std={float(lz_boot.log_z_ti_std):.4f}' in lz_boot_repr


def test_validation_errors(enable_x64):
    """Invalid arguments raise ValueError for parallel_tempering and thermo estimators."""
    model = _make_ising(4, seed=90)
    key = jax.random.PRNGKey(91)

    with pytest.raises(ValueError, match='n_samples'):
        ParallelTempering(n_samples=0)
    with pytest.raises(ValueError, match='burn_in'):
        ParallelTempering(burn_in=-1)
    with pytest.raises(ValueError, match='thinning'):
        ParallelTempering(thinning=0)
    with pytest.raises(ValueError, match='n_sweeps_per_round'):
        ParallelTempering(n_sweeps_per_round=0)
    with pytest.raises(ValueError, match='n_betas'):
        ParallelTempering(n_betas=1)
    with pytest.raises(ValueError, match='same number of spins'):
        sample(model, ParallelTempering(base=Independent(jnp.zeros(3))), key=key)
    with pytest.raises(ValueError, match='1D'):
        ParallelTempering(betas=jnp.array([[0.0, 1.0]]))
    with pytest.raises(ValueError, match='length >= 2'):
        ParallelTempering(betas=jnp.array([0.0]))
    with pytest.raises(ValueError, match='finite'):
        ParallelTempering(betas=jnp.array([0.0, jnp.nan, 1.0]))
    with pytest.raises(ValueError, match='start at 0.0'):
        ParallelTempering(betas=jnp.array([0.1, 1.0]))
    with pytest.raises(ValueError, match='end at 1.0'):
        ParallelTempering(betas=jnp.array([0.0, 0.9]))
    with pytest.raises(ValueError, match='non-decreasing'):
        ParallelTempering(betas=jnp.array([0.0, 0.7, 0.3, 1.0]))
    with pytest.raises(ValueError, match='2D initial_state must have shape'):
        sample(
            model, ParallelTempering(n_betas=4), initial_state=jnp.ones((3, 4)), key=key
        )
    with pytest.raises(ValueError, match='1D initial_state must have shape'):
        sample(
            model, ParallelTempering(n_betas=4), initial_state=jnp.ones((3,)), key=key
        )
    with pytest.raises(ValueError, match='initial_state must be None, 1D'):
        sample(
            model,
            ParallelTempering(n_betas=4),
            initial_state=jnp.ones((2, 2, 4)),
            key=key,
        )
    with pytest.raises(ValueError, match='binary spins'):
        sample(
            model,
            ParallelTempering(n_betas=2),
            initial_state=jnp.zeros((2, 4)),
            key=key,
        )
    with pytest.raises(ValueError, match='binary spins'):
        sample(
            model,
            ParallelTempering(n_betas=2),
            initial_state=jnp.ones((4,), dtype=jnp.bool_),
            key=key,
        )
    with pytest.raises(ValueError, match='binary spins'):
        sample(
            model,
            ParallelTempering(n_betas=2),
            initial_state=jnp.full((2, 4), 1j, dtype=jnp.complex64),
            key=key,
        )
    with pytest.raises(ValueError, match='clamp_spins'):
        sample(model, ParallelTempering(n_betas=2), clamp_spins={0: 1}, key=key)
    with pytest.raises(ValueError, match='return_chains'):
        sample(model, ParallelTempering(n_betas=2), return_chains=True, key=key)
    # Near-±1 float initial_state within 1e-6 tolerance is accepted cleanly
    near_init = jnp.array([1.0 - 1e-7, -1.0 + 1e-7, 1.0, -1.0], dtype=jnp.float32)
    pt_near = sample(
        model,
        ParallelTempering(n_betas=2, n_samples=2, burn_in=0, sweep_units=False),
        initial_state=near_init,
        key=key,
    )
    assert pt_near.samples.shape == (2, 4)
    assert 'HasNSpins' not in estimation_mod.__all__
    assert not hasattr(protocols_mod, 'HasNSpins')
    assert 'HasLogZ' in estimation_mod.__all__
    assert 'LogZMethod' in estimation_mod.__all__
    assert 'ParallelTempering' in estimation_mod.__all__
    assert estimation_mod.ParallelTempering is ParallelTempering
    assert 'SamplerSpec' in sampling_mod.__all__
    assert isinstance(model, SpinModel)
    with pytest.raises(ValueError, match='key is required'):
        log_partition(model, ParallelTempering(n_betas=2))  # type: ignore[call-overload]
    with pytest.raises(ValueError, match='same number of spins'):
        log_partition(
            model,
            ParallelTempering(base=Independent(jnp.zeros(3))),
            key=key,
        )
    with pytest.raises(TypeError, match='EnergyModel'):
        log_partition(pt_near, ParallelTempering(n_betas=2))


def test_pt_spec_betas_normalization_and_equality():
    """ParallelTempering normalizes list betas to jax.Array and ignores n_betas when betas is set."""
    b = jnp.array([0.0, 0.5, 1.0])
    pt_from_list = ParallelTempering(betas=[0.0, 0.5, 1.0])  # type: ignore[arg-type]
    assert isinstance(pt_from_list.betas, jax.Array)
    assert jnp.array_equal(pt_from_list.betas, b)
    assert pt_from_list == ParallelTempering(betas=b)
    assert ParallelTempering(n_betas=4, betas=b) == ParallelTempering(
        n_betas=99, betas=b
    )
    assert ParallelTempering(n_betas=4) != ParallelTempering(n_betas=8)
    assert ParallelTempering(betas=b) != ParallelTempering(n_betas=3)


def test_pt_base_log_z_uses_acc_dtype_in_x64(enable_x64):
    """PTResult.base_log_z computes in float64 under x64 even for a float32 Independent base."""
    model = _make_ising(4, coupling_scale=0.2, seed=98)
    h32 = jnp.array([0.3, -0.7, 0.5, -0.2], dtype=jnp.float32)
    base = Independent(h32)

    pt_res = sample(
        model,
        ParallelTempering(
            base=base,
            n_betas=2,
            n_samples=4,
            burn_in=0,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(99),
    )

    h64 = base.h.astype(jnp.float64)
    expected = jnp.sum(jnp.logaddexp(h64, -h64))
    assert pt_res.base_log_z.dtype == jnp.float64
    assert jnp.allclose(pt_res.base_log_z, expected, atol=1e-15, rtol=0.0)
