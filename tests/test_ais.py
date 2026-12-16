"""Tests for Annealed Importance Sampling (AIS) and likelihood helpers."""

import dataclasses
import importlib.metadata
import warnings

import jax
import jax.numpy as jnp
import pytest

import jax_spin
import jax_spin as jxs
from jax_spin import sampling as smp
from jax_spin.estimation import (
    AIS,
    AISResult,
    HasLogZ,
    bits_per_spin,
    log_partition,
    log_prob,
    nll,
)
from jax_spin.models import (
    Independent,
    Ising,
    KineticIsing,
    NonlinearIsing,
    PiecewiseLinearPotential,
)

# Shared schedule/chain settings across x64 Ising tests to reuse JIT cache
_ISING_N = 8
_ISING_N_BETAS = 50
_ISING_N_CHAINS = 64
_ISING_SITE_UPDATES = 2 * _ISING_N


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


def _make_ising(n_spins: int, coupling_scale: float = 0.2, seed: int = 0) -> Ising:
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    raw = coupling_scale * jax.random.normal(k1, (n_spins, n_spins))
    J = 0.5 * (raw + raw.T)
    J = J.at[jnp.diag_indices(n_spins)].set(0.0)
    h = 0.2 * jax.random.normal(k2, (n_spins,))
    return Ising(J=J, h=h)


def _make_custom(n_spins: int, seed: int = 1) -> NonlinearIsing:
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    J = 0.18 * jax.random.normal(k1, (n_spins, n_spins))
    J = J.at[jnp.diag_indices(n_spins)].set(0.0)
    h = 0.15 * jax.random.normal(k2, (n_spins,))
    potential = PiecewiseLinearPotential(
        jnp.array([-2.0, -0.6, 0.6, 2.0]),
        jnp.array([-0.35, 0.45, -0.25, 0.5]),
    )
    return NonlinearIsing(J=J, h=h, potential=potential)


def test_version_matches_package_metadata():
    assert jax_spin.__version__ == '0.2.0'
    assert jax_spin.__version__ == importlib.metadata.version('jax-spin')
    expected_public = {
        'AIS',
        'Bethe',
        'DecoupledPseudolikelihood',
        'DenseAssociativeMemory',
        'EnergyModel',
        'Exact',
        'ExactMLE',
        'FitAdapter',
        'Gibbs',
        'Hebb',
        'HopfieldPseudoinverse',
        'Independent',
        'IndependentMLE',
        'IndependentPair',
        'Interpolated',
        'Ising',
        'KanterSompolinsky',
        'KineticIsing',
        'KineticMLE',
        'KineticModel',
        'LatticeIsing',
        'LowRankSparseIsing',
        'LowRankSparseKineticIsing',
        'MLE',
        'MeanField',
        'Metropolis',
        'ModernHopfield',
        'NCE',
        'NonlinearIsing',
        'NonlinearKineticIsing',
        'ParallelTempering',
        'Pseudolikelihood',
        'SessakMonasson',
        'SparseIsing',
        'SparseKineticIsing',
        'SpinModel',
        'Storkey',
        'TAP',
        '__version__',
        'bits_per_spin',
        'constraints',
        'estimation',
        'evolve',
        'fit',
        'graphs',
        'inference',
        'load',
        'log_partition',
        'log_prob',
        'log_transition_prob',
        'transition_nll',
        'models',
        'nll',
        'sample',
        'sampling',
        'save',
        'stats',
    }
    assert set(jax_spin.__all__) == expected_public
    assert not hasattr(jax_spin, 'exact')
    assert not hasattr(jax_spin, 'io')
    assert jax_spin.log_partition is log_partition
    assert jax_spin.log_prob is log_prob
    assert jax_spin.nll is nll
    assert jax_spin.log_transition_prob is jax_spin.estimation.log_transition_prob
    assert jax_spin.transition_nll is jax_spin.estimation.transition_nll
    assert jax_spin.bits_per_spin is bits_per_spin
    assert jax_spin.fit is jax_spin.inference.fit
    assert jax_spin.sample is jax_spin.sampling.sample
    assert jax_spin.evolve is jax_spin.sampling.evolve
    assert 'evolve' in jax_spin.sampling.__all__
    assert not hasattr(jax_spin.sampling, 'split_rhat')
    assert 'split_rhat' not in jax_spin.sampling.__all__
    assert jax_spin.save is jax_spin._io.save
    assert jax_spin.load is jax_spin._io.load
    assert 'HasLogZ' in jax_spin.estimation.__all__
    assert 'LogZMethod' in jax_spin.estimation.__all__
    assert 'ParallelTempering' in jax_spin.estimation.__all__
    assert jax_spin.estimation.ParallelTempering is jax_spin.sampling.ParallelTempering
    assert 'SamplerSpec' in jax_spin.sampling.__all__
    assert 'advance_chain' in jax_spin.sampling.__all__
    assert not hasattr(jax_spin.sampling, 'advance')
    assert 'GibbsKernel' in jax_spin.sampling.__all__
    assert 'MetropolisKernel' in jax_spin.sampling.__all__

    # Quick end-to-end top-level jxs.* smoke check (zero extra JIT compile beyond small 3-spin model)
    m = _make_ising(3, seed=99)
    X = jax_spin.sample(
        m,
        jax_spin.sampling.Gibbs(n_samples=32, burn_in=5, thinning=1),
        key=jax.random.PRNGKey(0),
    )
    res_bethe = jxs.fit(X, jxs.inference.Bethe())
    assert isinstance(res_bethe.model, Ising)
    lz = jax_spin.log_partition(res_bethe.model).log_z
    assert jnp.array_equal(
        lz, jax_spin.log_partition(res_bethe.model, key=jax.random.PRNGKey(0)).log_z
    )
    nll_val = jax_spin.nll(X, res_bethe.model, log_z=lz)
    lp_vals = jax_spin.log_prob(X, res_bethe.model, log_z=lz)
    assert lp_vals.shape == (32,)
    assert jnp.allclose(-jnp.mean(lp_vals), nll_val, atol=1e-6)
    assert jnp.isfinite(jax_spin.bits_per_spin(nll_val, res_bethe.model))
    state = smp.advance_chain(m, n_steps=2, key=jax.random.PRNGKey(1))
    assert state.shape == (3,)


def test_float32_emits_warning_when_x64_disabled(disable_x64):
    model = _make_ising(4, seed=2)
    with pytest.warns(UserWarning, match='jax_enable_x64'):
        res = log_partition(
            model, AIS(n_betas=2, n_chains=8), key=jax.random.PRNGKey(0)
        )
    assert isinstance(res, AISResult)
    assert res.log_z.dtype == jnp.float32
    assert res.log_weights.dtype == jnp.float32


def test_x64_accumulates_in_float64_without_warning(enable_x64):
    model = _make_ising(_ISING_N, seed=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res = log_partition(
            model,
            AIS(
                n_betas=_ISING_N_BETAS,
                n_chains=_ISING_N_CHAINS,
                n_sweeps_per_beta=_ISING_SITE_UPDATES,
                sweep_units=False,
            ),
            key=jax.random.PRNGKey(1),
        )
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user_warnings) == 0
    assert res.log_z.dtype == jnp.float64
    assert res.log_weights.dtype == jnp.float64


def test_base_equals_target_is_exact(enable_x64):
    h = jnp.linspace(-0.5, 0.7, _ISING_N, dtype=jnp.float64)
    base = Independent(h)
    # J=0 Ising has H_1(s) == H_0(s) identically and reuses the compiled Ising AIS cache
    target = Ising(J=jnp.zeros((_ISING_N, _ISING_N), dtype=jnp.float64), h=h)
    res = log_partition(
        target,
        AIS(
            base=base,
            n_betas=_ISING_N_BETAS,
            n_chains=_ISING_N_CHAINS,
            n_sweeps_per_beta=_ISING_SITE_UPDATES,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(4),
    )
    assert res.log_weights.shape == (_ISING_N_CHAINS,)
    assert jnp.all(res.log_weights == 0.0)
    assert jnp.allclose(res.log_z, base.exact_log_partition(), atol=1e-12)
    assert jnp.allclose(res.ess, float(_ISING_N_CHAINS), atol=1e-12)
    assert res.log_z_std == 0.0


def test_two_point_schedule_is_single_step_importance_sampling(enable_x64):
    model = _make_ising(_ISING_N, coupling_scale=0.08, seed=5)
    exact_lz = log_partition(model).log_z
    betas = jnp.array([0.0, 1.0])

    # Shared n_chains=_ISING_N_CHAINS reuses JIT cache with strong-coupling ESS test
    res = log_partition(
        model, AIS(betas=betas, n_chains=_ISING_N_CHAINS), key=jax.random.PRNGKey(6)
    )
    assert res.log_weights.shape == (_ISING_N_CHAINS,)
    assert 1.0 <= float(res.ess) <= float(_ISING_N_CHAINS)
    assert jnp.abs(res.log_z - exact_lz) < 0.15


def test_ais_invalid_inputs_raise_value_error(enable_x64):
    model = _make_ising(4, seed=7)
    key = jax.random.PRNGKey(8)

    with pytest.raises(ValueError, match='n_chains'):
        AIS(n_chains=0)
    with pytest.raises(ValueError, match='n_sweeps_per_beta'):
        AIS(n_sweeps_per_beta=0)
    with pytest.raises(ValueError, match='n_betas'):
        AIS(n_betas=1)
    with pytest.raises(ValueError, match='same number of spins'):
        log_partition(model, AIS(base=Independent(jnp.zeros(3))), key=key)
    with pytest.raises(ValueError, match='key is required'):
        log_partition(model, AIS(n_betas=2, n_chains=4))  # type: ignore[call-overload]
    with pytest.raises(ValueError, match='1D'):
        AIS(betas=jnp.array([[0.0, 1.0]]))
    with pytest.raises(ValueError, match='length >= 2'):
        AIS(betas=jnp.array([0.0]))
    with pytest.raises(ValueError, match='start at 0.0'):
        AIS(betas=jnp.array([0.1, 1.0]))
    with pytest.raises(ValueError, match='end at 1.0'):
        AIS(betas=jnp.array([0.0, 0.9]))
    with pytest.raises(ValueError, match='non-decreasing'):
        AIS(betas=jnp.array([0.0, 0.6, 0.4, 1.0]))
    with pytest.raises(ValueError, match='finite'):
        AIS(betas=jnp.array([0.0, jnp.nan, 1.0]))


def test_ais_accuracy_vs_exact_ising(enable_x64):
    model = _make_ising(_ISING_N, coupling_scale=0.18, seed=10)
    exact_lz = log_partition(model).log_z

    res = log_partition(
        model,
        AIS(
            n_betas=_ISING_N_BETAS,
            n_chains=_ISING_N_CHAINS,
            n_sweeps_per_beta=_ISING_SITE_UPDATES,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(11),
    )
    assert jnp.abs(res.log_z - exact_lz) < 0.06
    assert float(res.ess) > 30.0


def test_ais_accuracy_vs_exact_custom_potential(enable_x64):
    model = _make_custom(6, seed=12)
    exact_lz = log_partition(model).log_z
    base = Independent(jnp.linspace(-0.2, 0.2, model.n_spins))

    res = log_partition(
        model,
        AIS(
            base=base,
            n_betas=40,
            n_chains=64,
            n_sweeps_per_beta=6,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(13),
    )
    assert jnp.abs(res.log_z - exact_lz) < 0.06
    assert float(res.ess) > 30.0


def test_ess_collapses_on_two_step_strong_coupling_and_recovers_with_tempering(
    enable_x64,
):
    # Strong ferromagnetic all-to-all coupling + field where uniform IS collapses.
    # Explicit dtype avoids weak_type=True so _run_ais_chains reuses the compiled Ising cache.
    J = jnp.full((_ISING_N, _ISING_N), 0.45, dtype=jnp.float64)
    J = J.at[jnp.diag_indices(_ISING_N)].set(0.0)
    h = jnp.linspace(-0.4, 0.6, _ISING_N, dtype=jnp.float64)
    model = Ising(J=J, h=h)
    exact_lz = log_partition(model).log_z

    res_two_step = log_partition(
        model,
        AIS(betas=jnp.array([0.0, 1.0]), n_chains=_ISING_N_CHAINS),
        key=jax.random.PRNGKey(20),
    )
    res_tempered = log_partition(
        model,
        AIS(
            n_betas=_ISING_N_BETAS,
            n_chains=_ISING_N_CHAINS,
            n_sweeps_per_beta=_ISING_SITE_UPDATES,
            sweep_units=False,
        ),
        key=jax.random.PRNGKey(21),
    )

    assert float(res_two_step.ess) < 5.0
    assert float(res_tempered.ess) > 30.0
    assert float(res_tempered.ess) > 6.0 * float(res_two_step.ess)
    assert jnp.abs(res_tempered.log_z - exact_lz) < 0.18


def test_nll_bits_per_spin_and_log_z_std_sanity(enable_x64):
    model = _make_ising(_ISING_N, coupling_scale=0.25, seed=30)
    base = Independent(jnp.zeros(model.n_spins))
    X = base.sample(64, key=jax.random.PRNGKey(31))

    exact_lz = log_partition(model).log_z
    exact_nll_val = nll(X, model)

    # Exact log_z matches exact nll in both validated and unvalidated modes
    assert jnp.allclose(
        nll(X, model, log_z=exact_lz, validate=True), exact_nll_val, atol=1e-6
    )
    assert jnp.allclose(
        nll(X, model, log_z=exact_lz, validate=False), exact_nll_val, atol=1e-6
    )

    # AIS-backed NLL accepts both scalar log_z and AISResult directly via HasLogZ
    ais_spec = AIS(
        n_betas=_ISING_N_BETAS,
        n_chains=_ISING_N_CHAINS,
        n_sweeps_per_beta=_ISING_SITE_UPDATES,
        sweep_units=False,
    )
    ais_res = log_partition(model, ais_spec, key=jax.random.PRNGKey(32))
    assert isinstance(ais_res, HasLogZ)
    ais_nll_val = nll(X, model, log_z=ais_res.log_z)
    ais_nll_from_res = nll(X, model, log_z=ais_res)
    assert jnp.allclose(ais_nll_from_res, ais_nll_val, atol=1e-12)
    assert jnp.abs(ais_nll_val - exact_nll_val) < 0.05

    # bits_per_spin accepts either int or EnergyModel
    exact_bps = bits_per_spin(exact_nll_val, model.n_spins)
    exact_bps_from_model = bits_per_spin(exact_nll_val, model)
    ais_bps = bits_per_spin(ais_nll_val, model)
    assert jnp.allclose(exact_bps_from_model, exact_bps, atol=1e-12)
    assert jnp.allclose(
        exact_bps, exact_nll_val / (model.n_spins * jnp.log(2.0)), atol=1e-12
    )
    assert jnp.abs(ais_bps - exact_bps) < 0.01

    # Uniform model has exact 1.0 bit per spin
    uniform_nll = nll(X, base, log_z=base.exact_log_partition())
    assert jnp.allclose(bits_per_spin(uniform_nll, base), 1.0, atol=1e-12)

    # Bootstrap log_z_std order-of-magnitude check against empirical spread across seeds
    seed_results = [
        log_partition(model, ais_spec, key=jax.random.PRNGKey(100 + i))
        for i in range(8)
    ]
    log_zs = jnp.array([r.log_z for r in seed_results])
    boot_stds = jnp.array([r.log_z_std for r in seed_results])
    empirical_std = float(jnp.std(log_zs))
    mean_boot_std = float(jnp.mean(boot_stds))
    assert mean_boot_std > 0.0
    assert 0.2 * empirical_std <= mean_boot_std <= 5.0 * empirical_std


def test_likelihood_validation_errors():
    model = _make_ising(3, seed=40)
    with pytest.raises(ValueError, match='shape'):
        nll(jnp.ones((5, 4)), model, log_z=0.0)
    with pytest.raises(ValueError, match='shape'):
        nll(jnp.ones((3,)), model, log_z=0.0)
    with pytest.raises(ValueError, match='at least one sample'):
        nll(jnp.ones((0, 3)), model, log_z=0.0)
    with pytest.raises(ValueError, match='binary spins'):
        nll(jnp.array([[1.0, 0.0, -1.0]]), model, log_z=0.0, validate=True)
    with pytest.raises(ValueError, match='scalar'):
        nll(jnp.ones((5, 3)), model, log_z=jnp.array([1.0, 2.0]))
    with pytest.raises(ValueError, match='scalar'):
        nll(jnp.ones((5, 3)), model, log_z=jnp.zeros((1,)))
    with pytest.raises(ValueError, match='n_spins'):
        bits_per_spin(1.0, 0)


def test_likelihood_coerces_sequence_and_supports_kinetic_model_and_ais_repr(
    enable_x64,
):
    """nll coerces sequence inputs, bits_per_spin works on KineticIsing, AISResult repr is compact."""
    model = _make_ising(3, seed=41)
    X_list = [[1, -1, 1], [-1, 1, -1]]
    val_list = nll(X_list, model, log_z=0.0)  # type: ignore[arg-type]
    val_arr = nll(jnp.asarray(X_list), model, log_z=0.0)
    assert jnp.allclose(val_list, val_arr, atol=1e-12)

    kin = KineticIsing(J=jnp.zeros((3, 3)), h=jnp.zeros(3))
    traj = jxs.evolve(
        kin, n_steps=10, return_trajectory=True, key=jax.random.PRNGKey(42)
    )
    assert traj.shape == (11, 3)
    kin_nll = jxs.transition_nll(traj, kin)
    assert jnp.allclose(
        bits_per_spin(kin_nll, kin), bits_per_spin(kin_nll, 3), atol=1e-12
    )
    assert jnp.allclose(bits_per_spin(kin_nll, kin), 1.0, atol=1e-6)

    # Reuse the already-compiled (_ISING_N, betas=[0, 1], _ISING_N_CHAINS) AIS cache for repr check
    ais_model = _make_ising(_ISING_N, seed=41)
    ais_res = log_partition(
        ais_model,
        AIS(betas=jnp.array([0.0, 1.0]), n_chains=_ISING_N_CHAINS),
        key=jax.random.PRNGKey(43),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        ais_res.log_z = jnp.asarray(0.0)  # type: ignore[misc]
    rep = repr(ais_res)
    assert rep.startswith('AISResult(')
    assert 'Array(' not in rep
    assert 'log_z=' in rep


def test_ais_spec_field_order_betas_normalization_and_equality():
    """AIS preserves field order, normalizes list betas to jax.Array, and ignores n_betas when betas is set."""
    field_names = [f.name for f in dataclasses.fields(AIS)]
    assert field_names == [
        'n_betas',
        'betas',
        'base',
        'n_chains',
        'n_sweeps_per_beta',
        'sweep_units',
        'update',
    ]

    b = jnp.array([0.0, 0.5, 1.0])
    ais_from_list = AIS(betas=[0.0, 0.5, 1.0])  # type: ignore[arg-type]
    assert isinstance(ais_from_list.betas, jax.Array)
    assert jnp.array_equal(ais_from_list.betas, b)
    assert ais_from_list == AIS(betas=b)
    assert AIS(n_betas=4, betas=b) == AIS(n_betas=99, betas=b)
    assert AIS(n_betas=4) != AIS(n_betas=8)
    assert AIS(betas=b) != AIS(n_betas=3)
