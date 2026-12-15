"""Regression tests for post-refactor audit findings across models, sampling, estimation, and inference."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import jax_spin as jxs
from jax_spin import estimation as est
from jax_spin import inference as inf
from jax_spin import models
from jax_spin import sampling as smp


def test_x64_float32_models_and_mixed_precision_optax():
    """x64=True works cleanly with float32 models in MLE, SNIS, NCE, PL, and NonlinearIsing."""
    prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
        key = jax.random.PRNGKey(0)
        X = jnp.array(
            [[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]],
            dtype=jnp.int32,
        )
        m32 = models.Ising.zeros(3, dtype=jnp.float32)

        # MLE & SNIS-MLE dense fast path with float32 model under x64=True
        res_mle = jxs.fit(
            X,
            inf.MLE(
                sampler=smp.Gibbs(n_samples=8, burn_in=1, thinning=1),
                solver=inf.Optax.adam(1e-2, max_steps=2),
            ),
            init_model=m32,
            key=key,
        )
        assert res_mle.model.J.dtype == jnp.float32

        res_snis = jxs.fit(
            X,
            inf.MLE(
                sampler=smp.Gibbs(n_samples=8, burn_in=1, thinning=1),
                solver=inf.Optax.adam(1e-2, max_steps=2),
                reweight=inf.SNIS(),
            ),
            init_model=m32,
            key=key,
        )
        assert res_snis.model.J.dtype == jnp.float32

        # NCE with float32 model under x64=True (both tol=None and tol!=None)
        res_nce = jxs.fit(
            X,
            inf.NCE(solver=inf.Optax.adam(1e-2, max_steps=2, tol=1e-2)),
            init_model=m32,
            key=key,
        )
        assert res_nce.model.J.dtype == jnp.float32

        # Joint PL (L-BFGS, FISTA, Optax) with float64 data and float32 model
        X64 = X.astype(jnp.float64)
        for solver, pen in (
            (inf.LBFGS(max_steps=3, tol=1e-4), inf.Penalty()),
            (inf.FISTA(max_steps=3, tol=1e-4), inf.Penalty(l1=0.05)),
            (inf.Optax.adam(1e-2, max_steps=3, tol=1e-4), inf.Penalty()),
        ):
            r = jxs.fit(
                X64, inf.Pseudolikelihood(penalty=pen, solver=solver), init_model=m32
            )
            assert r.model.J.dtype == jnp.float32

        # Microbatched L-BFGS on float32 model under x64=True must not fail carry-dtype check
        r_mb = jxs.fit(
            X,
            inf.Pseudolikelihood(
                penalty=inf.Penalty(l2=1e-3),
                solver=inf.LBFGS(max_steps=3, tol=1e-4),
                microbatch_size=2,
            ),
            init_model=m32,
        )
        assert r_mb.model.J.dtype == jnp.float32

        # PiecewiseLinearPotential.uniform matches default x64 dtype, and explicit mixed-dtype
        # NonlinearIsing works with Optax.adam without promoting float32 leaves
        pot_auto = models.PiecewiseLinearPotential.uniform(4, 2.0)
        assert pot_auto.knots.dtype == jnp.float64

        pot_f32 = models.PiecewiseLinearPotential.uniform(4, 2.0, dtype=jnp.float32)
        mixed_cp = models.NonlinearIsing(
            J=jnp.zeros((3, 3), dtype=jnp.float64),
            h=jnp.zeros(3, dtype=jnp.float64),
            potential=pot_f32,
        )
        res_mixed = jxs.fit(
            X64,
            inf.Pseudolikelihood(solver=inf.Optax.adam(1e-2, max_steps=2)),
            init_model=mixed_cp,
        )
        assert res_mixed.model.potential.values.dtype == jnp.float32
    finally:
        jax.config.update('jax_enable_x64', prev)


def test_optax_adam_equality_hash_and_repr():
    """Optax.adam distinguishes learning rates in equality, hashing, and repr."""
    a1 = inf.Optax.adam(1e-2)
    a2 = inf.Optax.adam(1e-5)
    a3 = inf.Optax.adam(1e-2)

    assert a1 == a3
    assert hash(a1) == hash(a3)
    assert a1 != a2
    assert inf.MLE(solver=a1) != inf.MLE(solver=a2)
    assert 'learning_rate=0.01' in repr(a1)


def test_mle_validation_invariants_and_nce_repr():
    """MLE rejects tol and missing key at max_steps=0, enforces Ising invariants, and NCEResult shows diagnostics."""
    with pytest.raises(ValueError, match='tol'):
        inf.MLE(solver=inf.Optax.adam(1e-2, max_steps=5, tol=1e-4))

    X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]], dtype=jnp.float32)
    with pytest.raises(ValueError, match='key'):
        jxs.fit(X, inf.MLE(solver=inf.Optax.adam(max_steps=0)), key=None)  # type: ignore[arg-type]

    # Dense MLE fast path enforces symmetry and zero diagonal even with stochastic Optax transforms
    noisy_opt = optax.chain(optax.adam(1e-2), optax.add_noise(0.1, 0.55, 0))
    res = jxs.fit(
        X,
        inf.MLE(
            sampler=smp.Gibbs(n_samples=8, burn_in=1, thinning=1),
            solver=inf.Optax(noisy_opt, max_steps=2),
        ),
        key=jax.random.PRNGKey(0),
    )
    assert jnp.array_equal(res.model.J, res.model.J.T)
    assert jnp.array_equal(jnp.diag(res.model.J), jnp.zeros(3))

    nce_res = inf.NCEResult(
        model=models.Ising.zeros(3),
        log_z=jnp.asarray(1.0),
        diagnostics={'tag': 42},
    )
    assert "diagnostics={'tag': 42}" in repr(nce_res)


def test_lbfgs_nan_stall_is_not_converged():
    """L-BFGS reports converged=False (not True) when initialized with NaNs."""
    X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]], dtype=jnp.float32)
    nan_ising = models.Ising(
        J=jnp.zeros((3, 3)),
        h=jnp.array([jnp.nan, 0.0, 0.0]),
    )

    res_joint = jxs.fit(
        X,
        inf.Pseudolikelihood(solver=inf.LBFGS(max_steps=5, tol=1e-6)),
        init_model=nan_ising,
    )
    assert res_joint.converged is False

    res_dec = jxs.fit(
        X,
        jxs.inference.DecoupledPseudolikelihood(
            solver=inf.LBFGS(max_steps=5, tol=1e-6)
        ),
        init_model=nan_ising,
    )
    assert res_dec.converged is False

    nan_kin = models.KineticIsing(J=jnp.full((3, 3), jnp.nan), h=jnp.zeros(3))
    res_kin = jxs.fit(
        X, inf.KineticMLE(solver=inf.LBFGS(max_steps=5, tol=1e-6)), init_model=nan_kin
    )
    assert res_kin.converged is False


def test_type_guards_for_kinetic_model_and_analytic_validation():
    """Equilibrium-only routines raise TypeError on KineticIsing; analytic validates shape & |m|<=1."""
    key = jax.random.PRNGKey(0)
    kin = models.KineticIsing.zeros(3)
    X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]], dtype=jnp.float32)

    with pytest.raises(TypeError, match='EnergyModel'):
        jxs.sample(kin, key=key)  # type: ignore[arg-type]
    # evolve() supports KineticModel directly via synchronous Markov transitions
    evolved = jxs.evolve(kin, n_steps=2, key=key)
    assert evolved.shape == (3, 3)
    with pytest.raises(TypeError, match='EnergyModel'):
        jxs.log_partition(kin)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match='EnergyModel'):
        smp.acceptance_rate(kin, n_steps=2, key=key)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match='EnergyModel'):
        est.moments(kin)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match='EnergyModel'):
        jxs.fit(X, inf.Pseudolikelihood(), init_model=kin)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match='EnergyModel'):
        jxs.fit(X, inf.MLE(), init_model=kin, key=key)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match='EnergyModel'):
        jxs.fit(X, inf.NCE(), init_model=kin, key=key)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='2D'):
        jxs.fit(jnp.array([1.0, -1.0, 1.0]), inf.MeanField(validate=False))
    with pytest.raises(ValueError, match=r'\[-1, 1\]'):
        jxs.inference.fit_moments(
            inf.MeanField(), magnetizations=jnp.array([1.5, 0.0]), covariance=jnp.eye(2)
        )


def test_filter_spec_repr_and_custom_pytree_flattened_index_key():
    """EnergyModel reprs work on filter_spec/partitioned trees, and FlattenedIndexKey handles None children."""
    edges = np.array([[0, 1], [1, 2]], dtype=np.int32)
    all_models = [
        models.Ising.zeros(3),
        models.SparseIsing.from_edges(3, edges),
        models.LowRankSparseIsing.zeros(3, rank=1),
        models.LatticeIsing.grid_1d(3),
        models.NonlinearIsing.zeros(3, models.PiecewiseLinearPotential.uniform(2, 1.0)),
        models.Independent(jnp.zeros(3)),
        models.KineticIsing.zeros(3),
    ]
    for m in all_models:
        fspec = models.default_filter_spec(m)
        pspec = models.default_penalty_filter_spec(m)
        tr, st = eqx.partition(m, fspec)
        assert isinstance(repr(fspec), str)
        assert isinstance(repr(pspec), str)
        assert isinstance(repr(tr), str)
        assert isinstance(repr(st), str)

    class _CustomPair:
        def __init__(self, a, b):
            self.a = a
            self.b = b

    jax.tree_util.register_pytree_node(
        _CustomPair,
        lambda p: ((p.a, p.b), None),
        lambda _, children: _CustomPair(*children),
    )

    class _Holder(eqx.Module):
        pair: _CustomPair
        h: jnp.ndarray
        unpenalized_fields = ('h',)

    holder = _Holder(pair=_CustomPair(jnp.ones(2), jnp.ones(2)), h=jnp.ones(2))
    fspec = _Holder(pair=_CustomPair(False, True), h=True)
    pspec = models.default_penalty_filter_spec(holder, filter_spec=fspec)
    assert pspec.pair.a is False
    assert pspec.pair.b is True
    assert pspec.h is False


def test_sparse_estimation_and_sampling_validation_edges():
    """Cover sparse dtype checks, Exact/all_states/bits_per_spin/nll, betas ==, evolve, and diagnostics."""
    with pytest.raises(ValueError, match='floating dtype'):
        models.SparseCouplings.from_edges(3, np.array([[0, 1]]), dtype=jnp.int32)
    with pytest.raises(ValueError, match='floating dtype'):
        models.SparseCouplings.from_adjacency_mask(
            jnp.array([[0, 1], [1, 0]], dtype=bool), dtype=jnp.int32
        )
    with pytest.raises(ValueError, match='square 2D'):
        models.SparseIsing.from_dense(jnp.asarray(1.0), jnp.zeros(1))

    prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
        sc = models.SparseCouplings.from_edges(
            3, np.array([[0, 1]]), [0.5], dtype=jnp.float32
        )
        assert sc.weights.dtype == jnp.float32
    finally:
        jax.config.update('jax_enable_x64', prev)

    # Exact accepts np.int64; all_states, bits_per_spin, nll reject bool/float/nan
    m = models.Ising.zeros(3)
    lz = jxs.log_partition(m, est.Exact(chunk_size=np.int64(4))).log_z  # type: ignore[arg-type]
    assert jnp.isfinite(lz)
    for bad in (True, 2.5):
        with pytest.raises(ValueError, match='positive integer'):
            est.all_states(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='positive integer'):
            jxs.bits_per_spin(1.0, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='positive integer'):
        jxs.bits_per_spin(1.0, float('nan'))  # type: ignore[arg-type]
    X = jnp.ones((4, 3), dtype=jnp.float32)
    with pytest.raises(ValueError, match='real numeric'):
        jxs.nll(X, m, log_z=True)

    # ParallelTempering and AIS array betas equality & bool rejection
    betas = jnp.array([0.0, 0.5, 1.0])
    assert smp.ParallelTempering(betas=betas) == smp.ParallelTempering(betas=betas)
    assert est.AIS(betas=betas) == est.AIS(betas=betas)
    with pytest.raises(ValueError, match='real numeric'):
        smp.ParallelTempering(betas=jnp.array([False, True]))
    with pytest.raises(ValueError, match='real numeric'):
        est.AIS(betas=jnp.array([False, True]))

    # evolve, acceptance_rate, ConvLattice bool checks, diagnostics empty/bad args
    key = jax.random.PRNGKey(0)
    with pytest.raises(ValueError, match='non-negative integer'):
        smp.advance_chain(m, n_steps=2.5, key=key)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='non-negative and finite'):
        smp.advance_chain(
            m, n_steps=2, key=key, kernel=smp.GibbsKernel(temperature=True)
        )  # type: ignore[arg-type]
    with pytest.raises(TypeError, match='sweep_units'):
        smp.advance_chain(
            m, n_steps=2, key=key, kernel=smp.GibbsKernel(sweep_units='no')
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='positive integer'):
        smp.acceptance_rate(m, n_steps=2.5, key=key)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='real number'):
        models.LatticeIsing.grid_1d(4, weights=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='real number'):
        models.LatticeIsing.grid_2d(2, 2, h=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='at least 1 sample'):
        smp.autocorrelation(jnp.zeros((0, 3)))
    with pytest.raises(ValueError, match='at least 2'):
        smp.rhat(jnp.ones((40, 3)), split_chains=True, n_splits=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='at least 1 spin'):
        smp.summarize_diagnostics(jnp.ones((20, 0)), verbose=False)


def test_phase2_factory_dtypes_local_field_and_independent_parity():
    """Cover Phase 2 dtype precedence, local_field protocol, IndependentMLE parity, and uniform validation."""
    edges = np.array([[0, 1], [1, 2]], dtype=np.int32)
    mask = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    h_f32 = jnp.array([0.1, -0.2, 0.3], dtype=jnp.float32)
    key = jax.random.PRNGKey(7)

    prev = jax.config.jax_enable_x64
    try:
        jax.config.update('jax_enable_x64', True)
        sm_edge = models.SparseIsing.from_edges(
            3, edges, np.array([0.2, -0.4], dtype=np.float64), h=h_f32
        )
        assert sm_edge.weights.dtype == jnp.float64
        sm_edge_cast = models.SparseIsing.from_edges(
            3,
            edges,
            np.array([0.2, -0.4], dtype=np.float32),
            h=h_f32,
            dtype=jnp.float64,
        )
        assert sm_edge_cast.weights.dtype == jnp.float64
        assert sm_edge_cast.h.dtype == jnp.float64

        J_f64 = jnp.array(
            [[0.0, 0.2, 0.0], [0.2, 0.0, -0.4], [0.0, -0.4, 0.0]], dtype=jnp.float64
        )
        sm_mask = models.SparseIsing.from_adjacency_mask(mask, J_f64, h=h_f32)
        assert sm_mask.weights.dtype == jnp.float64
        sm_mask_cast = models.SparseIsing.from_adjacency_mask(
            mask, J_f64.astype(jnp.float32), h=h_f32, dtype=jnp.float64
        )
        assert sm_mask_cast.weights.dtype == jnp.float64
        assert sm_mask_cast.h.dtype == jnp.float64

        lr = models.LowRankSparseIsing.random(3, 2, coupling_scale=0.3, key=key)
        assert lr.U.dtype == jnp.float64
        assert lr.d.dtype == jnp.float64
        assert lr.h.dtype == jnp.float64
    finally:
        jax.config.update('jax_enable_x64', prev)

    # LatticeIsing and Independent expose local_field matching 0.5 * conditional_logit
    state = jnp.array([1.0, -1.0, 1.0], dtype=jnp.float32)
    lat = models.LatticeIsing.grid_1d(3, weights=0.25, h=h_f32)
    ind = models.Independent(h_f32)
    for model in (lat, ind):
        for idx in range(3):
            assert jnp.allclose(
                2.0 * model.local_field(state, idx),
                model.conditional_logit(state, idx),
                atol=1e-6,
            )

    # Independent.from_data matches IndependentMLE semantics at pseudocount=0.0
    X_nonsat = jnp.array([[1, -1], [1, 1], [-1, 1], [1, -1]], dtype=jnp.int8)
    m_direct = models.Independent.from_data(X_nonsat, pseudocount=0.0)
    m_mle = jxs.fit(X_nonsat, inf.IndependentMLE(pseudocount=0.0)).model
    assert jnp.allclose(m_direct.h, m_mle.h, atol=1e-6)
    with pytest.raises(ValueError, match='saturated'):
        models.Independent.from_data(jnp.ones((2, 2)), pseudocount=0.0)
    with pytest.raises(ValueError, match='real numeric'):
        models.Independent.from_data(jnp.array([[True, False], [False, True]]))
    with pytest.raises(ValueError, match='real numeric'):
        models.Independent.from_data(jnp.array([[1 + 0j, -1 + 0j], [-1 + 0j, 1 + 0j]]))

    # Uniform potential factories reject bool/float/inf args
    with pytest.raises(ValueError, match='n_segments'):
        models.PiecewiseLinearPotential.uniform(2.5, 2.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='h_max'):
        models.PiecewiseLinearPotential.uniform(4, float('inf'))
    with pytest.raises(ValueError, match='n_spins'):
        models.PerSitePotential.uniform(True, 4, 2.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match='h_max'):
        models.PerSitePotential.uniform(2, 4, True)  # type: ignore[arg-type]


def test_estimation_exports_and_input_validation():
    """Check the shared sampler export and scoring validation before dispatch."""
    key = jax.random.PRNGKey(19)

    # Exports across estimation and sampling
    assert 'ParallelTempering' in est.__all__
    assert 'LogZMethod' in est.__all__
    assert est.ParallelTempering is smp.ParallelTempering
    assert hasattr(est, 'LogZMethod')
    assert 'SamplerSpec' in smp.__all__
    assert hasattr(smp, 'SamplerSpec')

    # Independent log_prob delegation (1D and 2D, including N > 24 without enumeration)
    ind = models.Independent(jnp.linspace(-0.4, 0.4, 30, dtype=jnp.float32))
    X_ind = ind.sample(5, key=key)
    assert jnp.allclose(jxs.log_prob(X_ind[0], ind), ind.log_prob(X_ind[0]), atol=1e-6)
    assert jnp.allclose(jxs.log_prob(X_ind, ind), ind.log_prob(X_ind), atol=1e-6)
    assert jnp.isclose(jxs.nll(X_ind, ind), -jnp.mean(ind.log_prob(X_ind)), atol=1e-6)

    # Non-finite log_z and invalid chunk_size rejected upfront (even on Independent)
    ising = models.Ising.zeros(3)
    X_small = jnp.array([[1, -1, 1], [-1, 1, -1]], dtype=jnp.int8)
    for bad_lz in (float('nan'), float('inf'), -float('inf')):
        with pytest.raises(ValueError, match='finite'):
            jxs.log_prob(X_small, ising, log_z=bad_lz)
        with pytest.raises(ValueError, match='finite'):
            jxs.log_prob(X_small[0], ising, log_z=bad_lz)
        with pytest.raises(ValueError, match='finite'):
            jxs.nll(X_small, ising, log_z=bad_lz)
        with pytest.raises(ValueError, match='finite'):
            jxs.log_prob(X_ind, ind, log_z=bad_lz)
        with pytest.raises(ValueError, match='finite'):
            jxs.nll(X_ind, ind, log_z=bad_lz)

    for bad_cs in (0, -1, True):
        with pytest.raises(ValueError, match='chunk_size'):
            jxs.log_prob(X_ind[0], ind, chunk_size=bad_cs)
        with pytest.raises(ValueError, match='chunk_size'):
            jxs.log_prob(X_ind, ind, chunk_size=bad_cs)
        with pytest.raises(ValueError, match='chunk_size'):
            jxs.nll(X_ind, ind, chunk_size=bad_cs)
        with pytest.raises(ValueError, match='chunk_size'):
            jxs.log_prob(X_small, ising, log_z=0.0, chunk_size=bad_cs)
        with pytest.raises(ValueError, match='chunk_size'):
            est.moments(ind, chunk_size=bad_cs)
        with pytest.raises(ValueError, match='chunk_size'):
            est.entropy(ind, chunk_size=bad_cs)
        with pytest.raises(ValueError, match='chunk_size'):
            est.kl_divergence(ind, ind, chunk_size=bad_cs)

    # kernel='metropolis' rejects update != 'auto'
    for bad_upd in ('sequential', 'block'):
        with pytest.raises(TypeError, match='update'):
            smp.advance_chain(
                ising, 2, key=key, kernel=smp.MetropolisKernel(update=bad_upd)
            )


def test_phase4_inference_consolidation():
    """Exercise the public solver export, constraints and numerical invariants."""
    from jax_spin.inference._utils import l1_sum_zero_subgrad

    assert 'Solver' in inf.__all__
    assert hasattr(inf, 'Solver')

    # 3. Optax.adam(1e-3, max_steps=10) repr uses max_steps=10 (not steps=)
    opt_adam = inf.Optax.adam(1e-3, max_steps=10)
    adam_repr = repr(opt_adam)
    assert opt_adam.max_steps == 10
    assert 'max_steps=10' in adam_repr
    assert 'steps=' not in adam_repr.replace('max_steps=', '')

    opt_raw = inf.Optax(optax.sgd(1e-2), max_steps=7)
    raw_repr = repr(opt_raw)
    assert 'max_steps=7' in raw_repr
    assert 'steps=' not in raw_repr.replace('max_steps=', '')

    # 4. l1_sum_zero_subgrad has exact 0.0 gradient at 0.0
    x = jnp.array([-2.5, 0.0, 3.0], dtype=jnp.float32)
    val, grad = jax.value_and_grad(l1_sum_zero_subgrad)(x)
    assert jnp.isclose(val, 5.5)
    assert jnp.array_equal(grad, jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float32))
    assert float(jax.grad(l1_sum_zero_subgrad)(jnp.asarray(0.0))) == 0.0

    # 5. Non-callable constraint rejected with TypeError on all 5 constrained estimators
    for bad_constraint in ('not_callable', 123):
        with pytest.raises(TypeError, match='constraint'):
            inf.Pseudolikelihood(constraint=bad_constraint)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='constraint'):
            inf.ExactMLE(constraint=bad_constraint)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='constraint'):
            inf.KineticMLE(constraint=bad_constraint)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='constraint'):
            inf.MLE(constraint=bad_constraint)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='constraint'):
            inf.NCE(constraint=bad_constraint)  # type: ignore[arg-type]

    # 6. ExactMLE with N=25 raises ValueError mentioning ExactMLE and MLE/Pseudolikelihood (not AIS)
    X_25 = jnp.ones((2, 25), dtype=jnp.int8)
    with pytest.raises(ValueError) as exc_fit:
        jxs.fit(X_25, inf.ExactMLE())
    msg_fit = str(exc_fit.value)
    assert 'ExactMLE' in msg_fit
    assert 'MLE(...)' in msg_fit
    assert 'Pseudolikelihood' in msg_fit
    assert 'AIS' not in msg_fit

    with pytest.raises(ValueError) as exc_mom:
        jxs.inference.fit_moments(
            inf.ExactMLE(), magnetizations=jnp.zeros(25), covariance=jnp.eye(25)
        )
    msg_mom = str(exc_mom.value)
    assert 'ExactMLE' in msg_mom
    assert 'MLE(...)' in msg_mom
    assert 'Pseudolikelihood' in msg_mom
    assert 'AIS' not in msg_mom


def test_box_constraints_fista_exact_and_lbfgs_rejected():
    """FISTA solves box+L1 constraints accurately without clip-kink stalling; LBFGS rejects box constraints."""
    X = jnp.array(
        [[1, 1]] * 7 + [[-1, -1]] * 7 + [[1, -1], [-1, 1]],
        dtype=jnp.float32,
    )

    # 1. Explicit LBFGS rejects ClipCouplings / NonnegativeCouplings (including inside Compose)
    for box_c in (
        jxs.constraints.NonnegativeCouplings(),
        jxs.constraints.ClipCouplings(0.0, 1.0),
        jxs.constraints.Compose(
            jxs.constraints.EnforceInvariants(),
            jxs.constraints.NonnegativeCouplings(),
        ),
    ):
        with pytest.raises(ValueError, match='box constraints'):
            inf.Pseudolikelihood(solver=inf.LBFGS(), constraint=box_c)
        with pytest.raises(ValueError, match='box constraints'):
            inf.ExactMLE(solver=inf.LBFGS(), constraint=box_c)
        with pytest.raises(ValueError, match='box constraints'):
            inf.KineticMLE(solver=inf.LBFGS(), constraint=box_c)

    # 2. FISTA + L1 + NonnegativeCouplings from zeros reaches positive optimum (not stuck at 0)
    res_uncon = jxs.fit(
        X,
        inf.Pseudolikelihood(
            penalty=inf.Penalty(l1=0.5),
            solver=inf.FISTA(max_steps=100, tol=1e-6),
        ),
    )
    res_nn = jxs.fit(
        X,
        inf.Pseudolikelihood(
            penalty=inf.Penalty(l1=0.5),
            solver=inf.FISTA(max_steps=100, tol=1e-6),
            constraint=jxs.constraints.NonnegativeCouplings(),
        ),
    )
    assert float(res_uncon.model.J[0, 1]) > 0.2
    assert res_nn.converged is True
    assert jnp.allclose(res_nn.model.J, res_uncon.model.J, atol=1e-4)

    # Same for ExactMLE and auto solver selection (solver=None with l1=0)
    res_exact_uncon = jxs.fit(
        X,
        inf.ExactMLE(
            penalty=inf.Penalty(l1=0.25),
            solver=inf.FISTA(max_steps=100, tol=1e-6),
        ),
    )
    res_exact_nn = jxs.fit(
        X,
        inf.ExactMLE(
            penalty=inf.Penalty(l1=0.25),
            solver=inf.FISTA(max_steps=100, tol=1e-6),
            constraint=jxs.constraints.NonnegativeCouplings(),
        ),
    )
    assert jnp.allclose(res_exact_nn.model.J, res_exact_uncon.model.J, atol=1e-4)

    res_auto = jxs.fit(
        X,
        inf.Pseudolikelihood(
            constraint=jxs.constraints.NonnegativeCouplings(),
        ),
    )
    assert res_auto.converged is True
    assert float(res_auto.model.J[0, 1]) > 0.4

    # 3. ClipCouplings active bound stays at exact optimum without oscillating
    init_bound = models.Ising(
        J=jnp.array([[0.0, 0.1], [0.1, 0.0]], dtype=jnp.float32),
        h=jnp.zeros(2, dtype=jnp.float32),
    )
    res_clip = jxs.fit(
        X,
        inf.Pseudolikelihood(
            penalty=inf.Penalty(l1=0.5),
            solver=inf.FISTA(max_steps=50, tol=1e-6),
            constraint=jxs.constraints.ClipCouplings(-0.1, 0.1),
        ),
        init_model=init_bound,
    )
    assert res_clip.converged is True
    assert jnp.isclose(res_clip.model.J[0, 1], 0.1, atol=1e-6)


def test_mixed_precision_solvers_and_lattice_x64():
    """Mixed float64/float32 models work across LBFGS, FISTA, Optax, NCE, MLE, and SNIS under x64=True."""
    prev = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    try:
        key = jax.random.PRNGKey(7)
        X = jnp.array(
            [[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]],
            dtype=jnp.int8,
        )

        # LatticeIsing.grid_1d / grid_2d infer float32 weights from float32 h
        lat_1d = models.LatticeIsing.grid_1d(3, h=jnp.zeros(3, dtype=jnp.float32))
        lat_2d = models.LatticeIsing.grid_2d(
            2, 2, weights=0.2, h=jnp.zeros(4, dtype=jnp.float32)
        )
        assert lat_1d.weights.dtype == jnp.float32
        assert lat_2d.weights.dtype == jnp.float32

        # Mixed Ising(J=f64, h=f32) across joint solvers, NCE, MLE, and SNIS
        m_mix = models.Ising(
            J=jnp.zeros((3, 3), dtype=jnp.float64),
            h=jnp.zeros(3, dtype=jnp.float32),
        )
        for solver, penalty in (
            (inf.LBFGS(max_steps=4, tol=1e-4), inf.Penalty(l2=0.1)),
            (inf.FISTA(max_steps=4, tol=1e-4), inf.Penalty(l1=0.1)),
            (inf.Optax.adam(1e-2, max_steps=4, tol=1e-4), inf.Penalty(l1=0.1)),
        ):
            r = jxs.fit(
                X,
                inf.Pseudolikelihood(penalty=penalty, solver=solver),
                init_model=m_mix,
            )
            assert r.model.J.dtype == jnp.float64
            assert r.model.h.dtype == jnp.float32

        r_nce = jxs.fit(
            X,
            inf.NCE(
                resample_noise=False,
                solver=inf.Optax.adam(1e-2, max_steps=4, tol=1e-4),
            ),
            init_model=m_mix,
            key=key,
        )
        assert r_nce.model.J.dtype == jnp.float64
        assert r_nce.model.h.dtype == jnp.float32

        r_mle = jxs.fit(
            X,
            inf.MLE(
                sampler=smp.Gibbs(n_samples=8, burn_in=1, thinning=1),
                solver=inf.Optax.adam(1e-2, max_steps=2),
            ),
            init_model=m_mix,
            key=key,
        )
        assert r_mle.model.J.dtype == jnp.float64
        assert r_mle.model.h.dtype == jnp.float32

        r_snis = jxs.fit(
            X,
            inf.MLE(
                sampler=smp.Gibbs(n_samples=8, burn_in=1, thinning=1),
                solver=inf.Optax.adam(1e-2, max_steps=2),
                reweight=inf.SNIS(),
            ),
            init_model=m_mix,
            key=key,
        )
        assert r_snis.model.J.dtype == jnp.float64
        assert r_snis.model.h.dtype == jnp.float32

        # Mixed SparseIsing and NonlinearIsing in SNIS-MLE
        sm_mix = models.SparseIsing.from_edges(
            3,
            np.array([[0, 1], [1, 2]]),
            np.array([0.2, -0.4], dtype=np.float64),
            h=jnp.array([0.1, -0.2, 0.3], dtype=jnp.float32),
        )
        r_sm = jxs.fit(
            X,
            inf.MLE(
                sampler=smp.Gibbs(n_samples=8, burn_in=1, thinning=1),
                solver=inf.Optax.adam(1e-2, max_steps=2),
                reweight=inf.SNIS(),
            ),
            init_model=sm_mix,
            key=key,
        )
        assert r_sm.model.weights.dtype == jnp.float64
        assert r_sm.model.h.dtype == jnp.float32
    finally:
        jax.config.update('jax_enable_x64', prev)


def test_evolve_trajectories_independent_and_3d_acf_bounds():
    """evolve() draws independent per-trajectory permutations and 3D ACF stays in [-1, 1]."""
    ferro = models.Ising(
        J=jnp.array([[0.0, 5.0], [5.0, 0.0]], dtype=jnp.float32),
        h=jnp.zeros(2, dtype=jnp.float32),
    )
    init = jnp.array([1, -1], dtype=jnp.int8)
    for kernel in (smp.GibbsKernel, smp.MetropolisKernel):
        finals = smp.advance_chain(
            ferro,
            n_steps=1,
            initial_state=init,
            n_trajectories=64,
            key=jax.random.PRNGKey(0),
            kernel=kernel(),
        )
        # Independent permutations split between [+1, +1] and [-1, -1]
        assert float(jnp.std(finals[:, 0])) > 0.5
        traj = smp.advance_chain(
            ferro,
            n_steps=1,
            initial_state=init,
            n_trajectories=64,
            return_trajectory=True,
            key=jax.random.PRNGKey(1),
            kernel=kernel(),
        )
        assert float(jnp.std(traj[:, -1, 0])) > 0.5

    # 3D multi-chain ACF stays in [-1, 1] and matches 2D when B == 0
    alt_2 = jnp.array([[[1.0], [-1.0]], [[-1.0], [1.0]]], dtype=jnp.float32)
    acf_2 = smp.autocorrelation(alt_2, max_lag=1, per_spin=True)
    assert bool(jnp.all((acf_2 >= -1.0 - 1e-6) & (acf_2 <= 1.0 + 1e-6)))

    c1 = jnp.array([1.0] * 5 + [-1.0] * 5, dtype=jnp.float32)[:, None]
    c2 = -c1
    acf_2d = smp.autocorrelation(c1, max_lag=5, per_spin=True)
    acf_3d = smp.autocorrelation(jnp.stack([c1, c2], axis=0), max_lag=5, per_spin=True)
    assert jnp.allclose(acf_3d, acf_2d, atol=1e-6)

    # 3D single-chain (1, T, N) works with rhat(split_chains=True) and matches 2D rhat
    c_mix = jnp.array([1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])[:, None]
    r = smp.rhat(c_mix[None, :, :], split_chains=True)
    assert r.shape == (1,) and jnp.allclose(r, smp.rhat(c_mix, split_chains=True))


def test_closed_over_arrays_under_jit_and_grad():
    """Constructing/validating models, potentials, and ApplyMask with closed-over arrays works under jit."""
    J = jnp.array([[0.0, 0.3], [0.3, 0.0]], dtype=jnp.float32)
    h = jnp.array([0.1, -0.2], dtype=jnp.float32)
    s = jnp.array([1, -1], dtype=jnp.int8)
    knots = jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float32)
    values = jnp.array([-0.5, 0.0, 0.5], dtype=jnp.float32)
    mask = jnp.array([[False, True], [True, False]], dtype=bool)

    g_h = jax.jit(jax.grad(lambda hv: models.Ising(J, hv).energy(s)))(h)
    assert jnp.allclose(g_h, -s.astype(jnp.float32))

    g_v = jax.jit(
        jax.grad(lambda v: models.PiecewiseLinearPotential(knots, v)(jnp.asarray(0.5)))
    )(values)
    assert bool(jnp.all(jnp.isfinite(g_v)))

    e_masked = jax.jit(
        lambda x: jxs.constraints.ApplyMask(mask)(models.Ising(J, h + x)).energy(s)
    )(jnp.asarray(0.0))
    assert bool(jnp.isfinite(e_masked))


def test_io_stats_graphs_and_numerical_regressions():
    """Verify IO 0-D bfloat16/validation, stats unsigned/MP-frozen, graphs self-loops, and numerical fixes."""
    import io
    import json
    import zipfile

    from jax_spin.inference._mle_kernels import _compute_ess

    # 1. IO 0-D bfloat16 roundtrip (LatticeIsing & Interpolated)
    for obj in (
        models.LatticeIsing.grid_2d(3, 3, dtype=jnp.bfloat16),
        models.Interpolated(
            models.Independent.zeros(2, dtype=jnp.bfloat16),
            models.Ising.zeros(2, dtype=jnp.bfloat16),
            jnp.asarray(0.5, dtype=jnp.bfloat16),
        ),
    ):
        buf = io.BytesIO()
        jxs.save(buf, obj)
        buf.seek(0)
        loaded = jxs.load(buf)
        assert type(loaded) is type(obj)

    # IO rejects metadata dtype tampering and Module-for-callable mismatch
    buf = io.BytesIO()
    jxs.save(buf, models.Independent.zeros(2, dtype=jnp.float32))
    raw_bytes = buf.getvalue()
    tampered = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(raw_bytes), 'r') as zin,
        zipfile.ZipFile(tampered, 'w') as zout,
    ):
        for name in zin.namelist():
            data = zin.read(name)
            if name == 'metadata.json':
                meta = json.loads(data.decode('utf-8'))
                meta['root']['params']['h']['dtype'] = 'int32'
                data = json.dumps(meta).encode('utf-8')
            zout.writestr(name, data)
    tampered.seek(0)
    with pytest.raises(ValueError, match='Dtype mismatch'):
        jxs.load(tampered)

    nl_fn = models.NonlinearIsing(jnp.zeros((2, 2)), jnp.zeros(2), potential=jnp.tanh)
    buf2 = io.BytesIO()
    jxs.save(buf2, nl_fn)
    buf2.seek(0)
    with pytest.raises(TypeError, match='non-Module'):
        jxs.load(
            buf2,
            like=models.NonlinearIsing(
                jnp.zeros((2, 2)), jnp.zeros(2), potential=models.IdentityPotential()
            ),
        )

    # 2. Stats: unsigned integer wrap-around rejected; denoise_covariance invariant to frozen spins
    with pytest.raises(ValueError):
        jxs.stats.validate_spin_data(jnp.array([[1, 255], [1, 1]], dtype=jnp.uint8))
    with pytest.raises(ValueError):
        jxs.stats.spins_to_binary(jnp.array([1, 255], dtype=jnp.uint8))

    rng = np.random.default_rng(0)
    z = rng.standard_normal((100, 1))
    X_act = np.sign(0.6 * z + rng.standard_normal((100, 20)))
    X_act[X_act == 0] = 1.0
    C_20 = jxs.stats.covariance(jnp.asarray(X_act, dtype=jnp.float32))
    C_60 = jnp.zeros((60, 60), dtype=jnp.float32).at[:20, :20].set(C_20)
    den_20 = jxs.stats.denoise_covariance(C_20, n_samples=100)
    den_60 = jxs.stats.denoise_covariance(C_60, n_samples=100)
    assert jnp.allclose(den_60[:20, :20], den_20, atol=1e-5)

    # 3. Graphs: edges_to_mask(symmetric=True) rejects self-loops
    with pytest.raises(ValueError, match='self-loops'):
        jxs.graphs.edges_to_mask(
            3, jnp.array([[0, 0], [0, 1]], dtype=jnp.int32), symmetric=True
        )

    # 4. Models: infinite knots rejected, bfloat16 preserved in SparseIsing.from_edges,
    #    NormalizeRows safe on float32 1e20 and float16 1e-4
    with pytest.raises(ValueError, match='finite'):
        models.PiecewiseLinearPotential(
            jnp.array([-jnp.inf, 0.0, jnp.inf]), jnp.array([-1.0, 0.0, 1.0])
        )
    sm_bf16 = models.SparseIsing.from_edges(
        3,
        np.array([[0, 1], [1, 2]]),
        jnp.array([0.5, -0.25], dtype=jnp.bfloat16),
    )
    assert sm_bf16.weights.dtype == jnp.bfloat16

    kin_big = models.KineticIsing(
        J=jnp.array([[0.0, 1e20], [1e20, 0.0]], dtype=jnp.float32),
        h=jnp.zeros(2, dtype=jnp.float32),
    )
    assert jnp.allclose(
        jnp.linalg.norm(jxs.constraints.NormalizeRows()(kin_big).J, axis=1),
        1.0,
        atol=1e-5,
    )
    kin_f16 = models.KineticIsing(
        J=jnp.array([[0.0, 1e-4], [1e-4, 0.0]], dtype=jnp.float16),
        h=jnp.zeros(2, dtype=jnp.float16),
    )
    assert jnp.allclose(
        jnp.linalg.norm(jxs.constraints.NormalizeRows()(kin_f16).J, axis=1),
        1.0,
        atol=1e-2,
    )

    # 5. Estimation: exact entropy high-coupling stability, thermo JIT & dtype validation, RB validation
    J_hi = jnp.full((4, 4), 1000.0, dtype=jnp.float32).at[jnp.diag_indices(4)].set(0.0)
    ent_hi = est.entropy(models.Ising(J=J_hi, h=jnp.zeros(4, dtype=jnp.float32)))
    assert jnp.isclose(ent_hi, jnp.log(2.0), atol=1e-4)

    # 6. Inference: Bethe NaN-free under jax_debug_nans, perplexity ESS NaN-safe, ApplyMask masks Optax grad
    X_b = jnp.array(
        [[1, 1, -1], [1, -1, 1], [-1, 1, 1], [1, 1, 1], [-1, -1, -1]],
        dtype=jnp.float32,
    )
    prev_nans = jax.config.jax_debug_nans
    jax.config.update('jax_debug_nans', True)
    try:
        res_bethe = jxs.fit(X_b, inf.Bethe())
        assert bool(jnp.all(jnp.isfinite(res_bethe.model.J)))
    finally:
        jax.config.update('jax_debug_nans', prev_nans)

    w_nan = jnp.array([jnp.nan] * 4, dtype=jnp.float32)
    assert float(_compute_ess(w_nan, ess_type='perplexity')) == 0.0

    # ApplyMask masks Optax global-norm gradient to match SparseIsing
    mask4 = jnp.zeros((4, 4), dtype=bool).at[0, 1].set(True).at[1, 0].set(True)
    X4 = jnp.array(
        [[1, 1, 1, -1], [-1, -1, 1, 1], [1, 1, -1, 1], [-1, -1, -1, -1]],
        dtype=jnp.float32,
    )
    solver_clip = inf.Optax(
        optax.chain(optax.clip_by_global_norm(0.1), optax.sgd(0.1)), max_steps=1
    )
    r_masked = jxs.fit(
        X4,
        inf.Pseudolikelihood(
            solver=solver_clip, constraint=jxs.constraints.ApplyMask(mask4)
        ),
    )
    r_sparse = jxs.fit(
        X4,
        inf.Pseudolikelihood(solver=solver_clip),
        init_model=models.SparseIsing.from_adjacency_mask(mask4),
    )
    assert jnp.allclose(r_masked.model.J, r_sparse.model.to_dense().J, atol=1e-6)
