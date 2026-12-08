"""Tests for parameter filters and training projections."""

import equinox as eqx
import jax.numpy as jnp
import pytest

import jax_spin as jxs
import jax_spin.constraints as constraints_mod
from jax_spin.constraints import (
    ApplyMask,
    ClipCouplings,
    Compose,
    EnforceInvariants,
    NonnegativeCouplings,
    NormalizeRows,
)
from jax_spin.graphs import grid_knn_mask
from jax_spin.inference import KineticMLE, Optax, Pseudolikelihood
from jax_spin.models import (
    Independent,
    Ising,
    KineticIsing,
    LatticeIsing,
    NonlinearIsing,
    PiecewiseLinearPotential,
    SparseIsing,
    count_parameters,
    default_filter_spec,
    default_penalty_filter_spec,
    resolve_filter_spec,
)


def _model() -> NonlinearIsing:
    J = jnp.array([[0.0, 3.0, 4.0], [0.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    potential = PiecewiseLinearPotential(
        jnp.array([-2.0, 0.0, 2.0]), jnp.array([-1.0, 0.0, 1.0])
    )
    return NonlinearIsing(J, jnp.zeros(3), potential)


def test_mask_and_normalization_are_idempotent():
    mask = jnp.array([[False, True, False], [False, False, False], [True, True, False]])
    constraint = Compose(ApplyMask(mask), NormalizeRows(1e-8))
    once = constraint(_model())
    twice = constraint(once)
    assert jnp.allclose(once.J, twice.J, atol=1e-7)
    assert jnp.all(once.J[~mask] == 0)
    assert jnp.array_equal(once.J[1], jnp.zeros(3))
    nonzero = jnp.linalg.norm(once.J, axis=1) > 0
    assert jnp.allclose(jnp.linalg.norm(once.J[nonzero], axis=1), 1.0)


def test_normalize_rows_rejects_symmetric_models():
    ising = Ising(
        J=jnp.array([[0.0, 3.0, 4.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]),
        h=jnp.zeros(3),
    )
    with pytest.raises(TypeError, match='symmetry'):
        NormalizeRows()(ising)

    edges = jnp.array([[0, 1], [0, 2]], dtype=jnp.int32)
    sparse = SparseIsing.from_edges(4, edges, jnp.array([3.0, 4.0]))
    with pytest.raises(TypeError, match='symmetry'):
        NormalizeRows()(sparse)


def test_composition_is_left_to_right():
    calls = []

    def first(model):
        calls.append('first')
        return model

    def second(model):
        calls.append('second')
        return model

    Compose(first, second)(_model())
    assert calls == ['first', 'second']


def test_default_filter_freezes_knots_and_counts_parameters():
    model = _model()
    spec = default_filter_spec(model)
    assert spec.J is True
    assert spec.h is True
    assert spec.potential.values is True
    assert spec.potential.knots is False
    assert (
        count_parameters(model)
        == model.J.size + model.h.size + model.potential.values.size
    )
    values_only = eqx.tree_at(
        lambda tree: (tree.J, tree.h),
        spec,
        (False, False),
    )
    assert count_parameters(model, values_only) == model.potential.values.size


def test_projection_rejects_models_without_couplings():
    model = Independent(jnp.zeros(2))
    with pytest.raises(TypeError, match='coupling'):
        NormalizeRows()(model)
    with pytest.raises(TypeError, match='coupling'):
        ApplyMask(jnp.eye(2, dtype=bool))(model)
    with pytest.raises(TypeError, match='ClipCouplings'):
        ClipCouplings(-1.0, 1.0)(model)
    with pytest.raises(TypeError, match='ClipCouplings'):
        NonnegativeCouplings()(model)


def test_structural_invariants_are_restored():
    model = _model()
    invalid = eqx.tree_at(lambda m: m.J, model, model.J + jnp.eye(3))
    restored = EnforceInvariants()(invalid)
    assert jnp.array_equal(jnp.diag(restored.J), jnp.zeros(3))
    assert 'EnforceInvariants' in constraints_mod.__all__
    assert set(constraints_mod.__all__) == {
        'ApplyMask',
        'ClipCouplings',
        'Compose',
        'Constraint',
        'EnforceInvariants',
        'NonnegativeCouplings',
        'NormalizeRows',
    }


def test_apply_mask_equality_and_validation():
    m1 = jnp.array([[False, True, False], [True, False, False], [False, False, False]])
    m1_copy = jnp.array(
        [[False, True, False], [True, False, False], [False, False, False]]
    )
    m2 = jnp.array([[False, False, True], [False, False, False], [True, False, False]])
    asym = jnp.array(
        [[False, True, False], [False, False, False], [False, False, False]]
    )
    assert ApplyMask(m1) == ApplyMask(m1_copy)
    assert ApplyMask(m1) != ApplyMask(m2)
    assert ApplyMask(m1) != ApplyMask(asym)
    assert ApplyMask(m1) != object()

    # Dataclass equality on Pseudolikelihood and KineticMLE works via ApplyMask.__eq__
    assert jxs.inference.DecoupledPseudolikelihood(
        constraint=ApplyMask(m1)
    ) == jxs.inference.DecoupledPseudolikelihood(constraint=ApplyMask(m1_copy))
    assert jxs.inference.DecoupledPseudolikelihood(
        constraint=ApplyMask(m1)
    ) != jxs.inference.DecoupledPseudolikelihood(constraint=ApplyMask(m2))
    assert KineticMLE(constraint=ApplyMask(asym)) == KineticMLE(
        constraint=ApplyMask(jnp.array(asym))
    )
    assert KineticMLE(constraint=ApplyMask(m1)) != KineticMLE(
        constraint=ApplyMask(asym)
    )

    with pytest.raises(ValueError, match='square'):
        ApplyMask(jnp.ones((2, 3), dtype=bool))
    with pytest.raises(ValueError, match='boolean'):
        ApplyMask(jnp.ones((2, 2), dtype=jnp.float32))


def test_clip_couplings_nonnegative_and_compose_with_enforce_invariants():
    # Validation errors
    with pytest.raises(ValueError, match='cannot exceed'):
        ClipCouplings(min_val=1.0, max_val=0.5)
    for bad in (float('nan'), float('inf'), -float('inf'), True):
        with pytest.raises(ValueError, match='min_val'):
            ClipCouplings(min_val=bad)
        with pytest.raises(ValueError, match='max_val'):
            ClipCouplings(max_val=bad)

    # Dense Ising: preserves symmetry and zero diagonal even when min_val > 0
    ising = Ising(
        J=jnp.array([[0.0, -2.0, 0.3], [-2.0, 0.0, 1.5], [0.3, 1.5, 0.0]]),
        h=jnp.array([-3.0, 0.0, 3.0]),
    )
    clipped = ClipCouplings(min_val=0.1, max_val=1.0)(ising)
    assert jnp.allclose(
        clipped.J, jnp.array([[0.0, 0.1, 0.3], [0.1, 0.0, 1.0], [0.3, 1.0, 0.0]])
    )
    assert jnp.array_equal(clipped.h, ising.h)

    nonneg = NonnegativeCouplings()(ising)
    assert jnp.allclose(
        nonneg.J, jnp.array([[0.0, 0.0, 0.3], [0.0, 0.0, 1.5], [0.3, 1.5, 0.0]])
    )

    # KineticIsing: diagonal is clipped as well (zero_diag=False)
    kin = KineticIsing(
        J=jnp.array([[-1.0, 2.0], [0.5, -0.5]]),
        h=jnp.zeros(2),
    )
    kin_clipped = ClipCouplings(min_val=0.0, max_val=1.0)(kin)
    assert jnp.allclose(kin_clipped.J, jnp.array([[0.0, 1.0], [0.5, 0.0]]))

    # NonlinearIsing: preserves zero diagonal
    nl_clipped = ClipCouplings(min_val=0.5, max_val=2.0)(_model())
    assert jnp.array_equal(jnp.diag(nl_clipped.J), jnp.zeros(3))
    assert jnp.allclose(
        nl_clipped.J, jnp.array([[0.0, 2.0, 2.0], [0.5, 0.0, 0.5], [1.0, 2.0, 0.0]])
    )

    # SparseIsing: clips active weights and keeps padded slots at 0
    edges = jnp.array([[0, 1], [1, 2]], dtype=jnp.int32)
    sparse = SparseIsing.from_edges(3, edges, jnp.array([-0.8, 1.5]))
    sparse_clipped = ClipCouplings(min_val=0.1, max_val=1.0)(sparse)
    assert jnp.all(sparse_clipped.weights[~sparse_clipped.mask] == 0.0)
    assert jnp.all(sparse_clipped.weights[sparse_clipped.mask] >= 0.1)
    assert jnp.all(sparse_clipped.weights[sparse_clipped.mask] <= 1.0)
    sparse_nn = NonnegativeCouplings()(sparse)
    assert jnp.all(sparse_nn.weights >= 0.0)
    assert jnp.all(sparse_nn.weights[~sparse_nn.mask] == 0.0)

    # LatticeIsing: clips offset weights
    lat = LatticeIsing.grid_1d(4, radius=2, weights=jnp.array([-0.5, 1.5]))
    lat_clipped = ClipCouplings(min_val=0.0, max_val=1.0)(lat)
    assert jnp.allclose(lat_clipped.weights, jnp.array([0.0, 1.0]))

    # EnforceInvariants inside Compose restores invariants before masking & clipping
    corrupted = eqx.tree_at(
        lambda m: m.J,
        ising,
        jnp.array([[5.0, -3.0, 2.0], [1.0, -4.0, 0.5], [0.0, 0.5, 2.0]]),
    )
    sym_mask = jnp.array(
        [[False, True, True], [True, False, False], [True, False, False]]
    )
    pipeline = Compose(EnforceInvariants(), ApplyMask(sym_mask), NonnegativeCouplings())
    projected = pipeline(corrupted)
    assert jnp.array_equal(projected.J, projected.J.T)
    assert jnp.array_equal(jnp.diag(projected.J), jnp.zeros(3))
    assert jnp.all(projected.J[~sym_mask] == 0.0)
    assert jnp.all(projected.J >= 0.0)
    # (0, 2) averages (2.0 + 0.0) / 2 = 1.0; (0, 1) averages (-3.0 + 1.0) / 2 = -1.0 -> 0.0
    assert jnp.allclose(
        projected.J, jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    )


@pytest.mark.parametrize('bad_eps', [-1e-6, float('nan'), float('inf'), -float('inf')])
def test_normalize_rows_rejects_invalid_eps(bad_eps):
    with pytest.raises(ValueError, match='eps'):
        NormalizeRows(eps=bad_eps)


def test_normalize_rows_zero_row_gradient_is_finite_and_trainable():
    zero_model = NonlinearIsing(
        J=jnp.zeros((3, 3)),
        h=jnp.zeros(3),
        potential=PiecewiseLinearPotential.uniform(4, 2.0),
    )

    def loss_sq(m: NonlinearIsing) -> jnp.ndarray:
        proj = NormalizeRows()(m)
        return jnp.sum(proj.J**2)

    grad = eqx.filter_grad(loss_sq)(zero_model)
    assert jnp.all(jnp.isfinite(grad.J))
    assert jnp.array_equal(grad.J, jnp.zeros((3, 3)))

    # End-to-end PL fit with a zero row in J succeeds without NaNs
    X = jnp.array(
        [[1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]],
        dtype=jnp.float32,
    )
    partial_model = NonlinearIsing(
        J=jnp.array([[0.0, 0.2, 0.1], [0.0, 0.0, 0.0], [0.1, -0.2, 0.0]]),
        h=jnp.zeros(3),
        potential=PiecewiseLinearPotential.uniform(4, 2.0),
    )
    res = jxs.fit(
        X,
        Pseudolikelihood(
            solver=Optax.adam(0.05, max_steps=2),
            constraint=NormalizeRows(),
        ),
        init_model=partial_model,
    )
    assert res.history is not None
    assert jnp.all(jnp.isfinite(res.history))
    assert jnp.all(jnp.isfinite(res.model.J))
    assert jnp.all(jnp.isfinite(res.model.h))
    assert jnp.all(jnp.isfinite(res.model.potential.values))


def test_apply_mask_rejects_asymmetric_mask_on_ising_model():
    asym_mask = grid_knn_mask(3, 3, k=3, periodic=False, symmetrize=False)
    assert not bool(jnp.array_equal(asym_mask, asym_mask.T))
    sym_mask = grid_knn_mask(3, 3, k=3, periodic=False, symmetrize=True)

    ising = Ising.zeros(9)
    with pytest.raises(ValueError, match='symmetric'):
        ApplyMask(asym_mask)(ising)

    projected_ising = ApplyMask(sym_mask)(ising)
    assert isinstance(projected_ising, Ising)

    # Asymmetric masks remain valid on asymmetric models (NonlinearIsing, KineticIsing)
    cp = NonlinearIsing(
        J=jnp.ones((9, 9)) - jnp.eye(9),
        h=jnp.zeros(9),
        potential=PiecewiseLinearPotential.uniform(4, 2.0),
    )
    cp_proj = ApplyMask(asym_mask)(cp)
    assert jnp.all(cp_proj.J[~asym_mask] == 0.0)

    kin = KineticIsing(J=jnp.ones((9, 9)), h=jnp.zeros(9))
    kin_proj = ApplyMask(asym_mask)(kin)
    assert jnp.all(kin_proj.J[~asym_mask] == 0.0)


def test_constraint_modules_do_not_retrigger_filter_jit_compilation():
    traces = 0

    @eqx.filter_jit
    def apply_constraint(model, constraint):
        nonlocal traces
        traces += 1
        return constraint(model)

    model = _model()
    mask_a = jnp.array(
        [[False, True, False], [False, False, True], [True, False, False]]
    )
    mask_b = jnp.array(
        [[False, False, True], [True, False, False], [False, True, False]]
    )

    # 1. Two freshly created ApplyMask instances -> 1 trace
    traces = 0
    out_a = apply_constraint(model, ApplyMask(mask_a))
    out_b = apply_constraint(model, ApplyMask(mask_b))
    assert traces == 1
    assert jnp.all(out_a.J[~mask_a] == 0.0)
    assert jnp.all(out_b.J[~mask_b] == 0.0)

    # 2. Two freshly created NormalizeRows instances -> 1 trace
    traces = 0
    _ = apply_constraint(model, NormalizeRows())
    _ = apply_constraint(model, NormalizeRows())
    assert traces == 1

    # 3. Two freshly created ClipCouplings / NonnegativeCouplings / EnforceInvariants -> 1 trace each
    traces = 0
    _ = apply_constraint(model, ClipCouplings(-1.0, 1.0))
    _ = apply_constraint(model, ClipCouplings(-1.0, 1.0))
    assert traces == 1

    traces = 0
    _ = apply_constraint(model, NonnegativeCouplings())
    _ = apply_constraint(model, NonnegativeCouplings())
    assert traces == 1

    traces = 0
    _ = apply_constraint(model, EnforceInvariants())
    _ = apply_constraint(model, EnforceInvariants())
    assert traces == 1

    # 4. Two freshly created Compose pipelines -> 1 trace
    traces = 0
    _ = apply_constraint(
        model,
        Compose(
            EnforceInvariants(),
            ApplyMask(mask_a),
            NonnegativeCouplings(),
            NormalizeRows(),
        ),
    )
    _ = apply_constraint(
        model,
        Compose(
            EnforceInvariants(),
            ApplyMask(mask_b),
            NonnegativeCouplings(),
            NormalizeRows(),
        ),
    )
    assert traces == 1

    # All constraint modules are eqx.Module PyTrees
    assert isinstance(ApplyMask(mask_a), eqx.Module)
    assert isinstance(ClipCouplings(-1.0, 1.0), eqx.Module)
    assert isinstance(NonnegativeCouplings(), eqx.Module)
    assert isinstance(EnforceInvariants(), eqx.Module)
    assert isinstance(NormalizeRows(), eqx.Module)
    assert isinstance(Compose(ApplyMask(mask_a), NormalizeRows()), eqx.Module)
    assert resolve_filter_spec(model) == default_filter_spec(model)


def test_default_penalty_filter_spec_excludes_fields_by_default():
    ising = Ising.zeros(4)
    pen_default = default_penalty_filter_spec(ising)
    assert pen_default.J is True
    assert pen_default.h is False

    pen_fields = default_penalty_filter_spec(ising, penalize_fields=True)
    assert pen_fields.J is True
    assert pen_fields.h is True

    # Works on NonlinearIsing with custom filter_spec freezing potential
    cp = _model()
    spec_no_pot = eqx.tree_at(lambda s: s.potential, default_filter_spec(cp), False)
    pen_cp = default_penalty_filter_spec(cp, filter_spec=spec_no_pot)
    assert pen_cp.J is True
    assert pen_cp.h is False
    assert pen_cp.potential.values is False
    assert pen_cp.potential.knots is False

    # Works on SparseIsing (frozen structural arrays stay False, h excluded)
    edges = jnp.array([[0, 1], [1, 2]], dtype=jnp.int32)
    sparse = SparseIsing.from_edges(3, edges)
    pen_sparse = default_penalty_filter_spec(sparse)
    assert pen_sparse.weights is True
    assert pen_sparse.h is False
    assert pen_sparse.neighbors is False

    # Works on KineticIsing (eqx.Module declaring unpenalized_fields = ("h",))
    kin = KineticIsing.zeros(3)
    pen_kin = default_penalty_filter_spec(kin)
    assert pen_kin.J is True
    assert pen_kin.h is False
    pen_kin_fields = default_penalty_filter_spec(kin, penalize_fields=True)
    assert pen_kin_fields.J is True and pen_kin_fields.h is True
