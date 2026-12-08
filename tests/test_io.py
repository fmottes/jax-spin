"""Tests for unified model serialization (jxs.save / jxs.load)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin.models import (
    EnergyModel,
    IdentityPotential,
    Independent,
    Interpolated,
    Ising,
    KineticIsing,
    LatticeIsing,
    LowRankSparseIsing,
    NonlinearIsing,
    PerSitePotential,
    PiecewiseLinearPotential,
    SparseCouplings,
    SparseIsing,
)


class _CustomMLP(eqx.Module):
    w: jnp.ndarray
    b: jnp.ndarray
    scale: float = eqx.field(static=True)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.scale * jnp.tanh(x * self.w + self.b)


class _CustomFieldModel(EnergyModel):
    h: jnp.ndarray
    gain: float = eqx.field(static=True)

    @property
    def n_spins(self) -> int:
        return int(self.h.shape[0])

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        return -self.gain * jnp.dot(self.h, state)


class _OtherCustomModel(EnergyModel):
    h: jnp.ndarray

    @property
    def n_spins(self) -> int:
        return int(self.h.shape[0])

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        return -jnp.dot(self.h, state)


class _IsingSubclass(Ising):
    extra: jnp.ndarray

    def __init__(self, J: jnp.ndarray, h: jnp.ndarray, extra: jnp.ndarray):
        super().__init__(J=J, h=h)
        self.extra = jnp.asarray(extra)


class _NamespaceA:
    class _SameNameModel(EnergyModel):
        h: jnp.ndarray

        @property
        def n_spins(self) -> int:
            return int(self.h.shape[0])

        def energy(self, state: jnp.ndarray) -> jnp.ndarray:
            return -jnp.dot(self.h, state)


class _NamespaceB:
    class _SameNameModel(EnergyModel):
        h: jnp.ndarray

        @property
        def n_spins(self) -> int:
            return int(self.h.shape[0])

        def energy(self, state: jnp.ndarray) -> jnp.ndarray:
            return -jnp.dot(self.h, state)


class TestUnifiedSaveLoad:
    @pytest.mark.parametrize('compressed', [False, True])
    def test_ising_model_roundtrip(self, tmp_path: Path, compressed: bool) -> None:
        model = Ising.random(6, key=jax.random.PRNGKey(0))
        path = tmp_path / 'ising.jxs'
        jxs.save(path, model, compressed=compressed)
        assert path.exists()

        reloaded = jxs.load(path)
        assert type(reloaded) is Ising
        assert jnp.array_equal(reloaded.J, model.J)
        assert jnp.array_equal(reloaded.h, model.h)
        assert reloaded.J.dtype == model.J.dtype
        assert reloaded.h.dtype == model.h.dtype

        state = jnp.array([1, -1, 1, 1, -1, -1], dtype=jnp.int8)
        assert jnp.allclose(reloaded.energy(state), model.energy(state))

    def test_str_path_without_extension_is_not_mutated(self, tmp_path: Path) -> None:
        model = Independent(jnp.array([0.2, -0.5, 0.8], dtype=jnp.float32))
        path_str = str(tmp_path / 'checkpoint_no_ext')
        jxs.save(path_str, model)
        assert Path(path_str).exists()
        assert not Path(path_str + '.npz').exists()

        reloaded = jxs.load(path_str)
        assert type(reloaded) is Independent
        assert jnp.array_equal(reloaded.h, model.h)

    def test_kinetic_ising_roundtrip(self, tmp_path: Path) -> None:
        model = KineticIsing.random(5, key=jax.random.PRNGKey(1))
        path = tmp_path / 'kinetic.jxs'
        jxs.save(path, model)

        reloaded = jxs.load(path)
        assert type(reloaded) is KineticIsing
        assert jnp.array_equal(reloaded.J, model.J)
        assert jnp.array_equal(reloaded.h, model.h)

    def test_sparse_models_and_empty_edges_roundtrip(self, tmp_path: Path) -> None:
        edges = jxs.graphs.grid_lattice_edges(3, 3, radius=1, periodic=True)
        weights = jnp.linspace(-0.3, 0.4, edges.shape[0], dtype=jnp.float32)
        h = jnp.linspace(-0.2, 0.2, 9, dtype=jnp.float32)
        model = SparseIsing.from_edges(9, edges, edge_weights=weights, h=h)

        path = tmp_path / 'sparse.jxs'
        jxs.save(path, model)
        reloaded = jxs.load(path)
        assert type(reloaded) is SparseIsing
        assert jnp.array_equal(reloaded.neighbors, model.neighbors)
        assert jnp.array_equal(reloaded.weights, model.weights)
        assert jnp.array_equal(reloaded.mask, model.mask)
        assert jnp.array_equal(reloaded.rev_slot, model.rev_slot)
        assert jnp.array_equal(reloaded.h, model.h)
        assert reloaded.mask.dtype == jnp.bool_
        assert reloaded.neighbors.dtype == jnp.int32

        # Standalone SparseCouplings roundtrip
        c_path = tmp_path / 'couplings.jxs'
        jxs.save(c_path, model.couplings)
        c_reloaded = jxs.load(c_path)
        assert type(c_reloaded) is SparseCouplings
        assert jnp.array_equal(c_reloaded.weights, model.couplings.weights)

        # Degenerate zero-edge SparseIsing
        empty_sparse = SparseIsing.from_edges(
            4, jnp.zeros((0, 2), dtype=jnp.int32), h=jnp.zeros(4, dtype=jnp.float32)
        )
        empty_path = tmp_path / 'empty_sparse.jxs'
        jxs.save(empty_path, empty_sparse)
        empty_reloaded = jxs.load(empty_path)
        assert empty_reloaded.max_degree == 0
        assert jnp.array_equal(empty_reloaded.h, empty_sparse.h)

    def test_low_rank_sparse_roundtrip(self, tmp_path: Path) -> None:
        edges = jxs.graphs.grid_lattice_edges(3, 3, radius=1, periodic=False)
        edge_weights = jnp.full((edges.shape[0],), 0.2, dtype=jnp.float32)
        sparse = SparseCouplings.from_edges(9, edges, edge_weights=edge_weights)
        with_sparse = LowRankSparseIsing.random(
            9, rank=3, sparse=sparse, key=jax.random.PRNGKey(2)
        )
        pure = LowRankSparseIsing.random(
            9, rank=2, sparse=None, key=jax.random.PRNGKey(3)
        )
        zero_rank = LowRankSparseIsing.zeros(5, rank=0)

        for name, model in [
            ('lr_sparse', with_sparse),
            ('lr_pure', pure),
            ('lr_zero_rank', zero_rank),
        ]:
            path = tmp_path / f'{name}.jxs'
            jxs.save(path, model)
            reloaded = jxs.load(path)
            assert type(reloaded) is LowRankSparseIsing
            assert jnp.array_equal(reloaded.U, model.U)
            assert jnp.array_equal(reloaded.d, model.d)
            assert jnp.array_equal(reloaded.h, model.h)
            if model.sparse is None:
                assert reloaded.sparse is None
            else:
                assert reloaded.sparse is not None
                assert jnp.array_equal(reloaded.sparse.weights, model.sparse.weights)
                assert jnp.array_equal(
                    reloaded.sparse.neighbors, model.sparse.neighbors
                )

    def test_conv_lattice_variants_roundtrip(self, tmp_path: Path) -> None:
        models = [
            LatticeIsing.grid_2d(4, 4, radius=2, periodic=True, weights=0.3),
            LatticeIsing.grid_1d(
                8,
                radius=2,
                periodic=False,
                weights=jnp.array([0.4, -0.15], dtype=jnp.float32),
                h=jnp.linspace(-0.2, 0.2, 8, dtype=jnp.float32),
            ),
            LatticeIsing(
                grid_shape=(5,),
                offsets=(),
                weights=jnp.zeros((0,), dtype=jnp.float32),
                h=jnp.array([0.5], dtype=jnp.float32),
                periodic=True,
            ),
        ]
        for i, model in enumerate(models):
            path = tmp_path / f'conv_{i}.jxs'
            jxs.save(path, model)
            reloaded = jxs.load(path)
            assert type(reloaded) is LatticeIsing
            assert reloaded.grid_shape == model.grid_shape
            assert reloaded.offsets == model.offsets
            assert reloaded.periodic == model.periodic
            assert reloaded.h.shape == model.h.shape
            assert jnp.array_equal(reloaded.weights, model.weights)
            assert jnp.array_equal(reloaded.h, model.h)

    def test_custom_potential_builtin_potentials_roundtrip(
        self, tmp_path: Path
    ) -> None:
        J = jnp.array([[0.0, 0.3, -0.2], [-0.1, 0.0, 0.4], [0.2, 0.1, 0.0]])
        h = jnp.array([0.1, -0.2, 0.3])
        potentials = [
            IdentityPotential(),
            PiecewiseLinearPotential(
                knots=jnp.array([-1.5, 0.0, 1.5]),
                values=jnp.array([-0.8, 0.1, 1.2]),
            ),
            PerSitePotential(
                knots=jnp.tile(jnp.array([-1.0, 0.0, 1.0]), (3, 1)),
                values=jnp.array(
                    [[-0.3, 0.0, 0.4], [-0.5, 0.1, 0.2], [-0.1, 0.0, 0.8]]
                ),
            ),
        ]
        state = jnp.array([1.0, -1.0, 1.0])
        for i, pot in enumerate(potentials):
            model = NonlinearIsing(J=J, h=h, potential=pot)
            path = tmp_path / f'cp_{i}.jxs'
            jxs.save(path, model)
            reloaded = jxs.load(path)
            assert type(reloaded) is NonlinearIsing
            assert type(reloaded.potential) is type(pot)
            assert jnp.array_equal(reloaded.J, model.J)
            assert jnp.array_equal(reloaded.h, model.h)
            assert jnp.allclose(reloaded.energy(state), model.energy(state))

    def test_custom_potential_arbitrary_callable_and_module_roundtrip(
        self, tmp_path: Path
    ) -> None:
        J = jnp.array([[0.0, 0.3, -0.2], [-0.1, 0.0, 0.4], [0.2, 0.1, 0.0]])
        h = jnp.array([0.1, -0.2, 0.3])
        state = jnp.array([1.0, -1.0, 1.0])

        # Stateless callable (jnp.tanh)
        model_fn = NonlinearIsing(J=J, h=h, potential=jnp.tanh)
        path_fn = tmp_path / 'cp_tanh.jxs'
        jxs.save(path_fn, model_fn)

        with pytest.raises(ValueError, match='Pass `like=<template>`'):
            jxs.load(path_fn)

        template_fn = NonlinearIsing.zeros(3, potential=jnp.tanh)
        reloaded_fn = jxs.load(path_fn, like=template_fn)
        assert reloaded_fn.potential is jnp.tanh
        assert jnp.array_equal(reloaded_fn.J, model_fn.J)
        assert jnp.allclose(reloaded_fn.energy(state), model_fn.energy(state))

        # Stateless callable also reloads with a minimal dummy template size
        reloaded_fn_min = jxs.load(
            path_fn, like=NonlinearIsing.zeros(1, potential=jnp.tanh)
        )
        assert reloaded_fn_min.n_spins == 3
        assert jnp.array_equal(reloaded_fn_min.J, model_fn.J)

        # Stateful Equinox module potential
        pot_mlp = _CustomMLP(
            w=jnp.array(1.7, dtype=jnp.float32),
            b=jnp.array(-0.25, dtype=jnp.float32),
            scale=2.5,
        )
        model_mlp = NonlinearIsing(J=J, h=h, potential=pot_mlp)
        path_mlp = tmp_path / 'cp_mlp.jxs'
        jxs.save(path_mlp, model_mlp)

        template_mlp = NonlinearIsing.zeros(
            3,
            potential=_CustomMLP(
                w=jnp.array(0.0, dtype=jnp.float32),
                b=jnp.array(0.0, dtype=jnp.float32),
                scale=2.5,
            ),
        )
        reloaded_mlp = jxs.load(path_mlp, like=template_mlp)
        assert isinstance(reloaded_mlp.potential, _CustomMLP)
        assert jnp.array_equal(reloaded_mlp.potential.w, pot_mlp.w)
        assert jnp.array_equal(reloaded_mlp.potential.b, pot_mlp.b)
        assert reloaded_mlp.potential.scale == pot_mlp.scale
        assert jnp.allclose(reloaded_mlp.energy(state), model_mlp.energy(state))

    def test_interpolated_model_roundtrip(self, tmp_path: Path) -> None:
        base = Independent(jnp.array([0.1, -0.2, 0.3, -0.4]))
        target = Ising.random(4, key=jax.random.PRNGKey(7))
        interp = Interpolated(base, target, beta=0.35)

        path = tmp_path / 'interp.jxs'
        jxs.save(path, interp)
        reloaded = jxs.load(path)

        assert type(reloaded) is Interpolated
        assert type(reloaded.model_a) is Independent
        assert type(reloaded.model_b) is Ising
        assert reloaded.beta.shape == ()
        assert jnp.array_equal(reloaded.beta, interp.beta)

        state = jnp.array([1.0, -1.0, 1.0, -1.0])
        assert jnp.allclose(reloaded.energy(state), interp.energy(state))

        # Interpolated wrapping a custom model
        custom_b = _CustomFieldModel(h=jnp.array([0.5, -0.5, 0.2, -0.1]), gain=1.5)
        interp_custom = Interpolated(base, custom_b, beta=0.6)
        path_c = tmp_path / 'interp_custom.jxs'
        jxs.save(path_c, interp_custom)

        with pytest.raises(ValueError, match='Pass `like=<template>`'):
            jxs.load(path_c)

        template = Interpolated(
            Independent(jnp.zeros(4)),
            _CustomFieldModel(h=jnp.zeros(4), gain=1.5),
            beta=0.0,
        )
        reloaded_c = jxs.load(path_c, like=template)
        assert jnp.allclose(reloaded_c.energy(state), interp_custom.energy(state))

    def test_custom_model_and_builtin_subclass_roundtrip(self, tmp_path: Path) -> None:
        custom = _CustomFieldModel(h=jnp.array([0.2, -0.4, 0.9]), gain=2.0)
        path = tmp_path / 'custom.jxs'
        jxs.save(path, custom)

        with pytest.raises(ValueError, match='Pass `like=<template>`'):
            jxs.load(path)

        reloaded = jxs.load(path, like=_CustomFieldModel(h=jnp.zeros(3), gain=2.0))
        assert type(reloaded) is _CustomFieldModel
        assert jnp.array_equal(reloaded.h, custom.h)
        assert reloaded.gain == custom.gain

        # Subclass of built-in Ising is NOT silently truncated to Ising
        sub = _IsingSubclass(
            J=jnp.array([[0.0, 0.5], [0.5, 0.0]]),
            h=jnp.array([0.1, -0.1]),
            extra=jnp.array([42.0, 7.0]),
        )
        sub_path = tmp_path / 'sub.jxs'
        jxs.save(sub_path, sub)
        with pytest.raises(ValueError, match='Pass `like=<template>`'):
            jxs.load(sub_path)

        sub_reloaded = jxs.load(
            sub_path,
            like=_IsingSubclass(
                J=jnp.zeros((2, 2)), h=jnp.zeros(2), extra=jnp.zeros(2)
            ),
        )
        assert type(sub_reloaded) is _IsingSubclass
        assert jnp.array_equal(sub_reloaded.extra, sub.extra)

    def test_bfloat16_and_sampler_end_to_end(self, tmp_path: Path) -> None:
        model = Ising.random(5, dtype=jnp.bfloat16, key=jax.random.PRNGKey(9))
        path = tmp_path / 'bf16.jxs'
        jxs.save(path, model)
        reloaded = jxs.load(path)
        assert reloaded.J.dtype == jnp.bfloat16
        assert reloaded.h.dtype == jnp.bfloat16
        assert jnp.array_equal(reloaded.J, model.J)
        assert jnp.array_equal(reloaded.h, model.h)

        # End-to-end sampling on reloaded model
        conv = LatticeIsing.grid_2d(4, 4, weights=0.3)
        conv_path = tmp_path / 'conv_sample.jxs'
        jxs.save(conv_path, conv)
        conv_reloaded = jxs.load(conv_path)
        samples = jxs.sample(
            conv_reloaded,
            jxs.sampling.Gibbs(n_samples=20, burn_in=5),
            key=jax.random.PRNGKey(10),
        )
        assert samples.shape == (20, 16)

    def test_float64_and_standalone_potentials_roundtrip(self, tmp_path: Path) -> None:
        with jax.enable_x64():
            model64 = Ising.random(4, dtype=jnp.float64, key=jax.random.PRNGKey(11))
            path64 = tmp_path / 'ising64.jxs'
            jxs.save(path64, model64)
            reloaded64 = jxs.load(path64)
            assert reloaded64.J.dtype == jnp.float64
            assert reloaded64.h.dtype == jnp.float64
            assert jnp.array_equal(reloaded64.J, model64.J)
            assert jnp.array_equal(reloaded64.h, model64.h)

        # Trained NonlinearIsing end-to-end fit -> save -> load -> nll
        X = jnp.array(
            [
                [1, -1, 1, -1],
                [-1, 1, -1, 1],
                [1, 1, -1, -1],
                [-1, -1, 1, 1],
                [1, -1, -1, 1],
            ],
            dtype=jnp.int8,
        )
        init_ebm = NonlinearIsing.zeros(
            4, potential=PiecewiseLinearPotential.uniform(n_segments=4, h_max=2.0)
        )
        res = jxs.fit(
            X,
            jxs.inference.Pseudolikelihood(
                solver=jxs.inference.Optax.adam(1e-2, max_steps=10)
            ),
            init_model=init_ebm,
        )
        ebm_path = tmp_path / 'trained_ebm.jxs'
        jxs.save(ebm_path, res.model)
        ebm_reloaded = jxs.load(ebm_path)
        assert jnp.allclose(jxs.nll(X, ebm_reloaded), jxs.nll(X, res.model))

        for name, pot in [
            ('id', IdentityPotential()),
            (
                'pwl',
                PiecewiseLinearPotential.uniform(n_segments=4, h_max=2.0),
            ),
            (
                'persite',
                PerSitePotential.uniform(n_spins=3, n_segments=4, h_max=2.0),
            ),
        ]:
            p = tmp_path / f'{name}.jxs'
            jxs.save(p, pot)
            loaded = jxs.load(p)
            assert type(loaded) is type(pot)

    @pytest.mark.parametrize('compressed', [False, True])
    def test_bytesio_binary_stream_roundtrip(self, compressed: bool) -> None:
        model = Ising.random(5, key=jax.random.PRNGKey(21))
        buf = io.BytesIO()
        jxs.save(buf, model, compressed=compressed)
        buf.seek(0)

        reloaded = jxs.load(buf)
        assert type(reloaded) is Ising
        assert jnp.array_equal(reloaded.J, model.J)
        assert jnp.array_equal(reloaded.h, model.h)

        custom = _CustomFieldModel(h=jnp.array([0.3, -0.7, 1.1]), gain=2.5)
        custom_buf = io.BytesIO()
        jxs.save(custom_buf, custom, compressed=compressed)
        custom_buf.seek(0)
        reloaded_custom = jxs.load(
            custom_buf, like=_CustomFieldModel(h=jnp.zeros(3), gain=2.5)
        )
        assert type(reloaded_custom) is _CustomFieldModel
        assert jnp.array_equal(reloaded_custom.h, custom.h)
        assert reloaded_custom.gain == custom.gain

    def test_custom_pytree_module_and_qualname_validation(self, tmp_path: Path) -> None:
        # Same __name__, different __qualname__ must be rejected
        model_a = _NamespaceA._SameNameModel(h=jnp.array([0.2, -0.4]))
        buf = io.BytesIO()
        jxs.save(buf, model_a)
        buf.seek(0)

        reloaded_a = jxs.load(buf, like=_NamespaceA._SameNameModel(h=jnp.zeros(2)))
        assert type(reloaded_a) is _NamespaceA._SameNameModel
        assert jnp.array_equal(reloaded_a.h, model_a.h)

        buf.seek(0)
        with pytest.raises(
            TypeError,
            match=r'Template type mismatch.*_NamespaceA\._SameNameModel.*_NamespaceB\._SameNameModel',
        ):
            jxs.load(buf, like=_NamespaceB._SameNameModel(h=jnp.zeros(2)))

        # Same __name__ and __qualname__, different __module__ must be rejected
        custom = _CustomFieldModel(h=jnp.array([1.0, -2.0, 3.0]), gain=1.0)
        orig_path = tmp_path / 'custom_mod_orig.jxs'
        jxs.save(orig_path, custom)

        tampered_path = tmp_path / 'custom_mod_tampered.jxs'
        with (
            zipfile.ZipFile(orig_path, 'r') as src,
            zipfile.ZipFile(tampered_path, 'w') as dst,
        ):
            for info in src.infolist():
                payload = src.read(info.filename)
                if info.filename == 'metadata.json':
                    meta = json.loads(payload.decode('utf-8'))
                    meta['root']['module'] = 'other.module'
                    payload = json.dumps(meta).encode('utf-8')
                dst.writestr(info, payload)

        with pytest.raises(
            TypeError,
            match=r'Template type mismatch.*other\.module\._CustomFieldModel',
        ):
            jxs.load(tampered_path, like=_CustomFieldModel(h=jnp.zeros(3), gain=1.0))

    def test_like_validation_and_error_handling(self, tmp_path: Path) -> None:
        # Non-model passed to save()
        with pytest.raises(TypeError, match='expects a jax_spin model'):
            jxs.save(tmp_path / 'bad.jxs', {'J': 1})  # type: ignore[arg-type]

        # FitResult hint when user forgets `.model`
        X = jnp.array(
            [[1, -1, 1], [-1, 1, -1], [1, 1, -1], [-1, -1, 1]], dtype=jnp.int8
        )
        fit_res = jxs.fit(X, jxs.inference.IndependentMLE())
        with pytest.raises(TypeError, match='result.model'):
            jxs.save(tmp_path / 'fit_res.jxs', fit_res)  # type: ignore[arg-type]
        assert not (tmp_path / 'fit_res.jxs').exists()

        # Built-in model with matching vs mismatched like
        ising = Ising.random(4, key=jax.random.PRNGKey(4))
        ising_path = tmp_path / 'ising.jxs'
        jxs.save(ising_path, ising)
        same_like = jxs.load(ising_path, like=Ising.zeros(4))
        assert jnp.array_equal(same_like.J, ising.J)
        with pytest.raises(TypeError, match='Template type mismatch'):
            jxs.load(ising_path, like=Independent(jnp.zeros(4)))

        # Custom model mismatched type / shape
        custom = _CustomFieldModel(h=jnp.array([1.0, 2.0, 3.0]), gain=1.0)
        custom_path = tmp_path / 'custom_err.jxs'
        jxs.save(custom_path, custom)
        with pytest.raises(TypeError, match='Template type mismatch'):
            jxs.load(custom_path, like=_OtherCustomModel(h=jnp.zeros(3)))
        with pytest.raises(ValueError, match='shape mismatch'):
            jxs.load(custom_path, like=_CustomFieldModel(h=jnp.zeros(5), gain=1.0))

        # Missing file
        with pytest.raises(FileNotFoundError):
            jxs.load(tmp_path / 'does_not_exist.jxs')

        # Not a zip file
        bad_file = tmp_path / 'not_a_zip.jxs'
        bad_file.write_text('hello world')
        with pytest.raises(ValueError, match='not a valid jax-spin model archive'):
            jxs.load(bad_file)

        # Zip missing metadata.json
        no_meta = tmp_path / 'no_meta.jxs'
        with zipfile.ZipFile(no_meta, 'w') as zf:
            zf.writestr('other.txt', 'x')
        with pytest.raises(ValueError, match='missing'):
            jxs.load(no_meta)

        # Unsupported format version (including boolean True != 1)
        for bad_version in (999, True):
            bad_ver = tmp_path / f'bad_ver_{bad_version}.jxs'
            with zipfile.ZipFile(bad_ver, 'w') as zf:
                zf.writestr(
                    'metadata.json',
                    json.dumps(
                        {
                            'format': 'jax-spin',
                            'format_version': bad_version,
                            'root': {},
                        }
                    ),
                )
            with pytest.raises(
                ValueError, match='Unsupported jax-spin archive format_version'
            ):
                jxs.load(bad_ver)

        # Path traversal array reference rejected
        traversal = tmp_path / 'traversal.jxs'
        with zipfile.ZipFile(traversal, 'w') as zf:
            zf.writestr(
                'metadata.json',
                json.dumps(
                    {
                        'format': 'jax-spin',
                        'format_version': 1,
                        'root': {
                            'kind': 'builtin',
                            'type': 'Independent',
                            'params': {
                                'h': {
                                    'array': 'arrays/../secret.npy',
                                    'shape': [2],
                                    'dtype': 'float32',
                                }
                            },
                        },
                    }
                ),
            )
        with pytest.raises(ValueError, match='Invalid archive array path'):
            jxs.load(traversal)

        # Pickle payload inside .npy is rejected (allow_pickle=False)
        pickled = tmp_path / 'pickled.jxs'
        with zipfile.ZipFile(pickled, 'w') as zf:
            buf = io.BytesIO()
            np.save(buf, np.array([{'a': 1}], dtype=object), allow_pickle=True)
            zf.writestr('arrays/a0000.npy', buf.getvalue())
            zf.writestr(
                'metadata.json',
                json.dumps(
                    {
                        'format': 'jax-spin',
                        'format_version': 1,
                        'root': {
                            'kind': 'builtin',
                            'type': 'Independent',
                            'params': {
                                'h': {
                                    'array': 'arrays/a0000.npy',
                                    'shape': [1],
                                    'dtype': 'object',
                                }
                            },
                        },
                    }
                ),
            )
        with pytest.raises(ValueError, match='Failed to decode array entry'):
            jxs.load(pickled)


def test_load_v0_1_0_development_archive():
    """The fixture was written by the save implementation at commit 2f4bfa0."""

    path = Path(__file__).parent / 'fixtures' / 'ising-v0.1.0.jxs'
    model = jxs.load(path)
    assert isinstance(model, jxs.models.Ising)
    expected_J = jnp.array([[0.0, 0.25, -0.5], [0.25, 0.0, 0.125], [-0.5, 0.125, 0.0]])
    expected_h = jnp.array([0.125, -0.25, 0.5])
    assert jnp.array_equal(model.J, expected_J)
    assert jnp.array_equal(model.h, expected_h)
    states = jnp.array([[1, 1, 1], [1, -1, 1]], dtype=jnp.int8)
    assert jnp.allclose(model.batch_energy(states), jnp.array([-0.25, 0.0]))
    assert jnp.allclose(
        model.conditional_logits(states[1]), jnp.array([-1.25, 0.25, -0.25])
    )
    exact = jxs.log_partition(model)
    assert jnp.allclose(
        jxs.log_prob(states, model, log_z=exact), jnp.array([0.25, 0.0]) - exact.log_z
    )
