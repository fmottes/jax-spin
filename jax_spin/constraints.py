"""Composable training-time parameter projections for spin models."""

import math
from collections.abc import Callable
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models.base import SpinModel

__all__ = [
    'ApplyMask',
    'ClipCouplings',
    'Compose',
    'Constraint',
    'EnforceInvariants',
    'NonnegativeCouplings',
    'NormalizeRows',
]

Constraint = Callable[[Any], SpinModel]


class EnforceInvariants(eqx.Module):
    """Projection restoring a model's structural invariants via ``project_invariants()``."""

    def __call__[ModelT: SpinModel](self, model: ModelT) -> ModelT:
        return model.project_invariants()


class ApplyMask(eqx.Module):
    """Projection that zeros coupling entries outside a boolean ``mask``.

    For symmetric-coupling models (such as :class:`~jax_spin.models.Ising`),
    ``mask`` must be symmetric; asymmetric masks are allowed for asymmetric
    models such as :class:`~jax_spin.models.NonlinearIsing` and
    :class:`~jax_spin.models.KineticIsing`.

    Also recognized natively by :class:`~jax_spin.inference.DecoupledPseudolikelihood`
    and :class:`~jax_spin.inference.KineticMLE` fast paths.
    """

    mask: jnp.ndarray
    is_symmetric: bool | None = eqx.field(static=True)

    def __init__(self, mask: jnp.ndarray):
        mask_arr = jnp.asarray(mask)
        if mask_arr.ndim != 2 or mask_arr.shape[0] != mask_arr.shape[1]:
            raise ValueError(f'mask must be square, got shape {mask_arr.shape}')
        if not jnp.issubdtype(mask_arr.dtype, jnp.bool_):
            raise ValueError('mask must have boolean dtype')
        self.mask = mask_arr
        if isinstance(mask_arr, jax.core.Tracer):
            self.is_symmetric = None
        else:
            with jax.ensure_compile_time_eval():
                self.is_symmetric = bool(jnp.array_equal(mask_arr, mask_arr.T))

    def __call__[ModelT: SpinModel](self, model: ModelT) -> ModelT:
        apply = getattr(model, '_apply_coupling_mask', None)
        if apply is None:
            raise TypeError(f'{type(model).__name__} has no coupling matrix J')
        return cast(ModelT, apply(self.mask, is_symmetric=self.is_symmetric))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ApplyMask):
            return NotImplemented
        if self is other:
            return True
        if isinstance(self.mask, jax.core.Tracer) or isinstance(
            other.mask, jax.core.Tracer
        ):
            return False
        with jax.ensure_compile_time_eval():
            return self.is_symmetric == other.is_symmetric and bool(
                jnp.array_equal(self.mask, other.mask)
            )


def _clip_couplings[ModelT: SpinModel](
    model: ModelT, min_val: float | None, max_val: float | None
) -> ModelT:
    clip = getattr(model, '_clip_couplings', None)
    if clip is None:
        raise TypeError(
            f'ClipCouplings does not support {type(model).__name__}: '
            'model does not expose clippable coupling weights.'
        )
    return cast(ModelT, clip(min_val, max_val))


class ClipCouplings(eqx.Module):
    """Projection clipping coupling parameters to ``[min_val, max_val]``.

    Preserves structural invariants (such as zero diagonals and sparse padding
    masks) via the model's ``_clip_couplings`` capability hook.
    """

    min_val: float | None = eqx.field(static=True)
    max_val: float | None = eqx.field(static=True)

    def __init__(
        self,
        min_val: float | None = None,
        max_val: float | None = None,
    ):
        if min_val is not None:
            if isinstance(min_val, bool) or not math.isfinite(min_val):
                raise ValueError(f'min_val must be finite or None, got {min_val!r}')
            min_val = float(min_val)
        if max_val is not None:
            if isinstance(max_val, bool) or not math.isfinite(max_val):
                raise ValueError(f'max_val must be finite or None, got {max_val!r}')
            max_val = float(max_val)
        if min_val is not None and max_val is not None and min_val > max_val:
            raise ValueError(f'min_val ({min_val}) cannot exceed max_val ({max_val})')
        self.min_val = min_val
        self.max_val = max_val

    def __call__[ModelT: SpinModel](self, model: ModelT) -> ModelT:
        return _clip_couplings(model, self.min_val, self.max_val)


class NonnegativeCouplings(eqx.Module):
    """Ferromagnetic projection enforcing non-negative couplings (``>= 0``)."""

    def __call__[ModelT: SpinModel](self, model: ModelT) -> ModelT:
        return _clip_couplings(model, 0.0, None)


class NormalizeRows(eqx.Module):
    """Idempotent projection onto unit-norm nonzero rows of an asymmetric coupling matrix.

    Symmetric-coupling models are rejected because normalizing rows independently
    violates coupling symmetry. Rows with norm at most ``eps`` are left unchanged.
    """

    eps: float = eqx.field(static=True)

    def __init__(self, eps: float = 1e-12):
        if isinstance(eps, bool) or not (math.isfinite(eps) and eps >= 0.0):
            raise ValueError(f'eps must be finite and non-negative, got {eps!r}')
        self.eps = float(eps)

    def __call__[ModelT: SpinModel](self, model: ModelT) -> ModelT:
        normalize = getattr(model, '_normalize_coupling_rows', None)
        if normalize is None:
            if model.symmetric_couplings:
                raise TypeError(
                    f'NormalizeRows does not support symmetric-coupling model '
                    f'{type(model).__name__}: independent row normalization violates coupling symmetry.'
                )
            raise TypeError(f'{type(model).__name__} has no coupling matrix J')
        return cast(ModelT, normalize(self.eps))


class Compose(eqx.Module):
    """Compose projections in left-to-right application order."""

    constraints: tuple[Constraint, ...]

    def __init__(self, *constraints: Constraint):
        for constraint in constraints:
            if not callable(constraint):
                raise TypeError(
                    f'Compose elements must be callable constraints, '
                    f'got {type(constraint).__name__}'
                )
        self.constraints = tuple(constraints)

    def __call__[ModelT: SpinModel](self, model: ModelT) -> ModelT:
        for constraint in self.constraints:
            model = cast(ModelT, constraint(model))
        return model


def _contains_box_constraint(constraint: Constraint | None) -> bool:
    """Return ``True`` if ``constraint`` includes a non-smooth box projection."""
    if isinstance(constraint, (ClipCouplings, NonnegativeCouplings)):
        return True
    if isinstance(constraint, Compose):
        return any(_contains_box_constraint(c) for c in constraint.constraints)
    return False


def _apply_mask_to_gradient[ModelT: SpinModel](
    grad: ModelT, constraint: Constraint | None
) -> ModelT:
    """Zero masked-out entries of ``grad.J`` for any ``ApplyMask`` in ``constraint``."""
    if constraint is None:
        return grad
    if isinstance(constraint, ApplyMask):
        grad_J = getattr(grad, 'J', None)
        if grad_J is None or not eqx.is_inexact_array(grad_J):
            return grad
        masked = jnp.where(
            constraint.mask, grad_J, jnp.asarray(0.0, dtype=grad_J.dtype)
        )
        return cast(ModelT, eqx.tree_at(lambda g: g.J, grad, masked))
    if isinstance(constraint, Compose):
        for sub in constraint.constraints:
            grad = _apply_mask_to_gradient(grad, sub)
    return grad
