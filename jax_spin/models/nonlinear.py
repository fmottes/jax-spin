"""Nonlinear local-field Ising energy-based model."""

from collections.abc import Callable
from typing import Any, Self, cast

import equinox as eqx
import jax.numpy as jnp
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.models._dense import (
    apply_dense_mask,
    clip_dense_couplings,
    normalize_dense_rows,
    random_dense_params,
    validate_dense_params,
    zeros_dense_params,
)
from jax_spin.models.base import EnergyModel
from jax_spin.models.potentials import PerSitePotential


@register_io_schema({'J': 'array', 'h': 'array', 'potential': 'callable_node'})
class NonlinearIsing(EnergyModel):
    r"""Binary EBM with a nonlinear potential applied to each local field.

    .. math::
        H(s) = -\sum_i [s_i V((Js)_i) + h_i s_i].

    ``J`` may be asymmetric but must have zero diagonal. Its columns encode
    which factor fields are affected by a proposed spin update.

    Built-in potentials (:class:`IdentityPotential`,
    :class:`PiecewiseLinearPotential`, :class:`PerSitePotential`) support
    zero-template :func:`jax_spin.save` / :func:`jax_spin.load`. Arbitrary
    callable or Equinox module potentials can be saved with
    :func:`jax_spin.save` and reloaded via ``jax_spin.load(path, like=...)``.
    """

    J: jnp.ndarray
    h: jnp.ndarray
    potential: Callable[[jnp.ndarray], jnp.ndarray]

    def __init__(
        self,
        J: jnp.ndarray,
        h: jnp.ndarray,
        potential: Callable[[jnp.ndarray], jnp.ndarray],
    ):
        self.J, self.h = validate_dense_params(J, h, symmetric=False, zero_diag=True)
        if (
            isinstance(potential, PerSitePotential)
            and potential.n_spins != self.h.shape[0]
        ):
            raise ValueError(
                f'PerSitePotential has {potential.n_spins} spins, '
                f'expected {self.h.shape[0]} to match J/h'
            )
        self.potential = potential

    @classmethod
    def zeros(
        cls,
        n_spins: int,
        potential: Callable[[jnp.ndarray], jnp.ndarray],
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct a zero-initialized :class:`NonlinearIsing` with ``n_spins`` spins."""
        J, h = zeros_dense_params(n_spins, dtype=dtype)
        return cls(J=J, h=h, potential=potential)

    @classmethod
    def random(
        cls,
        n_spins: int,
        potential: Callable[[jnp.ndarray], jnp.ndarray],
        *,
        coupling_scale: float | None = None,
        field_scale: float = 0.3,
        dtype: DTypeLike | None = None,
        key: jnp.ndarray,
    ) -> Self:
        """Construct a random zero-diagonal :class:`NonlinearIsing` model."""
        J, h = random_dense_params(
            n_spins,
            coupling_scale=coupling_scale,
            field_scale=field_scale,
            symmetric=False,
            zero_diag=True,
            dtype=dtype,
            key=key,
        )
        return cls(J=J, h=h, potential=potential)

    @property
    def n_spins(self) -> int:
        return self.h.shape[0]

    def project_invariants(self) -> Self:
        J = self.J.at[jnp.diag_indices_from(self.J)].set(0)
        return cast(Self, eqx.tree_at(lambda m: m.J, self, J))

    def project_gradient(self, grad: Self) -> Self:
        if grad.J is None:
            return grad
        J_grad = grad.J.at[jnp.diag_indices_from(grad.J)].set(0)
        return cast(Self, eqx.tree_at(lambda m: m.J, grad, J_grad))

    def _apply_coupling_mask(
        self,
        mask: jnp.ndarray,
        *,
        is_symmetric: bool | None = None,
    ) -> Self:
        return apply_dense_mask(self, mask, symmetric=False, is_symmetric=is_symmetric)

    def _clip_couplings(
        self,
        min_val: float | None,
        max_val: float | None,
    ) -> Self:
        return clip_dense_couplings(self, min_val, max_val, zero_diag=True)

    def _normalize_coupling_rows(self, eps: float) -> Self:
        return normalize_dense_rows(self, eps)

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        fields = self.J @ state
        return -jnp.sum(state * self.potential(fields) + self.h * state)

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        fields = self.J @ state
        column = self.J[:, idx]
        plus_fields = fields + (1 - state[idx]) * column
        minus_fields = fields - (1 + state[idx]) * column
        v_plus = self.potential(plus_fields)
        v_minus = self.potential(minus_fields)
        back_action = jnp.sum(state * (v_plus - v_minus))
        # Since diag(J) == 0, plus_fields[idx] == minus_fields[idx] == fields[idx].
        return 2.0 * (v_plus[idx] + self.h[idx]) + back_action

    def init_sampler_cache(self, state: jnp.ndarray) -> jnp.ndarray:
        """Precompute the local-field vector ``fields = J @ state`` for a sweep."""
        return self.J @ state

    def conditional_logit_cached(
        self,
        state: jnp.ndarray,
        cache: Any,
        idx: int | jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute ``conditional_logit(state, idx)`` in ``O(N)`` using cached ``J @ state``."""
        column = self.J[:, idx]
        plus_fields = cache + (1 - state[idx]) * column
        minus_fields = cache - (1 + state[idx]) * column
        v_plus = self.potential(plus_fields)
        v_minus = self.potential(minus_fields)
        back_action = jnp.sum(state * (v_plus - v_minus))
        return 2.0 * (v_plus[idx] + self.h[idx]) + back_action

    def update_sampler_cache(
        self,
        cache: Any,
        idx: int | jnp.ndarray,
        delta_spin: jnp.ndarray,
    ) -> jnp.ndarray:
        """Update ``fields = J @ state`` in ``O(N)`` after spin ``idx`` changes by ``delta_spin``."""
        return cast(
            jnp.ndarray,
            cache + jnp.asarray(delta_spin, dtype=cache.dtype) * self.J[:, idx],
        )

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        fields = self.J @ state
        plus_fields = fields[:, None] + self.J * (1 - state)[None, :]
        minus_fields = fields[:, None] - self.J * (1 + state)[None, :]
        back_action = jnp.sum(
            state[:, None]
            * (self.potential(plus_fields) - self.potential(minus_fields)),
            axis=0,
        )
        return 2.0 * (self.potential(fields) + self.h) + back_action

    def __repr__(self) -> str:
        if not (hasattr(self.J, 'shape') and hasattr(self.h, 'shape')):
            return super().__repr__()
        pot_name = type(self.potential).__name__
        return (
            f'NonlinearIsing(n_spins={self.n_spins}, '
            f'J_shape={self.J.shape}, h_shape={self.h.shape}, potential={pot_name})'
        )
