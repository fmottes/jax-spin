"""Low-rank plus optional sparse residual pairwise Ising model."""

import math
from typing import Any, ClassVar, Self, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.models._validation import (
    resolve_float_dtype,
    validate_nonneg_finite,
    validate_nonneg_int,
    validate_positive_int,
)
from jax_spin.models.base import EnergyModel
from jax_spin.models.ising import Ising
from jax_spin.models.sparse import SparseCouplings


@register_io_schema(
    {'U': 'array', 'd': 'array', 'h': 'array', 'sparse': 'optional_node'}
)
class LowRankSparseIsing(EnergyModel):
    r"""Pairwise Ising model with low-rank plus optional sparse residual couplings.

    .. math::
        J_{ij} = \begin{cases}
            \sum_{r=1}^R d_r U_{ir} U_{jr} + J^{\text{sparse}}_{ij}, & i \neq j, \\
            0, & i = j,
        \end{cases}

    and :math:`H(s) = -\frac{1}{2} s^T J s - h^T s`.

    Signed mode eigenvalues ``d`` support both ferromagnetic (:math:`d_r > 0`) and
    antiferromagnetic (:math:`d_r < 0`) low-rank interactions. The zero diagonal
    is subtracted analytically without ever materializing an ``(N, N)`` matrix,
    giving :math:`O(N R + N k)` ``energy`` / ``conditional_logits`` and
    :math:`O(N R + k)` ``conditional_logit`` (and :math:`O(R + k)` cached updates).
    """

    U: jnp.ndarray
    d: jnp.ndarray
    h: jnp.ndarray
    sparse: SparseCouplings | None
    symmetric_couplings: ClassVar[bool] = True

    def __init__(
        self,
        U: jnp.ndarray,
        d: jnp.ndarray,
        h: jnp.ndarray,
        sparse: SparseCouplings | None = None,
    ):
        U = jnp.asarray(U)
        d = jnp.asarray(d)
        h = jnp.asarray(h)
        if U.ndim != 2:
            raise ValueError(
                f'U must be a 2D array of shape (N, R), got shape {U.shape}'
            )
        if not jnp.issubdtype(U.dtype, jnp.floating):
            raise ValueError(f'U must have floating dtype, got {U.dtype}')
        if d.ndim != 1:
            raise ValueError(f'd must be a 1D array of shape (R,), got shape {d.shape}')
        if not jnp.issubdtype(d.dtype, jnp.floating):
            raise ValueError(f'd must have floating dtype, got {d.dtype}')
        if h.ndim != 1:
            raise ValueError(f'h must be a 1D array of shape (N,), got shape {h.shape}')
        if not jnp.issubdtype(h.dtype, jnp.floating):
            raise ValueError(f'h must have floating dtype, got {h.dtype}')
        if U.shape[0] < 1:
            raise ValueError(f'n_spins must be positive, got {U.shape[0]}')
        if U.shape[0] != h.shape[0]:
            raise ValueError(
                f'U and h dimensions incompatible: U has {U.shape[0]} rows, h has length {h.shape[0]}'
            )
        if U.shape[1] != d.shape[0]:
            raise ValueError(
                f'U and d dimensions incompatible: U has rank {U.shape[1]}, d has length {d.shape[0]}'
            )
        if sparse is not None:
            if not isinstance(sparse, SparseCouplings):
                raise TypeError(
                    f'sparse must be a SparseCouplings instance or None, got {type(sparse).__name__}'
                )
            if sparse.n_spins != h.shape[0]:
                raise ValueError(
                    f'sparse has {sparse.n_spins} spins, expected {h.shape[0]} to match h'
                )
        self.U = U
        self.d = d
        self.h = h
        self.sparse = sparse

    @classmethod
    def zeros(
        cls,
        n_spins: int,
        rank: int,
        *,
        sparse: SparseCouplings | None = None,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct a zero-initialized low-rank (+ optional sparse) Ising model."""
        n = validate_positive_int(n_spins, 'n_spins')
        r = validate_nonneg_int(rank, 'rank')
        resolved_dtype = resolve_float_dtype(dtype)
        return cls(
            U=jnp.zeros((n, r), dtype=resolved_dtype),
            d=jnp.zeros((r,), dtype=resolved_dtype),
            h=jnp.zeros((n,), dtype=resolved_dtype),
            sparse=sparse,
        )

    @classmethod
    def random(
        cls,
        n_spins: int,
        rank: int,
        *,
        coupling_scale: float | None = None,
        field_scale: float = 0.3,
        sparse: SparseCouplings | None = None,
        dtype: DTypeLike | None = None,
        key: jnp.ndarray,
    ) -> Self:
        """Construct a random low-rank (+ optional sparse) Ising model.

        Mode loadings ``U`` are drawn i.i.d. from ``Normal(0, 1 / n_spins)`` so
        each mode vector has unit expected squared norm, signed eigenvalues ``d``
        from ``Normal(0, coupling_scale**2)`` (default ``1 / sqrt(max(rank, 1))``),
        and fields ``h`` from ``Normal(0, field_scale**2)``.
        """
        n = validate_positive_int(n_spins, 'n_spins')
        r = validate_nonneg_int(rank, 'rank')
        resolved_scale = (
            1.0 / math.sqrt(max(r, 1))
            if coupling_scale is None
            else validate_nonneg_finite(coupling_scale, 'coupling_scale')
        )
        f_scale = validate_nonneg_finite(field_scale, 'field_scale')
        resolved_dtype = resolve_float_dtype(dtype)
        key_U, key_d, key_h = jax.random.split(key, 3)
        u_std = jnp.asarray(1.0 / math.sqrt(n), dtype=resolved_dtype)
        U = u_std * jax.random.normal(key_U, (n, r), dtype=resolved_dtype)
        d = jnp.asarray(resolved_scale, dtype=resolved_dtype) * jax.random.normal(
            key_d, (r,), dtype=resolved_dtype
        )
        h = jnp.asarray(f_scale, dtype=resolved_dtype) * jax.random.normal(
            key_h, (n,), dtype=resolved_dtype
        )
        return cls(U=U, d=d, h=h, sparse=sparse)

    @property
    def n_spins(self) -> int:
        return int(self.h.shape[0])

    @property
    def rank(self) -> int:
        return int(self.U.shape[1])

    def symmetrize(self) -> Self:
        """Enforce undirected symmetry on the optional sparse residual couplings."""
        if self.sparse is None:
            return self
        return cast(
            Self,
            eqx.tree_at(lambda m: m.sparse, self, self.sparse.symmetrize()),
        )

    def project_invariants(self) -> Self:
        return self.symmetrize()

    def project_gradient(self, grad: Self) -> Self:
        if self.sparse is None or grad.sparse is None:
            return grad
        new_sparse = self.sparse.project_gradient(grad.sparse)
        return cast(Self, eqx.tree_at(lambda m: m.sparse, grad, new_sparse))

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        q = state @ self.U
        diag = (self.U**2) @ self.d
        interact = jnp.sum(self.d * (q**2)) - jnp.dot(diag, state**2)
        if self.sparse is not None:
            interact = interact + self.sparse.quadratic_form(state)
        return -0.5 * interact - jnp.dot(self.h, state)

    def batch_energy(self, states: jnp.ndarray) -> jnp.ndarray:
        S = (
            states
            if jnp.issubdtype(states.dtype, jnp.floating)
            else states.astype(self.U.dtype)
        )
        Q = S @ self.U
        diag = (self.U**2) @ self.d
        interact = jnp.sum(self.d[None, :] * (Q**2), axis=-1) - (S**2) @ diag
        if self.sparse is not None:
            interact = interact + self.sparse.batch_quadratic_form(S)
        return -0.5 * interact - S @ self.h

    def local_field(self, state: jnp.ndarray, idx: int | jnp.ndarray) -> jnp.ndarray:
        """Compute ``h_idx + sum_{j != idx} J_{idx, j} s_j`` in ``O(N R + k)`` time."""
        q = state @ self.U
        u_i = self.U[idx]
        lr_field = jnp.sum(u_i * self.d * (q - u_i * state[idx]))
        field = self.h[idx] + lr_field
        if self.sparse is not None:
            field = field + self.sparse.site_field(state, idx)
        return field

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        return 2.0 * self.local_field(state, idx)

    def init_sampler_cache(self, state: jnp.ndarray) -> jnp.ndarray:
        """Precompute the low-rank mode projection ``q = state @ U`` for a sweep."""
        return state @ self.U

    def conditional_logit_cached(
        self,
        state: jnp.ndarray,
        cache: Any,
        idx: int | jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute ``conditional_logit(state, idx)`` in ``O(R + k)`` using cached ``q``."""
        u_i = self.U[idx]
        lr_field = jnp.sum(u_i * self.d * (cache - u_i * state[idx]))
        field = self.h[idx] + lr_field
        if self.sparse is not None:
            field = field + self.sparse.site_field(state, idx)
        return 2.0 * field

    def update_sampler_cache(
        self,
        cache: Any,
        idx: int | jnp.ndarray,
        delta_spin: jnp.ndarray,
    ) -> jnp.ndarray:
        """Update ``q = state @ U`` in ``O(R)`` after spin ``idx`` changes by ``delta_spin``."""
        return cast(
            jnp.ndarray,
            cache + jnp.asarray(delta_spin, dtype=cache.dtype) * self.U[idx],
        )

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        q = state @ self.U
        diag = (self.U**2) @ self.d
        fields = self.h + self.U @ (self.d * q) - diag * state
        if self.sparse is not None:
            fields = fields + self.sparse.matvec(state)
        return 2.0 * fields

    def to_dense(self) -> Ising:
        """Materialize the equivalent dense :class:`~jax_spin.models.Ising`."""
        J = (self.U * self.d[None, :]) @ self.U.T
        J = 0.5 * (J + J.T)
        J = J.at[jnp.diag_indices_from(J)].set(0)
        if self.sparse is not None:
            J = J + self.sparse.to_dense()
        return Ising(J=J, h=self.h)

    def __repr__(self) -> str:
        if not (
            hasattr(self.U, 'shape')
            and hasattr(self.d, 'shape')
            and hasattr(self.h, 'shape')
        ):
            return super().__repr__()
        has_sparse = self.sparse is not None
        return (
            f'LowRankSparseIsing(n_spins={self.n_spins}, rank={self.rank}, '
            f'has_sparse={has_sparse})'
        )
