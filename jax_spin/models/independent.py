"""Independent binary-spin model and normalized noise distribution."""

from typing import Self

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.models._coloring import Coloring, pack_colors
from jax_spin.models._validation import (
    is_traced,
    resolve_float_dtype,
    validate_nonneg_finite,
    validate_positive_int,
)
from jax_spin.models.base import EnergyModel
from jax_spin.stats import _validate_binary_spins


@register_io_schema({'h': 'array'})
class Independent(EnergyModel):
    r"""Exactly normalized model with independent spins.

    .. math::
        H(s) = -h^T s,
        \qquad Z = \prod_i 2\cosh(h_i).
    """

    h: jnp.ndarray

    def __init__(self, h: jnp.ndarray):
        h = jnp.asarray(h)
        if h.ndim != 1:
            raise ValueError(f'h must be a 1D array, got shape {h.shape}')
        if not jnp.issubdtype(h.dtype, jnp.floating):
            raise ValueError(f'h must have floating dtype, got {h.dtype}')
        if h.shape[0] < 1:
            raise ValueError('h must contain at least one spin')
        self.h = h

    @classmethod
    def zeros(cls, n_spins: int, *, dtype: DTypeLike | None = None) -> Self:
        """Construct a uniform (zero-field) independent spin model."""
        n = validate_positive_int(n_spins, 'n_spins')
        resolved_dtype = resolve_float_dtype(dtype)
        return cls(h=jnp.zeros((n,), dtype=resolved_dtype))

    @classmethod
    def random(
        cls,
        n_spins: int,
        *,
        field_scale: float = 0.3,
        dtype: DTypeLike | None = None,
        key: jnp.ndarray,
    ) -> Self:
        """Construct an independent spin model with i.i.d. Gaussian fields."""
        n = validate_positive_int(n_spins, 'n_spins')
        f_scale = validate_nonneg_finite(field_scale, 'field_scale')
        resolved_dtype = resolve_float_dtype(dtype)
        h = jnp.asarray(f_scale, dtype=resolved_dtype) * jax.random.normal(
            key, (n,), dtype=resolved_dtype
        )
        return cls(h=h)

    @property
    def n_spins(self) -> int:
        return self.h.shape[0]

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        return -jnp.dot(self.h, state)

    def batch_energy(self, states: jnp.ndarray) -> jnp.ndarray:
        S = (
            states
            if jnp.issubdtype(states.dtype, jnp.floating)
            else states.astype(self.h.dtype)
        )
        return -(S @ self.h)

    def _block_coloring(self) -> Coloring:
        return pack_colors(np.zeros(self.n_spins, dtype=np.int32), 1)

    def local_field(self, state: jnp.ndarray, idx: int | jnp.ndarray) -> jnp.ndarray:
        """Return external field ``h[idx]``."""
        del state
        return self.h[idx]

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        del state
        return 2.0 * self.h[idx]

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        del state
        return 2.0 * self.h

    def sample(self, n_samples: int, *, key: jnp.ndarray) -> jnp.ndarray:
        """Draw exact iid samples, shape ``(n_samples, n_spins)``."""
        n = validate_positive_int(n_samples, 'n_samples')
        is_plus = jax.random.bernoulli(
            key, jax.nn.sigmoid(2.0 * self.h), shape=(n, self.n_spins)
        )
        return jnp.where(is_plus, jnp.int8(1), jnp.int8(-1))

    def exact_log_partition(self) -> jnp.ndarray | None:
        """Return the closed form when the model uses the independent energy."""
        model_type = type(self)
        if (
            model_type.energy is not Independent.energy
            or model_type.batch_energy is not Independent.batch_energy
        ):
            return None
        return jnp.sum(jnp.logaddexp(self.h, -self.h))

    def log_prob(self, state: jnp.ndarray) -> jnp.ndarray:
        """Return exact normalized log probability for one or more states."""
        state_arr = jnp.asarray(state)
        if state_arr.ndim < 1 or state_arr.shape[-1] != self.n_spins:
            raise ValueError(
                f'state must have shape (..., {self.n_spins}), got {state_arr.shape}'
            )
        return jnp.sum(state_arr * self.h - jnp.logaddexp(self.h, -self.h), axis=-1)

    @classmethod
    def from_data(
        cls,
        X: jnp.ndarray,
        pseudocount: float = 1.0,
        *,
        validate: bool = True,
    ) -> Self:
        """Fit independent marginals using a non-negative per-outcome pseudocount.

        ``p_i(+1) = (n_{i,+} + alpha) / (n_samples + 2 alpha)`` and
        ``h_i = 0.5 log(p_i(+1) / (1 - p_i(+1)))``.
        """
        X_arr = jnp.asarray(X)
        if X_arr.ndim != 2 or X_arr.shape[0] < 1 or X_arr.shape[1] < 1:
            raise ValueError(f'X must be a non-empty 2D array, got shape {X_arr.shape}')
        if validate:
            _validate_binary_spins(X_arr, eps=1e-6, name='X')
        alpha = validate_nonneg_finite(pseudocount, 'pseudocount')
        n_plus = jnp.sum(X_arr > 0, axis=0)
        p_plus = (n_plus + alpha) / (X_arr.shape[0] + 2.0 * alpha)
        if not is_traced(p_plus) and not bool(jnp.all((p_plus > 0.0) & (p_plus < 1.0))):
            raise ValueError(
                f'Empirical magnetization reached ±1 with pseudocount={pseudocount!r}, '
                'producing infinite fields. Increase pseudocount to smooth saturated spins.'
            )
        h = 0.5 * (jnp.log(p_plus) - jnp.log1p(-p_plus))
        return cls(h)

    def __repr__(self) -> str:
        if not hasattr(self.h, 'shape'):
            return super().__repr__()
        return f'Independent(n_spins={self.n_spins}, h_shape={self.h.shape})'
