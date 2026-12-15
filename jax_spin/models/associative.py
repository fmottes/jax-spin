"""Binary Dense Associative Memory / Modern Hopfield energy-based model."""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import copy
from typing import Self, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from jax_spin._io_registry import register_io_schema
from jax_spin.models._validation import (
    _is_bool_like,
    resolve_float_dtype,
    resolve_scalar_or_array,
    validate_nonneg_finite,
    validate_pos_finite,
    validate_positive_int,
)
from jax_spin.models.base import EnergyModel


class Interaction(eqx.Module, ABC):
    """Abstract base class for pattern-overlap interactions in :class:`DenseAssociativeMemory`.

    Subclasses map a pattern-overlap vector ``overlaps`` of shape ``(P,)``
    (or batched ``(..., P)``) to a scalar (or ``(...,)``) interaction energy
    contribution :math:`\\Phi(\\Xi s)`.
    """

    @abstractmethod
    def __call__(self, overlaps: jnp.ndarray) -> jnp.ndarray:
        """Evaluate the interaction energy term :math:`\\Phi(q)` on overlaps ``q``."""


@register_io_schema({'power': 'float', 'rectified': 'bool', 'scale': 'optional_float'})
class PolynomialInteraction(Interaction):
    r"""Krotov-Hopfield polynomial (or rectified polynomial) overlap interaction.

    .. math::
        \Phi(q) = \frac{1}{p \, \alpha} \sum_{\mu=1}^P f(\alpha \, q_\mu)^p,

    where :math:`f(x) = \max(x, 0)` when ``rectified=True`` and :math:`f(x) = x`
    when ``rectified=False``. When ``scale=None`` (default),
    :class:`DenseAssociativeMemory` sets :math:`\alpha = 1 / N`, so each pattern
    with an order-:math:`N` overlap contributes an order-:math:`N` energy.
    A standalone interaction with ``scale=None`` uses :math:`\alpha = 1`.
    With binary patterns and zero fields, ``power=2, rectified=False`` matches
    :class:`~jax_spin.inference.Hebb` up to an additive constant.
    """

    power: float = eqx.field(static=True)
    rectified: bool = eqx.field(static=True)
    scale: float | None = eqx.field(static=True)

    def __init__(
        self,
        power: float = 3,
        rectified: bool = True,
        scale: float | None = None,
    ):
        if not isinstance(rectified, bool):
            raise TypeError(f'rectified must be a bool, got {type(rectified).__name__}')
        if _is_bool_like(power) or not (math.isfinite(power) and power >= 1.0):
            raise ValueError(f'power must be a finite real number >= 1, got {power!r}')
        power_f = float(power)
        if not rectified and not power_f.is_integer():
            raise ValueError(
                f'PolynomialInteraction with rectified=False requires an integer '
                f'power >= 1, got {power!r}'
            )
        resolved_scale = None if scale is None else validate_pos_finite(scale, 'scale')
        self.power = power_f
        self.rectified = rectified
        self.scale = resolved_scale

    def _terms(self, overlaps: jnp.ndarray, alpha: float) -> jnp.ndarray:
        scaled = alpha * overlaps
        exponent: int | float = (
            int(self.power) if self.power.is_integer() else self.power
        )
        if self.rectified:
            # A positive base keeps higher derivatives finite at the rectification
            # boundary. Comparing with <= also lets NaNs propagate.
            inactive = scaled <= 0
            safe_base = jnp.where(inactive, 1.0, scaled)
            return jnp.where(inactive, 0.0, safe_base**exponent)
        return scaled**exponent

    def __call__(self, overlaps: jnp.ndarray) -> jnp.ndarray:
        overlaps = jnp.asarray(overlaps)
        overlaps = overlaps.astype(jnp.result_type(overlaps.dtype, jnp.float32))
        alpha = 1.0 if self.scale is None else self.scale
        return jnp.sum(self._terms(overlaps, alpha), axis=-1) / (self.power * alpha)

    def _difference(self, q_plus: jnp.ndarray, q_minus: jnp.ndarray) -> jnp.ndarray:
        alpha = 1.0 if self.scale is None else self.scale
        if self.power == 2 and not self.rectified:
            # Keep binary overlap products integral until after cancellation.
            delta = (q_plus - q_minus) * (q_plus + q_minus)
            return (0.5 * alpha) * jnp.sum(delta, axis=-1)
        # Subtract before reducing so unchanged terms cancel before rounding.
        terms = self._terms(q_plus, alpha) - self._terms(q_minus, alpha)
        return jnp.sum(terms, axis=-1) / (self.power * alpha)

    def __repr__(self) -> str:
        power_str = int(self.power) if self.power.is_integer() else self.power
        return (
            f'PolynomialInteraction(power={power_str}, '
            f'rectified={self.rectified}, scale={self.scale!r})'
        )


@register_io_schema({'sharpness': 'float'})
class LogSumExpInteraction(Interaction):
    r"""Log-sum-exp overlap interaction from the modern Hopfield energy.

    .. math::
        \Phi(q) = \frac{1}{\gamma} \log \sum_{\mu=1}^P \exp(\gamma \, q_\mu),

    where ``sharpness`` :math:`\gamma > 0` controls the inverse softmax scale
    over pattern overlaps :math:`q_\mu = \xi^\mu \cdot s`.
    """

    sharpness: float = eqx.field(static=True)

    def __init__(self, sharpness: float = 1.0):
        self.sharpness = validate_pos_finite(sharpness, 'sharpness')

    def __call__(self, overlaps: jnp.ndarray) -> jnp.ndarray:
        overlaps = jnp.asarray(overlaps)
        overlaps = overlaps.astype(jnp.result_type(overlaps.dtype, jnp.float32))
        if overlaps.shape[-1] == 1:
            return overlaps[..., 0]

        gamma = self.sharpness
        if gamma <= 1.0:
            return jax.scipy.special.logsumexp(gamma * overlaps, axis=-1) / gamma

        peak = jnp.max(overlaps, axis=-1, keepdims=True, initial=-jnp.inf)
        if gamma > float(jnp.finfo(overlaps.dtype).max):
            return peak[..., 0]
        # Shift before scaling so large positive logits stay representable.
        shift = jnp.where(jnp.isfinite(peak), peak, 0.0)
        return shift[..., 0] + (
            jax.scipy.special.logsumexp(gamma * (overlaps - shift), axis=-1) / gamma
        )

    def __repr__(self) -> str:
        return f'LogSumExpInteraction(sharpness={self.sharpness!r})'

    def _difference(self, q_plus: jnp.ndarray, q_minus: jnp.ndarray) -> jnp.ndarray:
        if q_plus.shape[-1] == 1:
            return q_plus[..., 0] - q_minus[..., 0]
        peak_plus = jnp.max(q_plus, axis=-1, keepdims=True)
        peak_minus = jnp.max(q_minus, axis=-1, keepdims=True)
        gamma = self.sharpness
        if gamma > float(jnp.finfo(q_plus.dtype).max):
            return peak_plus[..., 0] - peak_minus[..., 0]
        # Cancel the peaks and the log terms separately. Factoring out 1/gamma
        # also keeps a common log term from rounding away a small energy gap.
        log_plus = jax.scipy.special.logsumexp(gamma * (q_plus - peak_plus), axis=-1)
        log_minus = jax.scipy.special.logsumexp(gamma * (q_minus - peak_minus), axis=-1)
        return (peak_plus[..., 0] - peak_minus[..., 0]) + (log_plus - log_minus) / gamma


def _resolve_patterns_and_field(
    patterns: jnp.ndarray,
    h: jnp.ndarray | float | None,
    *,
    dtype: DTypeLike | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    patterns_arr = jnp.asarray(patterns)
    if patterns_arr.ndim != 2 or patterns_arr.shape[0] < 1 or patterns_arr.shape[1] < 1:
        raise ValueError(
            f'patterns must be a non-empty 2D array of shape (P, N), '
            f'got shape {patterns_arr.shape}'
        )
    if jnp.issubdtype(patterns_arr.dtype, jnp.bool_) or jnp.issubdtype(
        patterns_arr.dtype, jnp.complexfloating
    ):
        raise ValueError(
            f'patterns must have a real numeric dtype, got {patterns_arr.dtype}'
        )

    n_spins = int(patterns_arr.shape[1])
    if dtype is not None:
        target_dtype = resolve_float_dtype(dtype)
        patterns_f = patterns_arr.astype(target_dtype)
        h_arr = resolve_scalar_or_array(h, (n_spins,), target_dtype, name='h').astype(
            target_dtype
        )
        return patterns_f, h_arr

    if jnp.issubdtype(patterns_arr.dtype, jnp.floating):
        default_dtype = patterns_arr.dtype
        patterns_f = patterns_arr
    else:
        default_dtype = resolve_float_dtype(None)
        if h is not None and not isinstance(h, (int, float)):
            h_probe = jnp.asarray(h)
            if jnp.issubdtype(h_probe.dtype, jnp.floating):
                default_dtype = h_probe.dtype
        patterns_f = patterns_arr.astype(default_dtype)

    h_arr = resolve_scalar_or_array(h, (n_spins,), default_dtype, name='h')
    return patterns_f, h_arr


@register_io_schema({'patterns': 'array', 'h': 'array', 'interaction': 'callable_node'})
class DenseAssociativeMemory(EnergyModel):
    r"""Binary Dense Associative Memory (Modern Hopfield) energy-based model.

    .. math::
        H(s) = -\Phi(\Xi s) - h^T s,

    where :math:`\Xi \in \mathbb{R}^{P \times N}` stores ``P`` memory patterns
    over ``N`` binary spins, :math:`h \in \mathbb{R}^N` are external fields,
    and :math:`\Phi = \text{interaction}` maps the overlap vector
    :math:`q = \Xi s \in \mathbb{R}^P` to a scalar interaction term.

    Implements incremental overlap caching (:math:`O(P)` per single-site Gibbs
    or Metropolis update) and vectorized :math:`O(P N)` full-site conditionals.
    Built-in interactions (:class:`PolynomialInteraction`,
    :class:`LogSumExpInteraction`) support zero-template
    :func:`jax_spin.save` / :func:`jax_spin.load`; custom callables and Equinox
    modules are reloaded via ``jax_spin.load(path, like=...)``.
    """

    patterns: jnp.ndarray
    h: jnp.ndarray
    interaction: Callable[[jnp.ndarray], jnp.ndarray]

    def __init__(
        self,
        patterns: jnp.ndarray,
        h: jnp.ndarray | float | None = None,
        interaction: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    ):
        self.patterns, self.h = _resolve_patterns_and_field(patterns, h)
        resolved = LogSumExpInteraction() if interaction is None else interaction
        if not callable(resolved):
            raise TypeError(
                f'interaction must be callable or None, got {type(resolved).__name__}'
            )
        if isinstance(resolved, PolynomialInteraction) and resolved.scale is None:
            # Bind the static field without rerunning a subclass constructor.
            resolved = copy(resolved)
            object.__setattr__(resolved, 'scale', 1.0 / self.n_spins)
        self.interaction = resolved

    @classmethod
    def polynomial(
        cls,
        patterns: jnp.ndarray,
        *,
        power: float = 3,
        rectified: bool = True,
        scale: float | None = None,
        h: jnp.ndarray | float | None = None,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct a Krotov-Hopfield polynomial Dense Associative Memory."""
        patterns_f, h_arr = _resolve_patterns_and_field(patterns, h, dtype=dtype)
        return cls(
            patterns=patterns_f,
            h=h_arr,
            interaction=PolynomialInteraction(
                power=power, rectified=rectified, scale=scale
            ),
        )

    @classmethod
    def logsumexp(
        cls,
        patterns: jnp.ndarray,
        *,
        sharpness: float = 1.0,
        h: jnp.ndarray | float | None = None,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct a Ramsauer / Demircigil log-sum-exp Modern Hopfield network."""
        patterns_f, h_arr = _resolve_patterns_and_field(patterns, h, dtype=dtype)
        return cls(
            patterns=patterns_f,
            h=h_arr,
            interaction=LogSumExpInteraction(sharpness=sharpness),
        )

    @classmethod
    def zeros(
        cls,
        n_spins: int,
        n_patterns: int,
        interaction: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
        *,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Construct a zero-initialized :class:`DenseAssociativeMemory`."""
        n = validate_positive_int(n_spins, 'n_spins')
        p = validate_positive_int(n_patterns, 'n_patterns')
        resolved_dtype = resolve_float_dtype(dtype)
        return cls(
            patterns=jnp.zeros((p, n), dtype=resolved_dtype),
            h=jnp.zeros((n,), dtype=resolved_dtype),
            interaction=interaction,
        )

    @classmethod
    def random(
        cls,
        n_spins: int,
        n_patterns: int,
        interaction: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
        *,
        pattern_scale: float = 1.0,
        field_scale: float = 0.3,
        dtype: DTypeLike | None = None,
        key: jnp.ndarray,
    ) -> Self:
        """Construct a randomly initialized :class:`DenseAssociativeMemory` for training.

        Memory prototypes are drawn i.i.d. from ``Normal(0, pattern_scale**2)``
        (default ``1.0``, matching unit-magnitude spin overlap scaling) and
        fields from ``Normal(0, field_scale**2)``.
        """
        n = validate_positive_int(n_spins, 'n_spins')
        p = validate_positive_int(n_patterns, 'n_patterns')
        p_scale = validate_nonneg_finite(pattern_scale, 'pattern_scale')
        f_scale = validate_nonneg_finite(field_scale, 'field_scale')
        resolved_dtype = resolve_float_dtype(dtype)
        key_p, key_h = jax.random.split(key)
        patterns = jnp.asarray(p_scale, dtype=resolved_dtype) * jax.random.normal(
            key_p, (p, n), dtype=resolved_dtype
        )
        h = jnp.asarray(f_scale, dtype=resolved_dtype) * jax.random.normal(
            key_h, (n,), dtype=resolved_dtype
        )
        return cls(patterns=patterns, h=h, interaction=interaction)

    @property
    def n_spins(self) -> int:
        return int(self.h.shape[0])

    @property
    def n_patterns(self) -> int:
        return int(self.patterns.shape[0])

    def overlaps(self, state: jnp.ndarray) -> jnp.ndarray:
        """Compute pattern overlaps ``Xi @ s`` for 1D ``(N,)`` or batched ``(..., N)`` states."""
        return self._working_state(state) @ self.patterns.T

    def _working_state(self, state: jnp.ndarray) -> jnp.ndarray:
        state = jnp.asarray(state)
        return state.astype(
            jnp.result_type(state.dtype, self.patterns.dtype, jnp.float32)
        )

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        state_f = self._working_state(state)
        q = state_f @ self.patterns.T
        return -self.interaction(q) - state_f @ self.h

    def batch_energy(self, states: jnp.ndarray) -> jnp.ndarray:
        states_f = self._working_state(states)
        overlaps = states_f @ self.patterns.T
        values = eqx.filter_vmap(self.interaction)(
            overlaps.reshape(-1, self.n_patterns)
        )
        return cast(
            jnp.ndarray, -values.reshape(overlaps.shape[:-1]) - states_f @ self.h
        )

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        state = jnp.asarray(state)
        return self.conditional_logit_cached(state, self.overlaps(state), idx)

    def init_sampler_cache(self, state: jnp.ndarray) -> jnp.ndarray:
        """Precompute the pattern-overlap vector ``q = Xi @ s`` for a sweep."""
        return self.overlaps(state)

    def conditional_logit_cached(
        self,
        state: jnp.ndarray,
        cache: jnp.ndarray,
        idx: int | jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute ``conditional_logit(state, idx)`` in ``O(P)`` using cached overlaps."""
        col = self.patterns[:, idx].astype(cache.dtype)
        s_i = jnp.asarray(state[idx], dtype=cache.dtype)
        q_plus = cache + (1.0 - s_i) * col
        q_minus = cache - (1.0 + s_i) * col
        interaction = self.interaction
        if (
            isinstance(interaction, PolynomialInteraction)
            and type(interaction).__call__ is PolynomialInteraction.__call__
        ) or (
            isinstance(interaction, LogSumExpInteraction)
            and type(interaction).__call__ is LogSumExpInteraction.__call__
        ):
            interaction_diff = interaction._difference(q_plus, q_minus)
        else:
            interaction_diff = interaction(q_plus) - interaction(q_minus)
        field = self.h[idx].astype(jnp.result_type(cache.dtype, self.h.dtype))
        return interaction_diff + 2.0 * field

    def update_sampler_cache(
        self,
        cache: jnp.ndarray,
        idx: int | jnp.ndarray,
        delta_spin: jnp.ndarray,
    ) -> jnp.ndarray:
        """Update cached overlaps ``q = Xi @ s`` in ``O(P)`` after spin ``idx`` changes."""
        col = self.patterns[:, idx].astype(cache.dtype)
        return cache + jnp.asarray(delta_spin, dtype=cache.dtype) * col

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        state = jnp.asarray(state)
        return cast(
            jnp.ndarray,
            jax.vmap(self.conditional_logit_cached, in_axes=(None, None, 0))(
                state, self.overlaps(state), jnp.arange(self.n_spins)
            ),
        )

    def __repr__(self) -> str:
        if not (hasattr(self.patterns, 'shape') and hasattr(self.h, 'shape')):
            return super().__repr__()
        inter_name = (
            repr(self.interaction)
            if isinstance(self.interaction, Interaction)
            else type(self.interaction).__name__
        )
        return (
            f'DenseAssociativeMemory(n_spins={self.n_spins}, '
            f'n_patterns={self.n_patterns}, interaction={inter_name})'
        )


ModernHopfield = DenseAssociativeMemory
