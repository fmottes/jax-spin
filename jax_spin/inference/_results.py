"""Uniform result types returned by all inference estimators."""

from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp

HistoryMetric = Literal[
    'penalized_nlpl',
    'penalized_site_nlpl',
    'penalized_nll',
    'penalized_transition_nll',
    'penalized_nce_loss',
    'penalized_gradient_norm_sq',
]


@dataclass(frozen=True, eq=False)
class FitResult[ModelT]:
    """Uniform result returned by every inference estimator in ``jax_spin``.

    Attributes:
        model: Inferred spin model.
        history: 1D array of tracked scalar values per optimization step, or
            ``None`` for closed-form / analytic estimators.
        metric: Quantity tracked by the solver. For decoupled pseudolikelihood,
            the trace describes the asymmetric site regressions before symmetrization.
        final_data_loss: Unregularized full-data loss on the fitted model, when
            available. For NCE, this is mean NLL using the learned normalizer.
        converged: ``True`` / ``False`` when a convergence tolerance was checked,
            or ``None`` when no stopping criterion was enabled (or closed-form).
        diagnostics: Optional estimator-specific summary diagnostics (for example,
            ``{"n_resamples": ..., "final_ess": ...}`` for SNIS-MLE).
    """

    model: ModelT
    history: jnp.ndarray | None = None
    metric: HistoryMetric | None = None
    converged: bool | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    final_data_loss: jnp.ndarray | None = field(default=None, kw_only=True)

    @property
    def n_steps(self) -> int:
        """Number of optimization steps completed (0 for closed-form methods)."""
        return 0 if self.history is None else int(self.history.shape[0])

    def _repr_extra_parts(self) -> list[str]:
        return []

    def __repr__(self) -> str:
        parts = [f'model={self.model!r}']
        if self.history is not None:
            parts.append(f'n_steps={self.n_steps}')
            if self.n_steps > 0:
                if isinstance(self.history, jax.core.Tracer):
                    final_str = '<traced>'
                else:
                    final_str = f'{float(self.history[-1]):.4g}'
                label = self.metric if self.metric is not None else 'final'
                parts.append(f'{label}={final_str}')
        parts.extend(self._repr_extra_parts())
        if self.converged is not None:
            parts.append(f'converged={self.converged}')
        if self.diagnostics:
            parts.append(f'diagnostics={self.diagnostics!r}')
        return f'{type(self).__name__}({", ".join(parts)})'


@dataclass(frozen=True, repr=False, eq=False)
class NCEResult[ModelT](FitResult[ModelT]):
    """Result returned by :class:`~jax_spin.inference.NCE`.

    Extends :class:`FitResult` with the jointly learned log-partition estimate
    ``log_z``, which satisfies the ``HasLogZ`` protocol so an ``NCEResult`` can
    be passed directly to :func:`jax_spin.estimation.nll`.
    """

    log_z: jnp.ndarray = field(kw_only=True)

    def _repr_extra_parts(self) -> list[str]:
        lz_str = (
            '<traced>'
            if isinstance(self.log_z, jax.core.Tracer)
            else f'{float(self.log_z):.4g}'
        )
        return [f'log_z={lz_str}']
