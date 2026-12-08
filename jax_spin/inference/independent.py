"""Exact maximum likelihood inference for independent (non-interacting) spin models."""

import math
from dataclasses import dataclass

import jax.numpy as jnp

from jax_spin.inference._results import FitResult
from jax_spin.models import Independent


@dataclass(frozen=True)
class IndependentMLE:
    """Closed-form maximum likelihood estimator for :class:`~jax_spin.models.Independent`.

    Computes ``h_i = 0.5 * log(p_i / (1 - p_i))`` with symmetric Laplace
    smoothing ``p_i = (n_plus_i + pseudocount) / (n_samples + 2 * pseudocount)``.

    Attributes:
        pseudocount: Non-negative Laplace smoothing count added to both ``+1`` and
            ``-1`` outcomes per spin. Default is ``1.0``.
        validate: If ``True`` (default), verify that ``X`` contains binary spins
            in ``{-1, +1}``.
    """

    pseudocount: float = 1.0
    validate: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.pseudocount, bool) or not (
            math.isfinite(self.pseudocount) and self.pseudocount >= 0.0
        ):
            raise ValueError(
                f'pseudocount must be finite and non-negative, got {self.pseudocount!r}'
            )
        if not isinstance(self.validate, bool):
            raise TypeError(
                f'validate must be a bool, got {type(self.validate).__name__}'
            )

    def _fit(self, X: jnp.ndarray) -> FitResult[Independent]:
        """Fit an :class:`~jax_spin.models.Independent` from spin configurations ``X``."""
        model = Independent.from_data(
            X, pseudocount=self.pseudocount, validate=self.validate
        )
        return FitResult(model=model, final_data_loss=-jnp.mean(model.log_prob(X)))
