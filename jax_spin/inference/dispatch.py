"""Public data-first fitting entry points."""

from dataclasses import dataclass
from typing import Any, Protocol, overload

import jax.numpy as jnp

from jax_spin.inference._results import FitResult, NCEResult
from jax_spin.inference.analytic import (
    TAP,
    Bethe,
    IndependentPair,
    MeanField,
    SessakMonasson,
)
from jax_spin.inference.associative import Hebb, KanterSompolinsky, Storkey
from jax_spin.inference.exact import ExactMLE
from jax_spin.inference.independent import IndependentMLE
from jax_spin.inference.kinetic import KineticMLE
from jax_spin.inference.mle import MLE
from jax_spin.inference.nce import NCE
from jax_spin.inference.pseudolikelihood import (
    DecoupledPseudolikelihood,
    Pseudolikelihood,
)
from jax_spin.models import EnergyModel, Independent, Ising, KineticIsing, KineticModel
from jax_spin.stats import _validate_transition_pairs

_Analytic = MeanField | TAP | IndependentPair | SessakMonasson | Bethe
_ClosedFormIsing = _Analytic | KanterSompolinsky
_IncrementalAssociative = Hebb | Storkey
_DEFAULT_KINETIC_MLE = KineticMLE()


class _FitCallback[InitT, ResultT: FitResult[Any]](Protocol):
    def __call__(
        self, X: jnp.ndarray, /, *, init_model: InitT, key: jnp.ndarray | None
    ) -> ResultT: ...


@dataclass(frozen=True)
class FitAdapter[InitT, ResultT: FitResult[Any]]:
    """Explicit adapter for a third-party fitter.

    Callbacks follow ``fit_fn(X, *, init_model, key)``, with ``init_model=None``
    and ``key=None`` passed when the caller omits them. Callback implementations
    validate their arguments.
    """

    fit_fn: _FitCallback[InitT, ResultT]

    def __post_init__(self) -> None:
        if not callable(self.fit_fn):
            raise TypeError('fit_fn must be callable')


@overload
def fit(
    X: jnp.ndarray,
    method: _ClosedFormIsing,
    *,
    init_model: None = ...,
    key: jnp.ndarray | None = ...,
) -> FitResult[Ising]: ...


@overload
def fit[ModelT: Ising](
    X: jnp.ndarray,
    method: _IncrementalAssociative,
    *,
    init_model: ModelT,
    key: jnp.ndarray | None = ...,
) -> FitResult[ModelT]: ...


@overload
def fit(
    X: jnp.ndarray,
    method: _IncrementalAssociative,
    *,
    init_model: None = ...,
    key: jnp.ndarray | None = ...,
) -> FitResult[Ising]: ...


@overload
def fit(
    X: jnp.ndarray,
    method: IndependentMLE,
    *,
    init_model: None = ...,
    key: jnp.ndarray | None = ...,
) -> FitResult[Independent]: ...


@overload
def fit[ModelT: EnergyModel](
    X: jnp.ndarray,
    method: ExactMLE,
    *,
    init_model: ModelT,
    key: jnp.ndarray | None = ...,
) -> FitResult[ModelT]: ...


@overload
def fit(
    X: jnp.ndarray,
    method: ExactMLE,
    *,
    init_model: None = ...,
    key: jnp.ndarray | None = ...,
) -> FitResult[Ising]: ...


@overload
def fit[ModelT: Ising](
    X: jnp.ndarray,
    method: DecoupledPseudolikelihood,
    *,
    init_model: ModelT,
    key: jnp.ndarray | None = ...,
) -> FitResult[ModelT]: ...


@overload
def fit(
    X: jnp.ndarray,
    method: DecoupledPseudolikelihood,
    *,
    init_model: None = ...,
    key: jnp.ndarray | None = ...,
) -> FitResult[Ising]: ...


@overload
def fit[ModelT: EnergyModel](
    X: jnp.ndarray,
    method: Pseudolikelihood,
    *,
    init_model: ModelT,
    key: jnp.ndarray | None = ...,
) -> FitResult[ModelT]: ...


@overload
def fit(
    X: jnp.ndarray,
    method: Pseudolikelihood,
    *,
    init_model: None = ...,
    key: jnp.ndarray | None = ...,
) -> FitResult[Ising]: ...


@overload
def fit[ModelT: EnergyModel](
    X: jnp.ndarray,
    method: MLE,
    *,
    init_model: ModelT,
    key: jnp.ndarray,
) -> FitResult[ModelT]: ...


@overload
def fit(
    X: jnp.ndarray,
    method: MLE,
    *,
    init_model: None = ...,
    key: jnp.ndarray,
) -> FitResult[Ising]: ...


@overload
def fit[ModelT: EnergyModel](
    X: jnp.ndarray,
    method: NCE,
    *,
    init_model: ModelT,
    key: jnp.ndarray,
) -> NCEResult[ModelT]: ...


@overload
def fit(
    X: jnp.ndarray,
    method: NCE,
    *,
    init_model: None = ...,
    key: jnp.ndarray,
) -> NCEResult[Ising]: ...


@overload
def fit[ModelT: KineticModel](
    X: jnp.ndarray,
    method: KineticMLE,
    *,
    init_model: ModelT,
    key: jnp.ndarray | None = ...,
) -> FitResult[ModelT]: ...


@overload
def fit(
    X: jnp.ndarray,
    method: KineticMLE,
    *,
    init_model: None = ...,
    key: jnp.ndarray | None = ...,
) -> FitResult[KineticIsing]: ...


@overload
def fit[InitT, ResultT: FitResult[Any]](
    X: jnp.ndarray,
    method: FitAdapter[InitT, ResultT],
    *,
    init_model: InitT,
    key: jnp.ndarray | None = ...,
) -> ResultT: ...


@overload
def fit[ResultT: FitResult[Any]](
    X: jnp.ndarray,
    method: FitAdapter[None, ResultT],
    *,
    init_model: None = ...,
    key: jnp.ndarray | None = ...,
) -> ResultT: ...


def fit(
    X: jnp.ndarray,
    method: Any,
    *,
    init_model: Any = None,
    key: jnp.ndarray | None = None,
) -> FitResult[Any]:
    """Fit an equilibrium model to configurations or a kinetic model to trajectories.

    Pass an explicit inference specification ``method`` (for example
    ``Pseudolikelihood()``, ``Bethe()``, ``MLE()``, or ``KineticMLE()``) or a
    :class:`FitAdapter`. Initializes a dense ``Ising`` (or ``KineticIsing`` for
    ``KineticMLE``) when ``init_model=None``; pass ``init_model`` to warm-start
    or fit a structured/custom model. Closed-form analytic estimators,
    ``IndependentMLE``, and ``KanterSompolinsky`` construct the model directly and
    require ``init_model=None``; ``Hebb`` and ``Storkey`` optionally accept an
    ``Ising`` ``init_model`` for incremental updates. Stochastic methods (``MLE``,
    ``NCE``, and minibatched ``Pseudolikelihood``) require a PRNG ``key``;
    deterministic methods accept and ignore ``key``.
    """
    if isinstance(method, FitAdapter):
        result: FitResult[Any] = method.fit_fn(X, init_model=init_model, key=key)
        return result
    if isinstance(method, (Pseudolikelihood, ExactMLE, MLE, NCE)):
        if init_model is not None and not isinstance(init_model, EnergyModel):
            raise TypeError('init_model must be an EnergyModel or None')
        if isinstance(method, (MLE, NCE)):
            if key is None:
                raise ValueError(f'{type(method).__name__} requires a PRNG key')
            return method._fit(init_model, X, key=key)
        if isinstance(method, Pseudolikelihood):
            return method._fit(init_model, X, key=key)
        return method._fit(init_model, X)
    if isinstance(method, DecoupledPseudolikelihood):
        if init_model is not None and not isinstance(init_model, Ising):
            raise TypeError(
                'DecoupledPseudolikelihood requires an Ising init_model or None'
            )
        return method._fit(init_model, X)
    if isinstance(method, KineticMLE):
        if init_model is not None and not isinstance(init_model, KineticModel):
            raise TypeError('init_model must be a KineticModel or None')
        return method._fit(init_model, X)
    if isinstance(method, (Hebb, Storkey)):
        if init_model is not None and not isinstance(init_model, Ising):
            raise TypeError(
                f'{type(method).__name__} requires an Ising init_model or None'
            )
        return method._fit(init_model, X)
    if isinstance(method, (_Analytic, KanterSompolinsky, IndependentMLE)):
        if init_model is not None:
            raise TypeError(f'{type(method).__name__} requires init_model=None')
        return method._fit(X)
    raise TypeError(
        'method must be an inference specification instance or a FitAdapter'
    )


@overload
def fit_transitions[ModelT: KineticModel](
    states: jnp.ndarray,
    next_states: jnp.ndarray,
    method: KineticMLE = ...,
    *,
    init_model: ModelT,
) -> FitResult[ModelT]: ...


@overload
def fit_transitions(
    states: jnp.ndarray,
    next_states: jnp.ndarray,
    method: KineticMLE = ...,
    *,
    init_model: None = ...,
) -> FitResult[KineticIsing]: ...


def fit_transitions(
    states: jnp.ndarray,
    next_states: jnp.ndarray,
    method: KineticMLE = _DEFAULT_KINETIC_MLE,
    *,
    init_model: KineticModel | None = None,
) -> FitResult[Any]:
    """Fit a kinetic model to corresponding rows of two state matrices."""
    if not isinstance(method, KineticMLE):
        raise TypeError('method must be a KineticMLE instance')
    if init_model is not None and not isinstance(init_model, KineticModel):
        raise TypeError('init_model must be a KineticModel or None')
    source, target = _validate_transition_pairs(
        states, next_states, validate=method.validate
    )
    return method._fit_pairs(source, target, init_model)


@overload
def fit_moments(
    method: _Analytic,
    *,
    magnetizations: jnp.ndarray,
    covariance: jnp.ndarray,
) -> FitResult[Ising]: ...


@overload
def fit_moments(
    method: _Analytic,
    *,
    magnetizations: jnp.ndarray,
    second_moments: jnp.ndarray,
) -> FitResult[Ising]: ...


@overload
def fit_moments[ModelT: Ising](
    method: ExactMLE,
    *,
    magnetizations: jnp.ndarray,
    covariance: jnp.ndarray,
    init_model: ModelT,
) -> FitResult[ModelT]: ...


@overload
def fit_moments(
    method: ExactMLE,
    *,
    magnetizations: jnp.ndarray,
    covariance: jnp.ndarray,
    init_model: Ising | None = ...,
) -> FitResult[Ising]: ...


@overload
def fit_moments[ModelT: Ising](
    method: ExactMLE,
    *,
    magnetizations: jnp.ndarray,
    second_moments: jnp.ndarray,
    init_model: ModelT,
) -> FitResult[ModelT]: ...


@overload
def fit_moments(
    method: ExactMLE,
    *,
    magnetizations: jnp.ndarray,
    second_moments: jnp.ndarray,
    init_model: Ising | None = ...,
) -> FitResult[Ising]: ...


def fit_moments(
    method: _Analytic | ExactMLE,
    *,
    magnetizations: jnp.ndarray,
    covariance: jnp.ndarray | None = None,
    second_moments: jnp.ndarray | None = None,
    init_model: Ising | None = None,
) -> FitResult[Any]:
    """Fit from magnetizations and exactly one of covariance or second moments.

    Validation checks the spin diagonal identity. Set ``validate=False`` on
    the method for intentionally preprocessed covariances with altered diagonals.
    ``ExactMLE`` can optionally be warm-started from a dense Ising model.
    """
    if not isinstance(method, (_Analytic, ExactMLE)):
        raise TypeError('method must be an analytic Ising specification or ExactMLE')
    if init_model is not None and not isinstance(method, ExactMLE):
        raise TypeError('only ExactMLE accepts init_model for moment fitting')
    if (covariance is None) == (second_moments is None):
        raise ValueError('provide exactly one of covariance or second_moments')
    matrix = covariance if second_moments is None else second_moments
    assert matrix is not None
    m, matrix = _validate_moments(
        magnetizations,
        matrix,
        is_covariance=second_moments is None,
        validate=method.validate,
    )
    if isinstance(method, ExactMLE):
        second = matrix + jnp.outer(m, m) if second_moments is None else matrix
        return method._fit_moments(init_model, m, second)
    cov = matrix - jnp.outer(m, m) if covariance is None else matrix
    return method._fit_moments(m, cov)


def _validate_moments(
    magnetizations: jnp.ndarray,
    matrix: jnp.ndarray,
    *,
    is_covariance: bool,
    validate: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    m = jnp.asarray(magnetizations)
    matrix = jnp.asarray(matrix)
    matrix_name = 'covariance' if is_covariance else 'second_moments'
    if m.ndim != 1 or m.shape[0] < 1:
        raise ValueError(
            f'magnetizations must be a nonempty 1D array, got shape {m.shape}'
        )
    if matrix.shape != (m.size, m.size):
        raise ValueError(
            f'{matrix_name} must have shape {(m.size, m.size)}, got {matrix.shape}'
        )

    dtype = jnp.result_type(m.dtype, matrix.dtype, jnp.asarray(0.0).dtype)
    eps = float(jnp.finfo(dtype).eps) if jnp.issubdtype(dtype, jnp.floating) else 0.0
    for name, arr in (('magnetizations', m), (matrix_name, matrix)):
        if jnp.issubdtype(arr.dtype, jnp.floating):
            eps = max(eps, float(jnp.finfo(arr.dtype).eps))
        elif not jnp.issubdtype(arr.dtype, jnp.integer):
            raise ValueError(f'{name} must have a real numeric dtype, got {arr.dtype}')

    m, matrix = m.astype(dtype), matrix.astype(dtype)
    if validate:
        if not bool(jnp.all(jnp.isfinite(m)) & jnp.all(jnp.isfinite(matrix))):
            raise ValueError(
                f'magnetizations and {matrix_name} must contain only finite values'
            )
        if not bool(jnp.all(jnp.abs(m) <= 1.0 + 4 * eps)):
            raise ValueError('magnetizations must lie in [-1, 1]')
        expected = 1.0 - m**2 if is_covariance else 1.0
        diag_tol = 4 * eps
        if is_covariance:
            # External centered covariance routines can accumulate extra roundoff.
            covariance_atol = 1e-5 if eps >= jnp.finfo(jnp.float32).eps else 1e-12
            diag_tol = max(diag_tol, covariance_atol)
        if not bool(
            jnp.allclose(jnp.diag(matrix), expected, atol=diag_tol, rtol=4 * eps)
        ):
            identity = '1 - magnetizations**2' if is_covariance else '1'
            raise ValueError(f'{matrix_name} diagonal must equal {identity}')
    return m, matrix
