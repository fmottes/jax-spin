"""Static checks for public fit overloads, run with warn_unused_ignores."""

from typing import assert_type

import jax
import jax.numpy as jnp

import jax_spin as jxs
from jax_spin import inference as inf
from jax_spin import models


class DenseSubclass(models.Ising):
    pass


class KineticSubclass(models.KineticIsing):
    pass


def check(
    X: jnp.ndarray,
    equilibrium: DenseSubclass,
    kinetic: KineticSubclass,
    dam: models.DenseAssociativeMemory,
) -> None:
    key = jax.random.key(0)

    def project(model: models.Ising) -> models.Ising:
        return model.project_invariants()

    assert_type(
        jxs.fit(X, inf.Pseudolikelihood(constraint=project), init_model=equilibrium),
        inf.FitResult[DenseSubclass],
    )

    assert_type(jxs.fit(X, inf.Pseudolikelihood()), inf.FitResult[models.Ising])
    assert_type(
        jxs.fit(X, inf.Pseudolikelihood(), init_model=equilibrium),
        inf.FitResult[DenseSubclass],
    )
    assert_type(
        jxs.fit(X, inf.DecoupledPseudolikelihood(), init_model=equilibrium),
        inf.FitResult[DenseSubclass],
    )
    assert_type(
        jxs.fit(X, inf.ExactMLE(), init_model=equilibrium),
        inf.FitResult[DenseSubclass],
    )
    assert_type(jxs.fit(X, inf.ExactMLE(), key=key), inf.FitResult[models.Ising])
    assert_type(jxs.fit(X, inf.MeanField(), key=key), inf.FitResult[models.Ising])
    assert_type(jxs.fit(X, inf.Hebb()), inf.FitResult[models.Ising])
    assert_type(
        jxs.fit(X, inf.Hebb(), init_model=equilibrium),
        inf.FitResult[DenseSubclass],
    )
    assert_type(jxs.fit(X, inf.Storkey(), key=key), inf.FitResult[models.Ising])
    assert_type(
        jxs.fit(X, inf.Storkey(), init_model=equilibrium),
        inf.FitResult[DenseSubclass],
    )
    assert_type(jxs.fit(X, inf.KanterSompolinsky()), inf.FitResult[models.Ising])
    assert_type(jxs.fit(X, inf.HopfieldPseudoinverse()), inf.FitResult[models.Ising])
    assert_type(
        inf.fit_moments(
            inf.ExactMLE(), magnetizations=X, covariance=X, init_model=equilibrium
        ),
        inf.FitResult[DenseSubclass],
    )
    assert_type(
        inf.fit_moments(
            inf.ExactMLE(), magnetizations=X, second_moments=X, init_model=equilibrium
        ),
        inf.FitResult[DenseSubclass],
    )
    assert_type(
        jxs.fit(X, inf.MLE(), init_model=equilibrium, key=key),
        inf.FitResult[DenseSubclass],
    )
    assert_type(
        jxs.fit(X, inf.NCE(), init_model=equilibrium, key=key),
        inf.NCEResult[DenseSubclass],
    )
    assert_type(
        jxs.fit(X, inf.Pseudolikelihood(), init_model=dam),
        inf.FitResult[models.DenseAssociativeMemory],
    )
    assert_type(
        jxs.fit(X, inf.ExactMLE(), init_model=dam),
        inf.FitResult[models.DenseAssociativeMemory],
    )
    assert_type(
        jxs.fit(X, inf.MLE(), init_model=dam, key=key),
        inf.FitResult[models.DenseAssociativeMemory],
    )
    assert_type(
        jxs.fit(X, inf.NCE(), init_model=dam, key=key),
        inf.NCEResult[models.DenseAssociativeMemory],
    )
    assert_type(
        models.ModernHopfield.logsumexp(X),
        models.DenseAssociativeMemory,
    )
    assert_type(
        jxs.fit(X, inf.KineticMLE(), init_model=kinetic),
        inf.FitResult[KineticSubclass],
    )
    assert_type(
        inf.fit_transitions(X, X),
        inf.FitResult[models.KineticIsing],
    )
    assert_type(
        inf.fit_transitions(X, X, inf.KineticMLE(), init_model=kinetic),
        inf.FitResult[KineticSubclass],
    )

    def callback(
        X: jnp.ndarray, *, init_model: DenseSubclass, key: jnp.ndarray | None
    ) -> inf.FitResult[DenseSubclass]:
        return inf.FitResult(init_model)

    adapter = inf.FitAdapter(callback)
    assert_type(
        jxs.fit(X, adapter, init_model=equilibrium), inf.FitResult[DenseSubclass]
    )
    jxs.fit(X)  # type: ignore[call-overload]
    jxs.fit(X, init_model=equilibrium)  # type: ignore[call-overload]
    jxs.fit(X, inf.MLE(), init_model=equilibrium)  # type: ignore[call-overload]
    jxs.fit(X, inf.NCE(), init_model=equilibrium)  # type: ignore[call-overload]
    jxs.fit(X, inf.Pseudolikelihood, init_model=equilibrium)  # type: ignore[call-overload]
    jxs.fit(X, 'pl', init_model=equilibrium)  # type: ignore[call-overload]
    jxs.fit(X, inf.Pseudolikelihood(), init_model=kinetic)  # type: ignore[call-overload]
    jxs.fit(X, inf.KineticMLE(), init_model=equilibrium)  # type: ignore[call-overload]
    jxs.fit(X, inf.MeanField(), init_model=equilibrium)  # type: ignore[call-overload]
    jxs.fit(X, inf.KanterSompolinsky(), init_model=equilibrium)  # type: ignore[call-overload]
    jxs.fit(X, inf.HopfieldPseudoinverse(), init_model=equilibrium)  # type: ignore[call-overload]
    jxs.fit(X, inf.Hebb(), init_model=kinetic)  # type: ignore[call-overload]
    jxs.fit(X, inf.Hebb(), init_model=dam)  # type: ignore[call-overload]
    jxs.fit(X, inf.Storkey(), init_model=kinetic)  # type: ignore[call-overload]
    jxs.fit(X, inf.Storkey(), init_model=dam)  # type: ignore[call-overload]
    jxs.fit(X, inf.DecoupledPseudolikelihood(), init_model=dam)  # type: ignore[call-overload]
    jxs.fit(X, adapter, init_model=kinetic)  # type: ignore[misc]
    jxs.fit(X, adapter)  # type: ignore[arg-type]
    inf.fit_moments(inf.MeanField(), magnetizations=X)  # type: ignore[call-overload]
    inf.fit_moments(inf.Hebb(), magnetizations=X, covariance=X)  # type: ignore[call-overload]
    inf.fit_moments(inf.Storkey(), magnetizations=X, covariance=X)  # type: ignore[call-overload]
    inf.fit_moments(inf.KanterSompolinsky(), magnetizations=X, covariance=X)  # type: ignore[call-overload]
    inf.fit_moments(inf.MeanField(), magnetizations=X, covariance=X, second_moments=X)  # type: ignore[call-overload]
