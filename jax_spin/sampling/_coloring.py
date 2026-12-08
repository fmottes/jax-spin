"""Host-side graph coloring dispatch for exact parallel block Gibbs sampling."""

from jax_spin.models import EnergyModel
from jax_spin.models._coloring import Coloring, model_coloring


def resolve_coloring(model: EnergyModel) -> Coloring | None:
    """Return an exact independent-set ``Coloring`` for ``model``, or ``None`` if not colorable.

    Delegates to ``model._block_coloring()`` so built-in sparse/lattice/independent
    models and user-defined :class:`~jax_spin.models.EnergyModel` subclasses can opt
    into exact parallel block Gibbs without central type registries.
    """
    return model_coloring(model)


__all__ = ['Coloring', 'resolve_coloring']
