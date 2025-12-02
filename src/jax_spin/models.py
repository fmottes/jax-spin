"""Spin model implementations.

This module provides the core model classes for representing spin systems,
starting with the classic Ising model.
"""

from abc import ABC, abstractmethod
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp


class Model(eqx.Module, ABC):
    """Abstract base class for all spin models.

    All spin models must implement the `energy` and `local_field` methods,
    which are used by inference algorithms and samplers.
    """

    @abstractmethod
    def energy(self, state: jnp.ndarray) -> float:
        """Compute the energy (Hamiltonian) of a state.

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration of shape (n_spins,).

        Returns
        -------
        float
            Energy H(state).
        """
        pass

    @abstractmethod
    def local_field(self, state: jnp.ndarray, idx: int) -> float:
        """Compute the local field at a spin site.

        The local field determines the conditional probability of a spin
        given all other spins in the system.

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration of shape (n_spins,).
        idx : int
            Index of the spin site.

        Returns
        -------
        float
            Local field at site idx.
        """
        pass

    @property
    @abstractmethod
    def n_spins(self) -> int:
        """Number of spins in the model.

        Returns
        -------
        int
            Number of spins.
        """
        pass


class IsingModel(Model):
    """Standard Ising model with pairwise interactions.

    The Hamiltonian is defined as:

    .. math::
        H = -\\frac{1}{2} \\sum_{ij} J_{ij} s_i s_j - \\sum_i h_i s_i

    where :math:`s_i \\in \\{-1, +1\\}` are binary spins, :math:`J_{ij}` are
    coupling parameters, and :math:`h_i` are external fields.

    Parameters
    ----------
    J : jnp.ndarray
        Coupling matrix of shape (n_spins, n_spins).
        For physical models, should be symmetric (:math:`J_{ij} = J_{ji}`)
        with zero diagonal (:math:`J_{ii} = 0`).
    h : jnp.ndarray
        External field vector of shape (n_spins,).

    Attributes
    ----------
    J : jnp.ndarray
        Coupling matrix.
    h : jnp.ndarray
        External fields.
    n_spins : int
        Number of spins in the model.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from jax_spin.models import IsingModel
    >>>
    >>> # Create a simple 2-spin ferromagnetic model
    >>> J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    >>> h = jnp.array([0.5, -0.5])
    >>> model = IsingModel(J=J, h=h)
    >>>
    >>> # Compute energy of a state
    >>> state = jnp.array([1, -1])
    >>> energy = model.energy(state)
    >>> print(f"Energy: {energy}")
    >>>
    >>> # Apply gauge transformation
    >>> model_sym = model.gauge_transform("standard")
    """

    J: jnp.ndarray
    h: jnp.ndarray

    def __init__(self, J: jnp.ndarray, h: jnp.ndarray):
        """Initialize Ising model.

        Parameters
        ----------
        J : jnp.ndarray
            Coupling matrix of shape (n_spins, n_spins).
        h : jnp.ndarray
            External fields of shape (n_spins,).

        Raises
        ------
        ValueError
            If J and h dimensions are incompatible.
        """
        if J.ndim != 2 or J.shape[0] != J.shape[1]:
            raise ValueError(f"J must be a square matrix, got shape {J.shape}")
        if h.ndim != 1:
            raise ValueError(f"h must be a 1D array, got shape {h.shape}")
        if J.shape[0] != h.shape[0]:
            raise ValueError(
                f"J and h dimensions incompatible: J is {J.shape[0]}x{J.shape[0]}, "
                f"h has length {h.shape[0]}"
            )

        self.J = J
        self.h = h

    @property
    def n_spins(self) -> int:
        """Number of spins in the model.

        Returns
        -------
        int
            Number of spins.
        """
        return self.h.shape[0]

    def energy(self, state: jnp.ndarray) -> float:
        """Compute energy of a spin configuration.

        The energy is computed as:
        H = -0.5 * sum_ij J_ij * s_i * s_j - sum_i h_i * s_i

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration of shape (n_spins,) with values in {-1, +1}.

        Returns
        -------
        float
            Energy H(state).

        Examples
        --------
        >>> J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        >>> h = jnp.array([0.0, 0.0])
        >>> model = IsingModel(J=J, h=h)
        >>> state = jnp.array([1, 1])
        >>> model.energy(state)  # Ferromagnetic coupling favors aligned spins
        1.0
        """
        interact = jnp.einsum("ij,i,j->", self.J, state, state)
        field = jnp.dot(self.h, state)
        return -0.5 * interact - field

    def local_field(self, state: jnp.ndarray, idx: int) -> float:
        """Compute local field at spin idx.

        The local field is defined as:
        h_loc(i) = h_i + sum_j J_ij * s_j

        This determines the conditional probability P(s_i | s_{-i}).

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration of shape (n_spins,).
        idx : int
            Index of the spin site (0 <= idx < n_spins).

        Returns
        -------
        float
            Local field at site idx.

        Examples
        --------
        >>> J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
        >>> h = jnp.array([0.5, -0.5])
        >>> model = IsingModel(J=J, h=h)
        >>> state = jnp.array([1, -1])
        >>> model.local_field(state, 0)  # h[0] + J[0,1] * state[1]
        1.5
        """
        return self.h[idx] + jnp.dot(self.J[idx], state)

    def neg_log_pseudolikelihood(self, state: jnp.ndarray) -> float:
        """Compute negative log-pseudolikelihood for a state.

        The pseudolikelihood is defined as:
        PL = prod_i P(s_i | s_{-i})

        where P(s_i | s_{-i}) = sigmoid(2 * s_i * h_loc(i)).

        This is used in pseudolikelihood-based inference methods.

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration of shape (n_spins,).

        Returns
        -------
        float
            Negative log-pseudolikelihood.

        Notes
        -----
        This assumes J has zero diagonal. If not, the diagonal is implicitly
        ignored in the computation.
        """
        # Compute all local fields efficiently
        # This assumes J has zero diagonal
        local_fields = state @ self.J + self.h
        log_cond_prob = jax.nn.log_sigmoid(2 * state * local_fields)
        return -jnp.sum(log_cond_prob)

    def gauge_transform(self, gauge: str) -> "IsingModel":
        """Apply gauge transformation to model parameters.

        Gauge transformations modify the parameters while preserving certain
        physical or numerical properties. Common gauges include symmetrization
        and row normalization.

        Parameters
        ----------
        gauge : str
            Type of gauge transformation. Options:
            - "symmetric": Enforce J_ij = J_ji
            - "diagonal_zero": Set J_ii = 0
            - "row_normalize": Normalize each row to unit L2 norm
            - "standard": Apply symmetric + diagonal_zero

        Returns
        -------
        IsingModel
            New model with transformed parameters.

        Raises
        ------
        ValueError
            If gauge type is unknown.

        Examples
        --------
        >>> J = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        >>> h = jnp.array([0.0, 0.0])
        >>> model = IsingModel(J=J, h=h)
        >>>
        >>> # Make symmetric
        >>> model_sym = model.gauge_transform("symmetric")
        >>> jnp.allclose(model_sym.J, model_sym.J.T)
        True
        >>>
        >>> # Standard gauge (symmetric + diagonal zero)
        >>> model_std = model.gauge_transform("standard")
        """
        if gauge == "symmetric":
            J_new = (self.J + self.J.T) / 2
            return IsingModel(J=J_new, h=self.h)

        elif gauge == "diagonal_zero":
            J_new = self.J.at[jnp.diag_indices_from(self.J)].set(0)
            return IsingModel(J=J_new, h=self.h)

        elif gauge == "row_normalize":
            norms = jnp.linalg.norm(self.J, axis=1, keepdims=True)
            # Add small epsilon to avoid division by zero
            J_new = self.J / (norms + 1e-10)
            return IsingModel(J=J_new, h=self.h)

        elif gauge == "standard":
            # Apply symmetric + diagonal zero
            J_new = (self.J + self.J.T) / 2
            J_new = J_new.at[jnp.diag_indices_from(J_new)].set(0)
            return IsingModel(J=J_new, h=self.h)

        else:
            raise ValueError(
                f"Unknown gauge type: {gauge}. "
                f"Valid options: 'symmetric', 'diagonal_zero', 'row_normalize', 'standard'"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize model to dictionary.

        Returns
        -------
        dict
            Dictionary containing model parameters {'J': ..., 'h': ...}.

        Examples
        --------
        >>> model = IsingModel(J=jnp.eye(3), h=jnp.ones(3))
        >>> params = model.to_dict()
        >>> model_reloaded = IsingModel.from_dict(params)
        """
        return {"J": self.J, "h": self.h}

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "IsingModel":
        """Load model from dictionary.

        Parameters
        ----------
        params : dict
            Dictionary with keys 'J' and 'h'.

        Returns
        -------
        IsingModel
            Reconstructed model.

        Raises
        ------
        KeyError
            If required keys are missing.

        Examples
        --------
        >>> params = {'J': jnp.eye(3), 'h': jnp.ones(3)}
        >>> model = IsingModel.from_dict(params)
        """
        return cls(J=params["J"], h=params["h"])

    def __repr__(self) -> str:
        """String representation of the model.

        Returns
        -------
        str
            Representation string.
        """
        return f"IsingModel(n_spins={self.n_spins}, J_shape={self.J.shape}, h_shape={self.h.shape})"
