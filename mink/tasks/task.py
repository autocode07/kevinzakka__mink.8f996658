"""All kinematic tasks derive from the :class:`Task` base class."""

import abc
from typing import NamedTuple

import numpy as np

from ..configuration import Configuration
from .exceptions import InvalidDamping, InvalidGain


class Objective(NamedTuple):
    r"""Quadratic objective of the form :math:`\frac{1}{2} x^T H x + c^T x`."""

    H: np.ndarray
    """Hessian matrix, of shape (n_v, n_v)"""
    c: np.ndarray
    """Linear vector, of shape (n_v,)."""

    def value(self, x: np.ndarray) -> float:
        """Returns the value of the objective at the input vector."""
        return x.T @ self.H @ x + self.c @ x


class Task(abc.ABC):
    """Abstract base class for kinematic tasks.

    Subclasses must implement the configuration-dependent task error
    :py:meth:`~Task.compute_error` and Jacobian :py:meth:`~Task.compute_jacobian`
    functions.

    The error function :math:`e(q) \\in \\mathbb{R}^{k}` is the quantity that
    the task aims to drive to zero (:math:`k` is the dimension of the
    task). It appears in the first-order task dynamics:

    .. math::

        J(q) \\Delta q = -\\alpha e(q)

    The Jacobian matrix :math:`J(q) \\in \\mathbb{R}^{k \\times n_v}`, with
    :math:`n_v` the dimension of the robot's tangent space, is the
    derivative of the task error :math:`e(q)` with respect to the
    configuration :math:`q \\in \\mathbb{R}^{n_q}`. The configuration displacement
    :math:`\\Delta q` is the output of inverse kinematics; we divide it by dt to get a
    commanded velocity.

    In the first-order task dynamics, the error :math:`e(q)` is multiplied
    by the task gain :math:`\\alpha \\in [0, 1]`. This gain can be 1.0 for
    dead-beat control (*i.e.* converge as fast as possible), but might be
    unstable as it neglects our first-order approximation. Lower values
    cause slow down the task, similar to low-pass filtering.
    """

    def __init__(self, cost: np.ndarray, gain: float=1.0, lm_damping: float=0.0
        ):
        """Constructor.

        Args:
            cost: Cost vector with the same dimension as the error of the task.
            gain: Task gain alpha in [0, 1] for additional low-pass filtering. Defaults
                to 1.0 (no filtering) for dead-beat control.
            lm_damping: Unitless scale of the Levenberg-Marquardt (only when the error
            is large) regularization term, which helps when targets are infeasible.
            Increase this value if the task is too jerky under unfeasible targets, but
            beware that a larger damping slows down the task.
        """
        if not (0.0 <= gain <= 1.0):
            raise InvalidGain(f"Gain should be in [0, 1], got {gain}")
        if lm_damping < 0.0:
            raise InvalidDamping(f"Damping should be non-negative, got {lm_damping}")
        
        self.cost = np.asarray(cost)
        self.gain = gain
        self.lm_damping = lm_damping

    @abc.abstractmethod
    def compute_error(self, configuration: Configuration) ->np.ndarray:
        """Compute the task error at the current configuration.

        Args:
            configuration: Robot configuration :math:`q`.

        Returns:
            Task error vector :math:`e(q)`.
        """
        pass

    @abc.abstractmethod
    def compute_jacobian(self, configuration: Configuration) ->np.ndarray:
        """Compute the task Jacobian at the current configuration.

        Args:
            configuration: Robot configuration :math:`q`.

        Returns:
            Task jacobian :math:`J(q)`.
        """
        pass

    def compute_qp_objective(self, configuration: Configuration) ->Objective:
        """Compute the matrix-vector pair :math:`(H, c)` of the QP objective.

        This pair is such that the contribution of the task to the QP objective is:

        .. math::

            \\| J \\Delta q + \\alpha e \\|_{W}^2 = \\frac{1}{2} \\Delta q^T H
            \\Delta q + c^T q

        The weight matrix :math:`W \\in \\mathbb{R}^{k \\times k}` weights and
        normalizes task coordinates to the same unit. The unit of the overall
        contribution is [cost]^2.

        Args:
            configuration: Robot configuration :math:`q`.

        Returns:
            Pair :math:`(H(q), c(q))`.
        """
        error = self.compute_error(configuration)
        jacobian = self.compute_jacobian(configuration)
        
        # Weight matrix W is diagonal with cost^2 on the diagonal
        W = np.diag(self.cost ** 2)
        
        # Compute H = 2 * J^T * W * J
        H = 2.0 * jacobian.T @ W @ jacobian
        
        # Add Levenberg-Marquardt damping (regularization)
        if self.lm_damping > 0.0:
            error_norm = np.linalg.norm(error)
            damping_factor = self.lm_damping * error_norm
            H += damping_factor * np.eye(H.shape[0])
        
        # Compute c = 2 * alpha * J^T * W * e
        c = 2.0 * self.gain * jacobian.T @ W @ error
        
        return Objective(H=H, c=c)
