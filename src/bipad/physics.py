"""Physics-based continuum models for dose-dependent film growth.

This module implements finite-difference solvers for transient dose-based
continuum models. Supports three physical processes: simple adsorption/desorption,
desorption with recombination, and CVD coating with dual sticking mechanisms.
All models use sparse matrix linear algebra for efficient computation.

Key Classes:
  DoseBasedContinuum: Basic adsorption-only model
  DoseBasedContinuumDesorp: Model with desorption
  DoseBasedContinuumCVD: Model with CVD dual-sticking mechanism
  PhysicsModel: Unified interface for model selection and evaluation
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from bipad.parameters import canonicalize_param_names

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


class DoseBasedContinuum:
    """Dose-based continuum model for simple adsorption.

    Solves transient continuum equations for film growth via adsorption
    without desorption or recombination effects. Uses implicit finite
    difference scheme with sparse matrix solver.

    Attributes
    ----------
    sticking_prob : float
        Sticking probability (0-1) for adsorbing species.
    recombination_prob : float
        Recombination probability (0-1) for species loss.
    dim_dose : float
        Dimensionless dose parameter.
    AR : int
        Aspect ratio of the feature (geometry parameter).
    xi : np.ndarray, optional
        Spatial grid points after solve_transient, shape (N,).
    theta : np.ndarray, optional
        Coverage profile after solve_transient, shape (N,).

    Examples
    --------
    >>> model = DoseBasedContinuum(
    ...     sticking_prob=0.8,
    ...     recombination_prob=1e-20,
    ...     dim_dose=1.0,
    ...     AR=10
    ... )
    >>> xi, theta = model.solve_transient(target_dose=100.0)
    >>> coverage = model.evaluate_at(xi)
    """

    def __init__(self, sticking_prob: float, recombination_prob: float, dim_dose: float, AR: int):
        """Initialize DoseBasedContinuum model.

        Parameters
        ----------
        sticking_prob : float
            Sticking probability for adsorbate.
        recombination_prob : float
            Recombination probability for species loss.
        dim_dose : float
            Dimensionless dose parameter.
        AR : int
            Aspect ratio of the feature.
        """
        self.sticking_prob = sticking_prob
        self.recombination_prob = recombination_prob
        self.dim_dose = dim_dose
        self.AR = AR
        self.xi: Optional[NDArray[np.float64]] = None
        self.theta: Optional[NDArray[np.float64]] = None

    def _build_transport_matrix_sparse(self, N, dx, theta, alpha, nu, AR):
        """Construct sparse transport matrix and boundary condition vector.

        Builds the implicit finite difference matrix for the dose-based
        continuum equation with boundary conditions for inlet (Dirichlet)
        and outlet (flux) conditions.

        Parameters
        ----------
        N : int
            Number of spatial grid points.
        dx : float
            Spatial grid spacing.
        theta : np.ndarray
            Current coverage profile, shape (N,).
        alpha : float
            Dimensionless adsorption rate coefficient.
        nu : float
            Dimensionless recombination rate coefficient.
        AR : int
            Aspect ratio.

        Returns
        -------
        A : scipy.sparse matrix
            Sparse CSR format matrix for linear system.
        b : np.ndarray
            Right-hand side vector with boundary conditions, shape (N,).
        """
        inv_dx2 = 1.0 / dx**2
        loss = alpha * (1.0 - theta) + nu

        lower = np.full(N - 1, inv_dx2)
        main = -2.0 * inv_dx2 - loss
        upper = np.full(N - 1, inv_dx2)

        main[0] = 1.0
        upper[0] = 0.0
        lower[-1] = -1.0 / dx
        main[-1] = 1.0 / dx + alpha * (1.0 - theta[-1]) / (2.0 * AR)

        A = diags([lower, main, upper], [-1, 0, 1], format="csr")
        b = np.zeros(N)
        b[0] = 1.0
        return A, b

    def solve_transient(self, target_dose: float, N: int = 1000):
        """Solve transient coverage profile to target dose.

        Integrates the continuum equations using fixed-step dose increments
        and implicit finite difference updates. Stores solution internally
        and returns both spatial grid and coverage profile.

        Parameters
        ----------
        target_dose : float
            Final dose value to integrate to.
        N : int, optional
            Number of spatial grid points. Default 1000.

        Returns
        -------
        xi : np.ndarray
            Spatial grid points, shape (N,), values in [0, 1].
        theta : np.ndarray
            Coverage profile at target dose, shape (N,), values in [0, 1].
        """
        alpha = (3 / 4) * self.AR**2 * self.sticking_prob
        nu = (3 / 4) * self.AR**2 * self.recombination_prob

        xi = np.linspace(0, 1, N)
        dx = xi[1] - xi[0]
        dose_step = target_dose / 1000

        theta = np.zeros(N)
        current_dose = 0.0

        while current_dose < target_dose:
            A, b = self._build_transport_matrix_sparse(N, dx, theta, alpha, nu, self.AR)
            n = spsolve(A, b)
            theta = 1 - (1 - theta) * np.exp(-alpha * n * dose_step)
            current_dose += dose_step

        self.xi = xi
        self.theta = theta
        return xi, theta

    def evaluate_at(self, query_points: NDArray[np.float64]):
        """Interpolate coverage profile at arbitrary spatial points.

        Returns coverage values at specified points by linear interpolation
        of the solved profile.

        Parameters
        ----------
        query_points : np.ndarray
            Spatial points for evaluation, shape (M,), values in [0, 1].

        Returns
        -------
        np.ndarray
            Interpolated coverage values, shape (M,), values in [0, 1].

        Raises
        ------
        ValueError
            If solve_transient has not been called yet.
        """
        if self.theta is None or self.xi is None:
            raise ValueError("No profile solved yet.")
        return np.interp(query_points, self.xi, self.theta)


class DoseBasedContinuumDesorp:
    """Dose-based continuum model with desorption and recombination.

    Extends basic adsorption model with simultaneous desorption and
    recombination processes. Solves transient equations with steady-state
    balance between adsorption and loss mechanisms at each dose step.

    Attributes
    ----------
    sticking_prob : float
        Sticking probability (0-1) for adsorbing species.
    recombination_prob : float
        Recombination probability (0-1) for species loss.
    desorption_prob : float
        Desorption probability (0-1) for adsorbed species removal.
    dim_dose : float
        Dimensionless dose parameter.
    AR : int
        Aspect ratio of the feature.
    xi : np.ndarray, optional
        Spatial grid points after solve_transient, shape (N,).
    theta : np.ndarray, optional
        Coverage profile after solve_transient, shape (N,).
    """

    def __init__(
        self,
        sticking_prob: float,
        recombination_prob: float,
        desorption_prob: float,
        dim_dose: float,
        AR: int,
    ):
        """Initialize DoseBasedContinuumDesorp model.

        Parameters
        ----------
        sticking_prob : float
            Sticking probability for adsorbate.
        recombination_prob : float
            Recombination probability for species loss.
        desorption_prob : float
            Desorption probability for adsorbed species.
        dim_dose : float
            Dimensionless dose parameter.
        AR : int
            Aspect ratio of the feature.
        """
        self.sticking_prob = sticking_prob
        self.recombination_prob = recombination_prob
        self.desorption_prob = desorption_prob
        self.dim_dose = dim_dose
        self.AR = AR
        self.xi: Optional[NDArray[np.float64]] = None
        self.theta: Optional[NDArray[np.float64]] = None

    def _build_transport_matrix_sparse(self, N, dx, theta, alpha, nu, AR):
        """Construct sparse transport matrix and boundary condition vector.

        Builds the implicit finite difference matrix for the dose-based
        continuum equation with desorption. Same structure as basic model.

        Parameters
        ----------
        N : int
            Number of spatial grid points.
        dx : float
            Spatial grid spacing.
        theta : np.ndarray
            Current coverage profile, shape (N,).
        alpha : float
            Dimensionless adsorption rate coefficient.
        nu : float
            Dimensionless recombination rate coefficient.
        AR : int
            Aspect ratio.

        Returns
        -------
        A : scipy.sparse matrix
            Sparse CSR format matrix for linear system.
        b : np.ndarray
            Right-hand side vector with boundary conditions, shape (N,).
        """
        inv_dx2 = 1.0 / dx**2
        loss = alpha * (1.0 - theta) + nu

        lower = np.full(N - 1, inv_dx2)
        main = -2.0 * inv_dx2 - loss
        upper = np.full(N - 1, inv_dx2)

        main[0] = 1.0
        upper[0] = 0.0
        lower[-1] = -1.0 / dx
        main[-1] = 1.0 / dx + alpha * (1.0 - theta[-1]) / (2.0 * AR)

        A = diags([lower, main, upper], [-1, 0, 1], format="csr")
        b = np.zeros(N)
        b[0] = 1.0
        return A, b

    def solve_transient(self, target_dose: float, N: int = 1000, num_time_steps: int = 1000):
        """Solve transient coverage profile with desorption to target dose.

        Integrates continuum equations with equilibrium balance between
        adsorption and desorption at each dose step. Uses semi-implicit
        time stepping with steady-state coverage calculation.

        Parameters
        ----------
        target_dose : float
            Final dose value to integrate to.
        N : int, optional
            Number of spatial grid points. Default 1000.
        num_time_steps : int, optional
            Number of dose integration steps. Default 1000.

        Returns
        -------
        xi : np.ndarray
            Spatial grid points, shape (N,), values in [0, 1].
        theta : np.ndarray
            Coverage profile at target dose, shape (N,), values in [0, 1].
        """
        alpha = (3 / 4) * self.AR**2 * self.sticking_prob
        nu = (3 / 4) * self.AR**2 * self.recombination_prob
        delta = (3 / 4) * self.AR**2 * self.desorption_prob

        xi = np.linspace(0, 1, N)
        dx = xi[1] - xi[0]
        dose_step = target_dose / num_time_steps

        theta = np.zeros(N)
        current_dose = 0.0

        while current_dose < target_dose:
            A, b = self._build_transport_matrix_sparse(N, dx, theta, alpha, nu, self.AR)
            n = spsolve(A, b)

            rate_gain = alpha * n
            total_rate = alpha * n + delta
            theta_ss = np.divide(rate_gain, total_rate, out=np.zeros_like(n), where=total_rate != 0)
            theta = theta_ss + (theta - theta_ss) * np.exp(-total_rate * dose_step)
            theta = np.clip(theta, 0.0, 1.0)
            current_dose += dose_step

        self.xi = xi
        self.theta = theta
        return xi, theta

    def evaluate_at(self, query_points: NDArray[np.float64]):
        """Interpolate coverage profile at arbitrary spatial points.

        Returns coverage values at specified points by linear interpolation
        of the solved profile.

        Parameters
        ----------
        query_points : np.ndarray
            Spatial points for evaluation, shape (M,), values in [0, 1].

        Returns
        -------
        np.ndarray
            Interpolated coverage values, shape (M,), values in [0, 1].

        Raises
        ------
        ValueError
            If solve_transient has not been called yet.
        """
        if self.theta is None or self.xi is None:
            raise ValueError("No profile solved yet.")
        return np.interp(query_points, self.xi, self.theta)


class DoseBasedContinuumCVD:
    """Dose-based continuum model with CVD dual-sticking mechanism.

    Models film growth with two competing adsorption pathways: thermal
    ALD-like adsorption (s0) and CVD-like non-saturating adsorption (s_CVD).
    Useful for hybrid ALD-CVD or thermal CVD processes.

    Attributes
    ----------
    sticking_prob : float
        Thermal adsorption sticking probability (0-1).
    sticking_prob_cvd : float
        CVD adsorption sticking probability (0-1).
    recombination_prob : float
        Recombination probability (0-1) for species loss.
    dim_dose : float
        Dimensionless dose parameter.
    AR : int
        Aspect ratio of the feature.
    xi : np.ndarray, optional
        Spatial grid points after solve_transient, shape (N,).
    theta : np.ndarray, optional
        Coverage profile after solve_transient, shape (N,).
    """

    def __init__(
        self,
        sticking_prob: float,
        sticking_prob_cvd: float,
        recombination_prob: float,
        dim_dose: float,
        AR: int,
    ):
        """Initialize DoseBasedContinuumCVD model.

        Parameters
        ----------
        sticking_prob : float
            Thermal adsorption sticking probability.
        sticking_prob_cvd : float
            CVD adsorption sticking probability.
        recombination_prob : float
            Recombination probability for species loss.
        dim_dose : float
            Dimensionless dose parameter.
        AR : int
            Aspect ratio of the feature.
        """
        self.sticking_prob = sticking_prob
        self.sticking_prob_cvd = sticking_prob_cvd
        self.recombination_prob = recombination_prob
        self.dim_dose = dim_dose
        self.AR = AR
        self.xi: Optional[NDArray[np.float64]] = None
        self.theta: Optional[NDArray[np.float64]] = None

    def _build_transport_matrix_sparse(self, N, dx, theta, alpha, beta, nu, AR):
        """Construct sparse transport matrix for CVD dual-sticking model.

        Builds implicit finite difference matrix for dual-sticking mechanism
        where alpha is thermal sticking and beta is CVD sticking coefficient.

        Parameters
        ----------
        N : int
            Number of spatial grid points.
        dx : float
            Spatial grid spacing.
        theta : np.ndarray
            Current coverage profile, shape (N,).
        alpha : float
            Dimensionless thermal adsorption rate coefficient.
        beta : float
            Dimensionless CVD adsorption rate coefficient.
        nu : float
            Dimensionless recombination rate coefficient.
        AR : int
            Aspect ratio.

        Returns
        -------
        A : scipy.sparse matrix
            Sparse CSR format matrix for linear system.
        b : np.ndarray
            Right-hand side vector with boundary conditions, shape (N,).
        """
        inv_dx2 = 1.0 / dx**2
        available_sites = np.clip(1.0 - theta, 0.0, 1.0)
        loss = alpha * available_sites + beta + nu

        lower = np.full(N - 1, inv_dx2)
        main = -2.0 * inv_dx2 - loss
        upper = np.full(N - 1, inv_dx2)

        main[0] = 1.0
        upper[0] = 0.0
        lower[-1] = -1.0 / dx
        main[-1] = 1.0 / dx + (alpha * available_sites[-1] + beta) / (2.0 * AR)

        A = diags([lower, main, upper], [-1, 0, 1], format="csr")
        b = np.zeros(N)
        b[0] = 1.0
        return A, b

    def solve_transient(self, target_dose: float, N: int = 1000, num_time_steps: int = 1000):
        """Solve transient coverage profile with CVD dual-sticking to target dose.

        Integrates continuum equations accounting for both thermal and CVD
        adsorption pathways. Each dose step includes updates for both
        sticking mechanisms applied separately.

        Parameters
        ----------
        target_dose : float
            Final dose value to integrate to.
        N : int, optional
            Number of spatial grid points. Default 1000.
        num_time_steps : int, optional
            Number of dose integration steps. Default 1000.

        Returns
        -------
        xi : np.ndarray
            Spatial grid points, shape (N,), values in [0, 1].
        theta : np.ndarray
            Coverage profile at target dose, shape (N,), values in [0, 1].
        """
        alpha = (3 / 4) * self.AR**2 * self.sticking_prob
        beta = (3 / 4) * self.AR**2 * self.sticking_prob_cvd
        nu = (3 / 4) * self.AR**2 * self.recombination_prob

        xi = np.linspace(0, 1, N)
        dx = xi[1] - xi[0]
        dose_step = target_dose / num_time_steps

        theta = np.zeros(N)
        current_dose = 0.0

        while current_dose < target_dose:
            A, b = self._build_transport_matrix_sparse(N, dx, theta, alpha, beta, nu, self.AR)
            n = spsolve(A, b)

            available_sites = np.clip(1.0 - theta, 0.0, 1.0)
            d_theta_ald = available_sites * (1.0 - np.exp(-alpha * n * dose_step))
            d_theta_cvd = beta * n * dose_step
            theta = theta + d_theta_ald + d_theta_cvd
            current_dose += dose_step

        self.xi = xi
        self.theta = theta
        return xi, theta

    def evaluate_at(self, query_points: NDArray[np.float64]):
        """Interpolate coverage profile at arbitrary spatial points.

        Returns coverage values at specified points by linear interpolation
        of the solved profile.

        Parameters
        ----------
        query_points : np.ndarray
            Spatial points for evaluation, shape (M,), values in [0, 1].

        Returns
        -------
        np.ndarray
            Interpolated coverage values, shape (M,), values in [0, 1].

        Raises
        ------
        ValueError
            If solve_transient has not been called yet.
        """
        if self.theta is None or self.xi is None:
            raise ValueError("No profile solved yet.")
        return np.interp(query_points, self.xi, self.theta)


class PhysicsModel:
    """Unified interface for physics-based continuum models.

    Selects and runs appropriate continuum model variant based on active
    parameters. Routes to specialized solvers for different physical
    scenarios (desorption, CVD, or basic ALD).

    Attributes
    ----------
    AR : int
        Aspect ratio of the feature.
    N : int
        Number of spatial grid points for finite difference discretization.

    Examples
    --------
    >>> model = PhysicsModel(AR=10, N=500)
    >>> xi, theta = model.evaluate(
    ...     xi=np.linspace(0, 1, 100),
    ...     s0=0.8,
    ...     k=100.0
    ... )
    """

    def __init__(self, AR: int, N: int = 1000):
        """Initialize PhysicsModel.

        Parameters
        ----------
        AR : int
            Aspect ratio of the feature.
        N : int, optional
            Number of spatial grid points. Default 1000.
        """
        self.AR = AR
        self.N = N

    def evaluate(self, xi, **params):
        """Evaluate physics model at specified points and parameters.

        Dispatches to appropriate continuum solver (DoseBasedContinuum,
        DoseBasedContinuumDesorp, or DoseBasedContinuumCVD) based on
        which parameters are active in params.

        Parameters
        ----------
        xi : array-like
            Spatial evaluation points, shape (M,), values in [0, 1].
        **params : dict
            Parameter dictionary including:
            - 's0': Thermal adsorption sticking probability
            - 'k': Dimensionless dose parameter
            - 'r': (optional) Recombination probability, default 1e-20
            - 'd0': (optional) Desorption probability; if present, uses Desorp model
            - 's_CVD': (optional) CVD sticking probability; if present, uses CVD model

        Returns
        -------
        xi : np.ndarray
            Unchanged spatial evaluation points.
        theta : np.ndarray
            Interpolated coverage profile at xi, shape (M,), values in [0, 1].

        Raises
        ------
        NotImplementedError
            If both d0 and s_CVD are specified (concurrent desorp+CVD not supported).

        Examples
        --------
        >>> model = PhysicsModel(AR=10)
        >>> xi, theta = model.evaluate(
        ...     xi=np.array([0.0, 0.5, 1.0]),
        ...     s0=0.8,
        ...     d0=0.01,
        ...     k=50.0
        ... )
        >>> theta.shape
        (3,)
        """
        active = canonicalize_param_names(params.keys())
        xi = np.asarray(xi, dtype=float)

        if "d0" in active and "s_CVD" in active:
            raise NotImplementedError(
                "No bundled full physics model is available yet for simultaneous d0 and s_CVD."
            )

        if "d0" in active:
            sim = DoseBasedContinuumDesorp(
                sticking_prob=params["s0"],
                recombination_prob=params.get("r", 1e-20),
                desorption_prob=params["d0"],
                dim_dose=params["k"],
                AR=self.AR,
            )
        elif "s_CVD" in active:
            sim = DoseBasedContinuumCVD(
                sticking_prob=params["s0"],
                sticking_prob_cvd=params["s_CVD"],
                recombination_prob=params.get("r", 1e-20),
                dim_dose=params["k"],
                AR=self.AR,
            )
        else:
            sim = DoseBasedContinuum(
                sticking_prob=params["s0"],
                recombination_prob=params.get("r", 1e-20),
                dim_dose=params["k"],
                AR=self.AR,
            )

        sim.solve_transient(target_dose=params["k"], N=self.N)
        return xi, sim.evaluate_at(xi)
