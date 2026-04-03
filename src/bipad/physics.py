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
    def __init__(self, sticking_prob: float, recombination_prob: float, dim_dose: float, AR: int):
        self.sticking_prob = sticking_prob
        self.recombination_prob = recombination_prob
        self.dim_dose = dim_dose
        self.AR = AR
        self.xi: Optional[NDArray[np.float64]] = None
        self.theta: Optional[NDArray[np.float64]] = None

    def _build_transport_matrix_sparse(self, N, dx, theta, alpha, nu, AR):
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
        if self.theta is None or self.xi is None:
            raise ValueError("No profile solved yet.")
        return np.interp(query_points, self.xi, self.theta)


class DoseBasedContinuumDesorp:
    def __init__(
        self,
        sticking_prob: float,
        recombination_prob: float,
        desorption_prob: float,
        dim_dose: float,
        AR: int,
    ):
        self.sticking_prob = sticking_prob
        self.recombination_prob = recombination_prob
        self.desorption_prob = desorption_prob
        self.dim_dose = dim_dose
        self.AR = AR
        self.xi: Optional[NDArray[np.float64]] = None
        self.theta: Optional[NDArray[np.float64]] = None

    def _build_transport_matrix_sparse(self, N, dx, theta, alpha, nu, AR):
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
        if self.theta is None or self.xi is None:
            raise ValueError("No profile solved yet.")
        return np.interp(query_points, self.xi, self.theta)


class DoseBasedContinuumCVD:
    def __init__(
        self,
        sticking_prob: float,
        sticking_prob_cvd: float,
        recombination_prob: float,
        dim_dose: float,
        AR: int,
    ):
        self.sticking_prob = sticking_prob
        self.sticking_prob_cvd = sticking_prob_cvd
        self.recombination_prob = recombination_prob
        self.dim_dose = dim_dose
        self.AR = AR
        self.xi: Optional[NDArray[np.float64]] = None
        self.theta: Optional[NDArray[np.float64]] = None

    def _build_transport_matrix_sparse(self, N, dx, theta, alpha, beta, nu, AR):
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
        if self.theta is None or self.xi is None:
            raise ValueError("No profile solved yet.")
        return np.interp(query_points, self.xi, self.theta)


class PhysicsModel:
    def __init__(self, AR: int, N: int = 1000):
        self.AR = AR
        self.N = N

    def evaluate(self, xi, **params):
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

