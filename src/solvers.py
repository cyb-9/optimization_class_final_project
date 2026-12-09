"""Optimization algorithms used in the experiments."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .models import Objective


Array = np.ndarray


@dataclass
class OptimizeResult:
    x: Array
    objective: float
    grad_inf: float
    nit: int
    nfev: int
    status: str
    elapsed_seconds: float
    history: list[dict[str, float | int]]

    @property
    def converged(self) -> bool:
        return self.status == "converged"


def _armijo_search(
    model: Objective,
    x: Array,
    value: float,
    grad: Array,
    direction: Array,
    *,
    alpha0: float,
    rho: float,
    c1: float,
    max_backtracks: int,
) -> tuple[Array, float, Array, float, int, int] | None:
    directional_derivative = float(np.vdot(grad, direction))
    if not np.isfinite(directional_derivative) or directional_derivative >= 0.0:
        return None

    alpha = alpha0
    for backtracks in range(max_backtracks + 1):
        candidate = x + alpha * direction
        new_value, new_grad = model.value_grad(candidate)
        if np.isfinite(new_value) and new_value <= value + c1 * alpha * directional_derivative:
            return candidate, new_value, new_grad, alpha, backtracks, backtracks + 1
        alpha *= rho
    return None


def gradient_descent_armijo(
    model: Objective,
    x0: Array,
    *,
    max_iter: int = 3000,
    grad_tol: float = 1e-5,
    alpha0: float = 1.0,
    rho: float = 0.5,
    c1: float = 1e-4,
    max_backtracks: int = 40,
    history_every: int = 1,
) -> OptimizeResult:
    """Gradient descent with Armijo backtracking and explicit status codes."""
    start = perf_counter()
    x = np.asarray(x0, dtype=np.float64).reshape(model.shape).copy()
    value, grad = model.value_grad(x)
    nfev = 1
    history: list[dict[str, float | int]] = []
    status = "max_iter"
    nit = 0

    for k in range(max_iter + 1):
        grad_inf = float(np.linalg.norm(grad.ravel(), ord=np.inf))
        if k % history_every == 0 or k == max_iter:
            history.append(
                {
                    "iteration": k,
                    "objective": float(value),
                    "grad_inf": grad_inf,
                    "step_size": 0.0,
                    "backtracks": 0,
                }
            )
        if not np.isfinite(value) or not np.all(np.isfinite(grad)):
            status = "numerical_error"
            nit = k
            break
        if grad_inf <= grad_tol:
            status = "converged"
            nit = k
            break
        if k == max_iter:
            nit = k
            break

        search = _armijo_search(
            model,
            x,
            value,
            grad,
            -grad,
            alpha0=alpha0,
            rho=rho,
            c1=c1,
            max_backtracks=max_backtracks,
        )
        if search is None:
            status = "line_search_failed"
            nit = k
            break
        x, value, grad, alpha, backtracks, evaluations = search
        nfev += evaluations
        nit = k + 1
        history[-1]["step_size"] = float(alpha)
        history[-1]["backtracks"] = int(backtracks)

    return OptimizeResult(
        x=x,
        objective=float(value),
        grad_inf=float(np.linalg.norm(grad.ravel(), ord=np.inf)),
        nit=nit,
        nfev=nfev,
        status=status,
        elapsed_seconds=perf_counter() - start,
        history=history,
    )


def explicit_hessian(model: Objective, x: Array, *, max_variables: int = 1600) -> Array:
    """Construct a dense Hessian from Hessian-vector products for small images."""
    n = int(np.prod(model.shape))
    if n > max_variables:
        raise ValueError(
            f"dense Hessian requested for {n} variables; limit is {max_variables}. "
            "Use this routine only for small-image diagnostics."
        )
    hessian = np.empty((n, n), dtype=np.float64)
    basis = np.zeros(n, dtype=np.float64)
    for j in range(n):
        basis[j] = 1.0
        hessian[:, j] = model.hess_vec(x, basis.reshape(model.shape)).ravel()
        basis[j] = 0.0
    return 0.5 * (hessian + hessian.T)


def modified_newton(
    model: Objective,
    x0: Array,
    *,
    max_iter: int = 100,
    grad_tol: float = 1e-5,
    min_eigenvalue: float = 1e-4,
    alpha0: float = 1.0,
    rho: float = 0.5,
    c1: float = 1e-4,
    max_backtracks: int = 40,
    max_variables: int = 1600,
) -> OptimizeResult:
    """Dense modified Newton method intended only for 16x16/32x32 studies."""
    start = perf_counter()
    x = np.asarray(x0, dtype=np.float64).reshape(model.shape).copy()
    value, grad = model.value_grad(x)
    nfev = 1
    history: list[dict[str, float | int]] = []
    status = "max_iter"
    nit = 0

    for k in range(max_iter + 1):
        grad_inf = float(np.linalg.norm(grad.ravel(), ord=np.inf))
        row: dict[str, float | int] = {
            "iteration": k,
            "objective": float(value),
            "grad_inf": grad_inf,
            "step_size": 0.0,
            "backtracks": 0,
            "hessian_min_eigenvalue": np.nan,
            "shift": np.nan,
        }
        history.append(row)
        if grad_inf <= grad_tol:
            status = "converged"
            nit = k
            break
        if k == max_iter:
            nit = k
            break

        hessian = explicit_hessian(model, x, max_variables=max_variables)
        eig_min = float(np.linalg.eigvalsh(hessian)[0])
        shift = max(0.0, min_eigenvalue - eig_min)
        direction = np.linalg.solve(
            hessian + shift * np.eye(hessian.shape[0]), -grad.ravel()
        ).reshape(model.shape)
        if float(np.vdot(grad, direction)) >= 0.0:
            direction = -grad

        row["hessian_min_eigenvalue"] = eig_min
        row["shift"] = shift
        search = _armijo_search(
            model,
            x,
            value,
            grad,
            direction,
            alpha0=alpha0,
            rho=rho,
            c1=c1,
            max_backtracks=max_backtracks,
        )
        if search is None:
            status = "line_search_failed"
            nit = k
            break
        x, value, grad, alpha, backtracks, evaluations = search
        nfev += evaluations
        nit = k + 1
        row["step_size"] = float(alpha)
        row["backtracks"] = int(backtracks)

    return OptimizeResult(
        x=x,
        objective=float(value),
        grad_inf=float(np.linalg.norm(grad.ravel(), ord=np.inf)),
        nit=nit,
        nfev=nfev,
        status=status,
        elapsed_seconds=perf_counter() - start,
        history=history,
    )

