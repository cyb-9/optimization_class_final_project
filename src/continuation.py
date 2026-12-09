"""Direct, convex-warm-start, and continuation solution strategies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import InterpolatedModel, LogGradientModel, SmoothTVModel
from .solvers import OptimizeResult, gradient_descent_armijo


@dataclass
class StrategyResult:
    name: str
    x: np.ndarray
    final_result: OptimizeResult
    stages: list[tuple[float | str, OptimizeResult]]

    @property
    def total_seconds(self) -> float:
        return float(sum(result.elapsed_seconds for _, result in self.stages))

    @property
    def total_iterations(self) -> int:
        return int(sum(result.nit for _, result in self.stages))


def solve_direct(
    nonconvex: LogGradientModel,
    x0: np.ndarray,
    solver_options: dict,
) -> StrategyResult:
    result = gradient_descent_armijo(nonconvex, x0, **solver_options)
    return StrategyResult("N-direct", result.x, result, [(1.0, result)])


def solve_warm_start(
    convex: SmoothTVModel,
    nonconvex: LogGradientModel,
    x0: np.ndarray,
    solver_options: dict,
) -> StrategyResult:
    convex_result = gradient_descent_armijo(convex, x0, **solver_options)
    final_result = gradient_descent_armijo(nonconvex, convex_result.x, **solver_options)
    stages = [("convex", convex_result), (1.0, final_result)]
    return StrategyResult("N-warm", final_result.x, final_result, stages)


def solve_continuation(
    convex: SmoothTVModel,
    nonconvex: LogGradientModel,
    x0: np.ndarray,
    t_schedule: list[float],
    solver_options: dict,
) -> StrategyResult:
    """Solve a sequence of ``(1-t) F_C + t F_N`` objectives.

    The schedule must begin at zero and end at one.  Every stage starts from
    the previous stage's solution, while the final stage is exactly ``F_N``.
    """
    if len(t_schedule) < 2 or t_schedule[0] != 0.0 or t_schedule[-1] != 1.0:
        raise ValueError("t_schedule must start at 0.0 and end at 1.0")
    if any(b <= a for a, b in zip(t_schedule, t_schedule[1:])):
        raise ValueError("t_schedule must be strictly increasing")

    current = np.asarray(x0, dtype=np.float64).copy()
    stages: list[tuple[float | str, OptimizeResult]] = []
    for t in t_schedule:
        if t == 0.0:
            model = convex
        elif t == 1.0:
            model = nonconvex
        else:
            model = InterpolatedModel(convex, nonconvex, t)
        result = gradient_descent_armijo(model, current, **solver_options)
        stages.append((t, result))
        current = result.x
    return StrategyResult("N-cont", current, stages[-1][1], stages)

