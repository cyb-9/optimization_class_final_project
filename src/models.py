"""Smooth convex-TV and nonconvex log-gradient denoising objectives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .operators import adjoint_gradient, forward_gradient


Array = np.ndarray


class Objective(Protocol):
    shape: tuple[int, int]

    def value_grad(self, x: Array) -> tuple[float, Array]: ...

    def hess_vec(self, x: Array, v: Array) -> Array: ...


def _as_image(x: Array, shape: tuple[int, int]) -> Array:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape == shape:
        return arr
    if arr.size == shape[0] * shape[1]:
        return arr.reshape(shape)
    raise ValueError(f"expected image shape {shape}, got {arr.shape}")


@dataclass(frozen=True)
class SmoothTVModel:
    """Smoothed isotropic total-variation denoising model."""

    y: Array
    lam: float
    delta: float = 1e-3

    def __post_init__(self) -> None:
        y = np.asarray(self.y, dtype=np.float64)
        if y.ndim != 2:
            raise ValueError("y must be a 2-D grayscale image")
        if self.lam < 0 or self.delta <= 0:
            raise ValueError("lam must be nonnegative and delta must be positive")
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "shape", y.shape)

    def value_grad(self, x: Array) -> tuple[float, Array]:
        x = _as_image(x, self.shape)
        residual = x - self.y
        g = forward_gradient(x)
        scale = np.sqrt(np.sum(g * g, axis=2) + self.delta**2)
        value = 0.5 * float(np.vdot(residual, residual))
        value += self.lam * float(np.sum(scale - self.delta))
        grad = residual + self.lam * adjoint_gradient(g / scale[..., None])
        return value, grad

    def hess_vec(self, x: Array, v: Array) -> Array:
        x = _as_image(x, self.shape)
        v = _as_image(v, self.shape)
        g = forward_gradient(x)
        dv = forward_gradient(v)
        scale = np.sqrt(np.sum(g * g, axis=2) + self.delta**2)
        inner = np.sum(g * dv, axis=2)
        weighted = dv / scale[..., None]
        weighted -= g * (inner / scale**3)[..., None]
        return v + self.lam * adjoint_gradient(weighted)


@dataclass(frozen=True)
class LogGradientModel:
    """Nonconvex log-gradient regularized denoising model."""

    y: Array
    lam: float
    epsilon: float

    def __post_init__(self) -> None:
        y = np.asarray(self.y, dtype=np.float64)
        if y.ndim != 2:
            raise ValueError("y must be a 2-D grayscale image")
        if self.lam < 0 or self.epsilon <= 0:
            raise ValueError("lam must be nonnegative and epsilon must be positive")
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "shape", y.shape)

    def value_grad(self, x: Array) -> tuple[float, Array]:
        x = _as_image(x, self.shape)
        residual = x - self.y
        g = forward_gradient(x)
        radius2 = np.sum(g * g, axis=2)
        denom = self.epsilon**2 + radius2
        value = 0.5 * float(np.vdot(residual, residual))
        value += self.lam * float(np.sum(np.log1p(radius2 / self.epsilon**2)))
        grad = residual + self.lam * adjoint_gradient(2.0 * g / denom[..., None])
        return value, grad

    def hess_vec(self, x: Array, v: Array) -> Array:
        x = _as_image(x, self.shape)
        v = _as_image(v, self.shape)
        g = forward_gradient(x)
        dv = forward_gradient(v)
        radius2 = np.sum(g * g, axis=2)
        denom = self.epsilon**2 + radius2
        inner = np.sum(g * dv, axis=2)
        weighted = 2.0 * dv / denom[..., None]
        weighted -= 4.0 * g * (inner / denom**2)[..., None]
        return v + self.lam * adjoint_gradient(weighted)


@dataclass(frozen=True)
class InterpolatedModel:
    """Continuation model ``(1-t) F_C + t F_N``."""

    convex: SmoothTVModel
    nonconvex: LogGradientModel
    t: float

    def __post_init__(self) -> None:
        if self.convex.shape != self.nonconvex.shape:
            raise ValueError("the two models must use images of the same shape")
        if not 0.0 <= self.t <= 1.0:
            raise ValueError("t must lie in [0, 1]")
        object.__setattr__(self, "shape", self.convex.shape)

    def value_grad(self, x: Array) -> tuple[float, Array]:
        fc, gc = self.convex.value_grad(x)
        fn, gn = self.nonconvex.value_grad(x)
        return (1.0 - self.t) * fc + self.t * fn, (1.0 - self.t) * gc + self.t * gn

    def hess_vec(self, x: Array, v: Array) -> Array:
        return (1.0 - self.t) * self.convex.hess_vec(x, v) + self.t * self.nonconvex.hess_vec(x, v)

