"""Discrete image operators with zero normal forward differences at boundaries."""

from __future__ import annotations

import numpy as np


Array = np.ndarray


def forward_gradient(x: Array) -> Array:
    """Return forward horizontal/vertical differences as ``(H, W, 2)``.

    The final column/row is set to zero, corresponding to a zero outward
    normal difference.  ``adjoint_gradient`` is the exact algebraic adjoint.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {x.shape}")

    g = np.zeros((*x.shape, 2), dtype=np.float64)
    g[:, :-1, 0] = x[:, 1:] - x[:, :-1]
    g[:-1, :, 1] = x[1:, :] - x[:-1, :]
    return g


def adjoint_gradient(p: Array) -> Array:
    """Apply the adjoint ``D.T`` of :func:`forward_gradient`."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 3 or p.shape[-1] != 2:
        raise ValueError(f"expected shape (H, W, 2), got {p.shape}")

    out = np.zeros(p.shape[:2], dtype=np.float64)
    px = p[..., 0]
    py = p[..., 1]

    out[:, :-1] -= px[:, :-1]
    out[:, 1:] += px[:, :-1]
    out[:-1, :] -= py[:-1, :]
    out[1:, :] += py[:-1, :]
    return out


def check_adjoint(shape: tuple[int, int] = (11, 13), seed: int = 0) -> float:
    """Return relative error in ``<Dx,p> = <x,D.T p>``."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=shape)
    p = rng.normal(size=(*shape, 2))
    lhs = float(np.vdot(forward_gradient(x), p))
    rhs = float(np.vdot(x, adjoint_gradient(p)))
    return abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs))

