"""Image-quality and solution-difference metrics."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


Array = np.ndarray


def mse(reference: Array, estimate: Array) -> float:
    diff = np.asarray(reference, dtype=np.float64) - np.asarray(estimate, dtype=np.float64)
    return float(np.mean(diff * diff))


def psnr(reference: Array, estimate: Array, data_range: float = 1.0) -> float:
    error = mse(reference, estimate)
    if error == 0.0:
        return float("inf")
    return float(10.0 * np.log10(data_range**2 / error))


def ssim(reference: Array, estimate: Array, data_range: float = 1.0) -> float:
    """Compute a Gaussian-window SSIM for 2-D grayscale floating images.

    This implementation keeps the project runnable without scikit-image.  If
    scikit-image is installed, its official implementation can be substituted
    directly; both must be called with ``data_range=1.0`` in this project.
    """
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("SSIM expects two 2-D images of the same shape")

    k1, k2 = 0.01, 0.03
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    mu_x = gaussian_filter(x, sigma=1.5, mode="reflect")
    mu_y = gaussian_filter(y, sigma=1.5, mode="reflect")
    sigma_x = gaussian_filter(x * x, sigma=1.5, mode="reflect") - mu_x * mu_x
    sigma_y = gaussian_filter(y * y, sigma=1.5, mode="reflect") - mu_y * mu_y
    sigma_xy = gaussian_filter(x * y, sigma=1.5, mode="reflect") - mu_x * mu_y
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return float(np.mean(numerator / np.maximum(denominator, np.finfo(float).eps)))


def normalized_solution_distance(a: Array, b: Array) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm((a - b).ravel()) / np.sqrt(a.size))


def quality_record(reference: Array, estimate: Array) -> dict[str, float]:
    return {
        "psnr": psnr(reference, estimate, data_range=1.0),
        "ssim": ssim(reference, estimate, data_range=1.0),
        "estimate_min": float(np.min(estimate)),
        "estimate_max": float(np.max(estimate)),
    }

