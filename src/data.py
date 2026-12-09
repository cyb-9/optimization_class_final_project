"""Dataset preparation, synthetic images, and reproducible noise generation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


Array = np.ndarray
SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def normalize_unit_interval(image: Array) -> Array:
    image = np.asarray(image, dtype=np.float64)
    lo = float(np.min(image))
    hi = float(np.max(image))
    if hi <= lo:
        return np.zeros_like(image)
    return (image - lo) / (hi - lo)


def load_grayscale(path: str | Path, size: int | tuple[int, int]) -> Array:
    """Load an image as float64 grayscale in [0, 1] and resize it."""
    if isinstance(size, int):
        size = (size, size)
    with Image.open(path) as image:
        image = image.convert("L")
        image = image.resize((size[1], size[0]), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float64) / 255.0


def discover_images(directory: str | Path) -> list[Path]:
    directory = Path(directory)
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def piecewise_constant_image(size: int = 128) -> Array:
    yy, xx = np.mgrid[0:size, 0:size]
    image = np.full((size, size), 0.12, dtype=np.float64)
    image[(xx > 0.12 * size) & (xx < 0.48 * size) & (yy > 0.15 * size) & (yy < 0.55 * size)] = 0.72
    circle = (xx - 0.68 * size) ** 2 + (yy - 0.35 * size) ** 2 < (0.18 * size) ** 2
    image[circle] = 0.95
    image[(xx > 0.38 * size) & (xx < 0.88 * size) & (yy > 0.68 * size) & (yy < 0.86 * size)] = 0.42
    return image


def ramp_step_image(size: int = 128) -> Array:
    x = np.linspace(0.08, 0.55, size, dtype=np.float64)
    image = np.repeat(x[None, :], size, axis=0)
    image[:, size // 2 :] += 0.32
    yy = np.linspace(0.0, 1.0, size)[:, None]
    image += 0.04 * np.sin(4.0 * np.pi * yy)
    return np.clip(image, 0.0, 1.0)


def synthetic_dataset(size: int = 128) -> dict[str, Array]:
    return {
        "piecewise": piecewise_constant_image(size),
        "ramp_step": ramp_step_image(size),
    }


def add_gaussian_noise(clean: Array, sigma: float, seed: int) -> Array:
    """Add Gaussian noise without clipping, preserving the stated noise model."""
    rng = np.random.default_rng(seed)
    return np.asarray(clean, dtype=np.float64) + rng.normal(0.0, sigma, clean.shape)


def load_project_dataset(raw_dir: str | Path, size: int, include_synthetic: bool = True) -> dict[str, Array]:
    images = synthetic_dataset(size) if include_synthetic else {}
    for path in discover_images(raw_dir):
        key = path.stem
        if key in images:
            key = f"raw_{key}"
        images[key] = load_grayscale(path, size)
    return images


def load_named_images(
    directory: str | Path,
    filenames: Iterable[str],
    size: int,
) -> dict[str, Array]:
    """Load an explicit, ordered image list and fail on a missing file."""
    directory = Path(directory)
    images: dict[str, Array] = {}
    for filename in filenames:
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"configured image does not exist: {path}")
        key = path.stem
        if key in images:
            raise ValueError(f"duplicate image stem in split: {key}")
        images[key] = load_grayscale(path, size)
    if not images:
        raise ValueError(f"no images configured for {directory}")
    return images


def combine_datasets(
    *datasets: tuple[str, dict[str, Array]],
) -> dict[str, tuple[str, Array]]:
    """Combine datasets while retaining an explicit source label."""
    combined: dict[str, tuple[str, Array]] = {}
    for source, images in datasets:
        for name, image in images.items():
            if name in combined:
                raise ValueError(f"duplicate image name across datasets: {name}")
            combined[name] = (source, image)
    return combined

