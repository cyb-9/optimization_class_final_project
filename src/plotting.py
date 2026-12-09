"""Plotting utilities for experiment diagnostics and presentation figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_image_grid(
    images: list[tuple[str, np.ndarray]],
    path: str | Path,
    *,
    columns: int = 4,
) -> None:
    rows = int(np.ceil(len(images) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.2 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, (title, image) in zip(axes.ravel(), images):
        axis.imshow(np.clip(image, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.axis("off")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_profiles(
    images: list[tuple[str, np.ndarray]],
    row: int,
    path: str | Path,
) -> None:
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for label, image in images:
        axis.plot(image[row, :], label=label, linewidth=1.6)
    axis.set_xlabel("column")
    axis.set_ylabel("gray value")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

