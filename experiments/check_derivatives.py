"""Finite-difference checks for gradients, Hessian-vector products, and D.T."""

from __future__ import annotations

import argparse

import numpy as np

from experiments.common import build_models, output_root, read_config
from src.data import add_gaussian_noise, piecewise_constant_image
from src.io_utils import environment_record, save_json, save_table
from src.operators import check_adjoint


def check_model(name, model, x, direction, steps):
    direction = direction / np.linalg.norm(direction)
    value, gradient = model.value_grad(x)
    hv = model.hess_vec(x, direction)
    rows = []
    for h in steps:
        fp, _ = model.value_grad(x + h * direction)
        fm, _ = model.value_grad(x - h * direction)
        directional_fd = (fp - fm) / (2.0 * h)
        directional_exact = float(np.vdot(gradient, direction))

        _, gp = model.value_grad(x + h * direction)
        _, gm = model.value_grad(x - h * direction)
        hv_fd = (gp - gm) / (2.0 * h)
        grad_error = abs(directional_fd - directional_exact) / max(1.0, abs(directional_exact))
        hv_error = np.linalg.norm((hv_fd - hv).ravel()) / max(1.0, np.linalg.norm(hv.ravel()))
        rows.append(
            {
                "model": name,
                "h": float(h),
                "directional_fd": float(directional_fd),
                "directional_exact": directional_exact,
                "gradient_relative_error": float(grad_error),
                "hvp_relative_error": float(hv_error),
                "base_objective": float(value),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.json")
    args = parser.parse_args()
    config = read_config(args.config)

    size = int(config["image_size"])
    sigma = float(config["noise_sigmas"][0])
    seed = int(config["seed"])
    clean = piecewise_constant_image(size)
    noisy = add_gaussian_noise(clean, sigma, seed)
    convex, nonconvex = build_models(noisy, config, sigma)

    rng = np.random.default_rng(seed + 1)
    x = noisy + 0.02 * rng.normal(size=noisy.shape)
    direction = rng.normal(size=noisy.shape)
    steps = 10.0 ** np.arange(-1, -8, -1, dtype=np.float64)
    rows = check_model("smooth_tv", convex, x, direction, steps)
    rows += check_model("log_gradient", nonconvex, x, direction, steps)

    adjoint_error = check_adjoint((size, size), seed)
    output = output_root(config)
    save_table(rows, output / "tables" / "derivative_check.csv")
    summary = {
        "status": "passed" if adjoint_error < 1e-11 else "failed",
        "adjoint_relative_error": adjoint_error,
        "best_gradient_relative_error": {
            name: min(row["gradient_relative_error"] for row in rows if row["model"] == name)
            for name in ("smooth_tv", "log_gradient")
        },
        "best_hvp_relative_error": {
            name: min(row["hvp_relative_error"] for row in rows if row["model"] == name)
            for name in ("smooth_tv", "log_gradient")
        },
        "environment": environment_record(),
    }
    save_json(summary, output / "raw" / "derivative_check_summary.json")
    print(summary)


if __name__ == "__main__":
    main()

