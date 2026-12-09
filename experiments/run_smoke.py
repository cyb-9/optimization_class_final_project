"""Run one compact end-to-end experiment and save reproducible artifacts."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from experiments.common import ROOT, build_models, output_root, read_config, solver_options
from src.continuation import solve_continuation, solve_direct, solve_warm_start
from src.data import add_gaussian_noise, piecewise_constant_image
from src.io_utils import environment_record, save_json, save_table
from src.metrics import quality_record
from src.plotting import save_image_grid, save_profiles
from src.solvers import gradient_descent_armijo


def result_row(method, reference, result, total_seconds=None, total_iterations=None):
    row = {
        "method": method,
        "objective": result.objective,
        "grad_inf": result.grad_inf,
        "status": result.status,
        "iterations": result.nit if total_iterations is None else total_iterations,
        "seconds": result.elapsed_seconds if total_seconds is None else total_seconds,
    }
    row.update(quality_record(reference, result.x))
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.json")
    args = parser.parse_args()
    config = read_config(args.config)
    started = perf_counter()

    size = int(config["image_size"])
    sigma = float(config["noise_sigmas"][0])
    seed = int(config["seed"])
    clean = piecewise_constant_image(size)
    noisy = add_gaussian_noise(clean, sigma, seed)
    convex, nonconvex = build_models(noisy, config, sigma)
    options = solver_options(config)

    convex_result = gradient_descent_armijo(convex, noisy, **options)
    direct = solve_direct(nonconvex, noisy, options)
    warm = solve_warm_start(convex, nonconvex, noisy, options)
    continuation = solve_continuation(
        convex, nonconvex, noisy, config["continuation"]["t_schedule"], options
    )

    rows = [result_row("noisy", clean, type("Noisy", (), {
        "objective": float("nan"), "grad_inf": float("nan"), "status": "input",
        "nit": 0, "elapsed_seconds": 0.0, "x": noisy
    })())]
    rows.append(result_row("convex_tv", clean, convex_result))
    for strategy in (direct, warm, continuation):
        rows.append(
            result_row(
                strategy.name,
                clean,
                strategy.final_result,
                strategy.total_seconds,
                strategy.total_iterations,
            )
        )

    output = output_root(config)
    output_relative = output.relative_to(ROOT).as_posix()
    save_table(rows, output / "tables" / "smoke_metrics.csv")
    np.savez_compressed(
        output / "raw" / "smoke_outputs.npz",
        clean=clean,
        noisy=noisy,
        convex=convex_result.x,
        direct=direct.x,
        warm=warm.x,
        continuation=continuation.x,
    )
    images = [
        ("clean", clean),
        ("noisy", noisy),
        ("convex TV", convex_result.x),
        ("nonconvex direct", direct.x),
        ("nonconvex warm", warm.x),
        ("nonconvex continuation", continuation.x),
    ]
    save_image_grid(images, output / "figures" / "smoke_reconstructions.png", columns=3)
    save_profiles(images, size // 2, output / "figures" / "smoke_edge_profiles.png")

    warnings = []
    for row in rows[1:]:
        if row["status"] != "converged":
            warnings.append(f"{row['method']} ended with status={row['status']}")
    summary = {
        "status": "completed_with_warnings" if warnings else "completed",
        "seed": seed,
        "image_size": size,
        "noise_sigma": sigma,
        "methods": ["smooth_tv", "log_gradient"],
        "strategies": ["N-direct", "N-warm", "N-cont"],
        "metrics_file": f"{output_relative}/tables/smoke_metrics.csv",
        "figure_files": [
            f"{output_relative}/figures/smoke_reconstructions.png",
            f"{output_relative}/figures/smoke_edge_profiles.png",
        ],
        "warnings": warnings,
        "elapsed_seconds": perf_counter() - started,
        "environment": environment_record(),
    }
    save_json(summary, output / "run_summary.json")
    print(summary)


if __name__ == "__main__":
    main()

