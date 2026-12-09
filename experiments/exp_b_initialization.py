"""Experiment B: sensitivity of one fixed nonconvex problem to initialization."""

from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter

from experiments.common import (
    build_models,
    experiment_seed,
    load_mechanism_images,
    output_root,
    read_config,
    solver_options,
)
from src.data import add_gaussian_noise
from src.io_utils import save_json, save_table
from src.metrics import normalized_solution_distance, quality_record
from src.plotting import save_image_grid
from src.solvers import gradient_descent_armijo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final_experiment.json")
    parser.add_argument("--sigma", type=float, default=None)
    args = parser.parse_args()
    config = read_config(args.config)
    images = load_mechanism_images(config)
    sigmas = [args.sigma] if args.sigma is not None else config.get("mechanism_sigmas", [0.06])
    options = solver_options(config)
    rows = []
    pair_rows = []

    output = output_root(config)
    for image_index, (name, (source, clean)) in enumerate(images.items()):
        for sigma_index, sigma in enumerate(sigmas):
            seed = experiment_seed(config["seed"], image_index, sigma_index, 0)
            noisy = add_gaussian_noise(clean, sigma, seed)
            convex, nonconvex = build_models(noisy, config, sigma)
            convex_result = gradient_descent_armijo(convex, noisy, **options)
            rng = np.random.default_rng(seed + 99)
            initializations = {
                "noisy": noisy,
                "light_blur": gaussian_filter(noisy, sigma=1.0, mode="reflect"),
                "convex_solution": convex_result.x,
                "convex_plus_0.01": convex_result.x + 0.01 * rng.normal(size=clean.shape),
                "convex_plus_0.02": convex_result.x + 0.02 * rng.normal(size=clean.shape),
            }
            results = {
                label: gradient_descent_armijo(nonconvex, x0, **options)
                for label, x0 in initializations.items()
            }
            for label, result in results.items():
                rows.append(
                    {
                        "image": name,
                        "image_source": source,
                        "sigma": sigma,
                        "seed": seed,
                        "initialization": label,
                        "final_objective_fn": result.objective,
                        "grad_inf": result.grad_inf,
                        "status": result.status,
                        "iterations": result.nit,
                        "seconds": result.elapsed_seconds,
                        **quality_record(clean, result.x),
                    }
                )
            pair_rows.extend(
                {
                    "image": name,
                    "image_source": source,
                    "sigma": sigma,
                    "seed": seed,
                    "initialization_a": a,
                    "initialization_b": b,
                    "normalized_solution_distance": normalized_solution_distance(results[a].x, results[b].x),
                    "absolute_objective_difference": abs(results[a].objective - results[b].objective),
                }
                for a, b in combinations(results, 2)
            )
            save_image_grid(
                [("clean", clean), ("noisy", noisy)]
                + [(label, result.x) for label, result in results.items()],
                output / "figures" / f"exp_b_{name}_sigma_{sigma:.2f}.png",
                columns=4,
            )

    save_table(rows, output / "tables" / "exp_b_initialization.csv")
    save_table(pair_rows, output / "tables" / "exp_b_pairwise_distances.csv")
    save_json(
        {
            "status": "completed",
            "images": list(images),
            "sigmas": sigmas,
            "rows": len(rows),
        },
        output / "raw" / "exp_b_summary.json",
    )


if __name__ == "__main__":
    main()

