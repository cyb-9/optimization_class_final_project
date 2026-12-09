"""Experiment C: direct solve, convex warm start, and multistage continuation."""

from __future__ import annotations

import argparse

from experiments.common import (
    build_models,
    experiment_seed,
    load_mechanism_images,
    output_root,
    read_config,
    solver_options,
)
from src.continuation import solve_continuation, solve_direct, solve_warm_start
from src.data import add_gaussian_noise
from src.io_utils import save_json, save_table
from src.metrics import quality_record
from src.plotting import save_image_grid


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
    stage_rows = []
    output = output_root(config)
    for image_index, (name, (source, clean)) in enumerate(images.items()):
        for sigma_index, sigma in enumerate(sigmas):
            seed = experiment_seed(config["seed"], image_index, sigma_index, 0)
            noisy = add_gaussian_noise(clean, sigma, seed)
            convex, nonconvex = build_models(noisy, config, sigma)
            strategies = [
                solve_direct(nonconvex, noisy, options),
                solve_warm_start(convex, nonconvex, noisy, options),
                solve_continuation(
                    convex,
                    nonconvex,
                    noisy,
                    config["continuation"]["t_schedule"],
                    options,
                ),
            ]
            for strategy in strategies:
                result = strategy.final_result
                rows.append(
                    {
                        "image": name,
                        "image_source": source,
                        "sigma": sigma,
                        "seed": seed,
                        "strategy": strategy.name,
                        "final_objective_fn": result.objective,
                        "final_grad_inf": result.grad_inf,
                        "final_status": result.status,
                        "total_iterations": strategy.total_iterations,
                        "total_seconds": strategy.total_seconds,
                        **quality_record(clean, strategy.x),
                    }
                )
                for stage_index, (stage, stage_result) in enumerate(strategy.stages):
                    final_fn_value, _ = nonconvex.value_grad(stage_result.x)
                    stage_rows.append(
                        {
                            "image": name,
                            "image_source": source,
                            "sigma": sigma,
                            "seed": seed,
                            "strategy": strategy.name,
                            "stage_index": stage_index,
                            "stage": stage,
                            "stage_objective": stage_result.objective,
                            "final_fn_evaluated_at_stage_solution": final_fn_value,
                            "status": stage_result.status,
                            "iterations": stage_result.nit,
                            "seconds": stage_result.elapsed_seconds,
                        }
                    )
            save_image_grid(
                [("clean", clean), ("noisy", noisy)]
                + [(item.name, item.x) for item in strategies],
                output / "figures" / f"exp_c_{name}_sigma_{sigma:.2f}.png",
                columns=5,
            )

    save_table(rows, output / "tables" / "exp_c_continuation.csv")
    save_table(stage_rows, output / "tables" / "exp_c_stages.csv")
    save_json(
        {
            "status": "completed",
            "images": list(images),
            "sigmas": sigmas,
            "rows": len(rows),
        },
        output / "raw" / "exp_c_summary.json",
    )


if __name__ == "__main__":
    main()

