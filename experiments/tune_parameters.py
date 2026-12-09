"""Select model parameters on validation images only, separately by noise level."""

from __future__ import annotations

import argparse
from itertools import product

import numpy as np

from experiments.common import (
    ROOT,
    experiment_seed,
    output_root,
    read_config,
    read_data_split,
    solver_options,
)
from src.data import add_gaussian_noise, load_named_images
from src.io_utils import save_json, save_table
from src.metrics import quality_record
from src.models import LogGradientModel, SmoothTVModel
from src.solvers import gradient_descent_armijo


def evaluate_candidate(model_name, candidate, images, sigma, sigma_index, config, options):
    records = []
    repeats = int(config.get("parameter_tuning_repeats", 1))
    for image_index, (image_name, clean) in enumerate(images.items()):
        for repeat in range(repeats):
            seed = experiment_seed(config["seed"], image_index, sigma_index, repeat)
            noisy = add_gaussian_noise(clean, sigma, seed)
            if model_name == "convex_tv":
                model = SmoothTVModel(noisy, lam=candidate["lambda_c"], delta=candidate["delta"])
            else:
                model = LogGradientModel(
                    noisy, lam=candidate["lambda_n"], epsilon=candidate["epsilon"]
                )
            result = gradient_descent_armijo(model, noisy, **options)
            records.append(
                {
                    "model": model_name,
                    "image": image_name,
                    "sigma": sigma,
                    "repeat": repeat,
                    "seed": seed,
                    **candidate,
                    "status": result.status,
                    "iterations": result.nit,
                    "seconds": result.elapsed_seconds,
                    **quality_record(clean, result.x),
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final_experiment.json")
    args = parser.parse_args()
    config = read_config(args.config)
    split = read_data_split(config)
    images = load_named_images(
        ROOT / config.get("validation_data_dir", "data/raw/validation"),
        split["validation"],
        int(config["image_size"]),
    )
    options = solver_options(config)
    grid = config["parameter_grid"]
    delta = float(config["model_parameters"]["delta"])
    rows = []
    selected = {}

    for sigma_index, sigma in enumerate(config["noise_sigmas"]):
        convex_candidates = [{"lambda_c": value, "delta": delta} for value in grid["lambda_c"]]
        nonconvex_candidates = [
            {"lambda_n": lam, "epsilon": epsilon}
            for lam, epsilon in product(grid["lambda_n"], grid["epsilon"])
        ]
        sigma_rows = []
        for candidate in convex_candidates:
            sigma_rows += evaluate_candidate(
                "convex_tv", candidate, images, sigma, sigma_index, config, options
            )
        for candidate in nonconvex_candidates:
            sigma_rows += evaluate_candidate(
                "log_gradient", candidate, images, sigma, sigma_index, config, options
            )
        rows += sigma_rows

        selected[f"{sigma:.2f}"] = {}
        for model_name in ("convex_tv", "log_gradient"):
            candidates = [row for row in sigma_rows if row["model"] == model_name]
            keys = ["lambda_c", "delta"] if model_name == "convex_tv" else ["lambda_n", "epsilon"]
            grouped = {}
            for row in candidates:
                key = tuple(row.get(name) for name in keys)
                grouped.setdefault(key, []).append(row)
            summaries = []
            for key, group in grouped.items():
                summaries.append(
                    {
                        "params": dict(zip(keys, key)),
                        "mean_psnr": float(np.mean([item["psnr"] for item in group])),
                        "mean_ssim": float(np.mean([item["ssim"] for item in group])),
                        "convergence_rate": float(np.mean([item["status"] == "converged" for item in group])),
                        "mean_seconds": float(np.mean([item["seconds"] for item in group])),
                    }
                )
            eligible = [item for item in summaries if item["convergence_rate"] == 1.0]
            pool = eligible or summaries
            best = max(pool, key=lambda item: (item["mean_psnr"], item["mean_ssim"]))
            selected[f"{sigma:.2f}"][model_name] = best

    output = output_root(config)
    save_table(rows, output / "tables" / "parameter_tuning.csv")
    save_json(
        {
            "status": "completed",
            "selection_rule": "highest mean validation PSNR among fully converged candidates; SSIM tie-break",
            "validation_images": list(images),
            "synthetic_images_used": False,
            "selected": selected,
        },
        output / "raw" / "selected_parameters.json",
    )
    print(selected)


if __name__ == "__main__":
    main()

