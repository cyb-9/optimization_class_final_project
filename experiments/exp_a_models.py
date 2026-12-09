"""Experiment A: convex TV versus the nonconvex log-gradient model."""

from __future__ import annotations

import argparse

import numpy as np

from experiments.common import (
    ROOT,
    build_models,
    experiment_seed,
    output_root,
    read_config,
    read_data_split,
    solver_options,
)
from src.data import (
    add_gaussian_noise,
    combine_datasets,
    load_named_images,
    synthetic_dataset,
)
from src.io_utils import save_json, save_table
from src.metrics import quality_record
from src.plotting import save_image_grid, save_profiles
from src.solvers import gradient_descent_armijo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final_experiment.json")
    args = parser.parse_args()
    config = read_config(args.config)
    split = read_data_split(config)
    natural_images = load_named_images(
        ROOT / config.get("test_data_dir", "data/raw/test"),
        split["test"],
        int(config["image_size"]),
    )
    available_synthetic = synthetic_dataset(int(config["image_size"]))
    synthetic_images = {
        name: available_synthetic[name]
        for name in split["synthetic"]
    }
    images = combine_datasets(
        ("synthetic", synthetic_images),
        ("bsds_test", natural_images),
    )
    options = solver_options(config)
    rows = []
    first_figure = None

    for image_index, (name, (source, clean)) in enumerate(images.items()):
        for sigma_index, sigma in enumerate(config["noise_sigmas"]):
            for repeat in range(int(config.get("repeats", 1))):
                seed = experiment_seed(config["seed"], image_index, sigma_index, repeat)
                noisy = add_gaussian_noise(clean, sigma, seed)
                convex, nonconvex = build_models(noisy, config, sigma)
                results = {
                    "convex_tv": gradient_descent_armijo(convex, noisy, **options),
                    "nonconvex_direct": gradient_descent_armijo(nonconvex, noisy, **options),
                }
                noisy_quality = quality_record(clean, noisy)
                rows.append(
                    {
                        "image": name,
                        "image_source": source,
                        "sigma": sigma,
                        "repeat": repeat,
                        "seed": seed,
                        "method": "noisy",
                        "objective": np.nan,
                        "grad_inf": np.nan,
                        "status": "input",
                        "iterations": 0,
                        "seconds": 0.0,
                        **noisy_quality,
                    }
                )
                for method, result in results.items():
                    rows.append(
                        {
                            "image": name,
                            "image_source": source,
                            "sigma": sigma,
                            "repeat": repeat,
                            "seed": seed,
                            "method": method,
                            "objective": result.objective,
                            "grad_inf": result.grad_inf,
                            "status": result.status,
                            "iterations": result.nit,
                            "seconds": result.elapsed_seconds,
                            **quality_record(clean, result.x),
                        }
                    )
                if first_figure is None:
                    first_figure = (name, source, clean, noisy, results)

    output = output_root(config)
    save_table(rows, output / "tables" / "exp_a_models.csv")
    if first_figure is not None:
        name, source, clean, noisy, results = first_figure
        panels = [
            (f"{name} ({source}): clean", clean),
            ("noisy", noisy),
            ("convex TV", results["convex_tv"].x),
            ("nonconvex", results["nonconvex_direct"].x),
        ]
        save_image_grid(panels, output / "figures" / "exp_a_example.png", columns=4)
        save_profiles(panels, clean.shape[0] // 2, output / "figures" / "exp_a_profile.png")
    save_json(
        {
            "status": "completed",
            "rows": len(rows),
            "synthetic_images": list(synthetic_images),
            "bsds_test_images": list(natural_images),
        },
        output / "raw" / "exp_a_summary.json",
    )


if __name__ == "__main__":
    main()

