"""Shared configuration and bookkeeping for experiment scripts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.io_utils import load_json  # noqa: E402
from src.data import load_named_images, synthetic_dataset  # noqa: E402
from src.models import LogGradientModel, SmoothTVModel  # noqa: E402


def read_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return load_json(path)


def read_data_split(config: dict[str, Any]) -> dict[str, Any]:
    path = ROOT / config.get("data_split_file", "configs/data_split.json")
    split = load_json(path)
    for key in ("validation", "test", "synthetic", "mechanism_subset"):
        if key not in split or not split[key]:
            raise ValueError(f"data split is missing nonempty '{key}'")
    return split


def load_mechanism_images(config: dict[str, Any]):
    """Load the fixed synthetic/natural subset used by experiments B and C."""
    split = read_data_split(config)
    size = int(config["image_size"])
    synthetic = synthetic_dataset(size)
    test_by_stem = {Path(filename).stem: filename for filename in split["test"]}
    selected = {}
    for name in split["mechanism_subset"]:
        if name in synthetic:
            selected[name] = ("synthetic", synthetic[name])
            continue
        filename = test_by_stem.get(name)
        if filename is None:
            raise ValueError(f"mechanism image '{name}' is absent from the test split")
        image = load_named_images(
            ROOT / config.get("test_data_dir", "data/raw/test"),
            [filename],
            size,
        )[name]
        selected[name] = ("bsds_test", image)
    return selected


def output_root(config: dict[str, Any]) -> Path:
    """Resolve the configured output directory safely under the project root."""
    relative = Path(config.get("output_dir", "results/dev"))
    if relative.is_absolute():
        raise ValueError("output_dir must be relative to the project root")
    resolved = (ROOT / relative).resolve()
    if ROOT.resolve() not in resolved.parents:
        raise ValueError("output_dir must stay inside the project root")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def solver_options(config: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "max_iter",
        "grad_tol",
        "alpha0",
        "rho",
        "c1",
        "max_backtracks",
        "history_every",
    }
    return {key: value for key, value in config["solver"].items() if key in allowed}


def parameters_for_sigma(config: dict[str, Any], sigma: float) -> dict[str, float]:
    selected_file = config.get("selected_parameters_file")
    if selected_file:
        path = ROOT / selected_file
        if path.is_file():
            payload = load_json(path)
            selected = payload.get("selected", {}).get(f"{sigma:.2f}")
            if selected:
                return {
                    **selected["convex_tv"]["params"],
                    **selected["log_gradient"]["params"],
                }
    mapping = config.get("model_parameters_by_sigma", {})
    key = f"{sigma:.2f}"
    return mapping.get(key, config["model_parameters"])


def build_models(y, config: dict[str, Any], sigma: float):
    params = parameters_for_sigma(config, sigma)
    convex = SmoothTVModel(y, lam=params["lambda_c"], delta=params["delta"])
    nonconvex = LogGradientModel(y, lam=params["lambda_n"], epsilon=params["epsilon"])
    return convex, nonconvex


def experiment_seed(base_seed: int, image_index: int, sigma_index: int, repeat: int) -> int:
    return int(base_seed + 1000 * image_index + 100 * sigma_index + repeat)

