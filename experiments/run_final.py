"""Run the approved formal workflow in dependency order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from time import perf_counter

from experiments.common import ROOT, output_root, read_config
from src.io_utils import environment_record, save_json


def run_module(module: str, config_path: str) -> dict:
    command = [sys.executable, "-m", module, "--config", config_path]
    started = perf_counter()
    completed = subprocess.run(command, cwd=ROOT, check=False)
    return {
        "module": module,
        "command": command,
        "return_code": completed.returncode,
        "elapsed_seconds": perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final_experiment.json")
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="reuse an existing selected_parameters.json instead of tuning again",
    )
    args = parser.parse_args()
    config = read_config(args.config)
    output = output_root(config)

    modules = []
    if not args.skip_tuning:
        modules.append("experiments.tune_parameters")
    else:
        selected = ROOT / config["selected_parameters_file"]
        if not selected.is_file():
            raise FileNotFoundError(f"--skip-tuning requires {selected}")
    modules.extend(
        [
            "experiments.exp_a_models",
            "experiments.exp_b_initialization",
            "experiments.exp_c_continuation",
        ]
    )

    started = perf_counter()
    stages = []
    status = "completed"
    for module in modules:
        record = run_module(module, args.config)
        stages.append(record)
        if record["return_code"] != 0:
            status = "failed"
            break

    save_json(
        {
            "status": status,
            "config": args.config,
            "data_split_file": config["data_split_file"],
            "selected_parameters_file": config.get("selected_parameters_file"),
            "stages": stages,
            "elapsed_seconds": perf_counter() - started,
            "environment": environment_record(),
        },
        output / "run_summary.json",
    )
    if status != "completed":
        raise SystemExit("formal workflow stopped after a failed stage")


if __name__ == "__main__":
    main()

