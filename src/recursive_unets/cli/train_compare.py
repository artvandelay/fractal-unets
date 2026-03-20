from __future__ import annotations

import argparse
import os
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from recursive_unets.engine.trainer import train_experiment
from recursive_unets.utils.config import load_config
from recursive_unets.utils.io import write_json


def load_root_env() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def apply_environment_defaults(config: dict[str, Any]) -> dict[str, Any]:
    updated = deepcopy(config)
    updated.setdefault("run", {})
    updated["run"]["root_dir"] = os.environ.get(
        "RECURSIVE_UNETS_RUNS_DIR",
        updated["run"].get("root_dir", "runs"),
    )
    updated.setdefault("data", {})
    updated["data"]["root"] = os.environ.get(
        "RECURSIVE_UNETS_DATA_DIR",
        updated["data"].get("root", "data"),
    )
    return updated


def expand_ablation(config: dict[str, Any]) -> list[dict[str, Any]]:
    ablation = config.get("ablation")
    if not ablation:
        return [config]

    configs: list[dict[str, Any]] = []
    ablation_type = ablation["type"]
    for value in ablation["values"]:
        variant = deepcopy(config)
        variant["model"][ablation_type] = value
        variant["experiment_name"] = f"{config['experiment_name']}_{ablation_type}_{value}"
        variant.pop("ablation", None)
        configs.append(variant)
    return configs


def comparison_paths(compare_name: str) -> list[Path]:
    compare_map = {
        "baseline_vs_fractal": [
            Path("configs/experiment/main_baseline.yaml"),
            Path("configs/experiment/main_fractal.yaml"),
        ],
        "pilot_baseline_vs_fractal": [
            Path("configs/experiment/pilot_baseline.yaml"),
            Path("configs/experiment/pilot_fractal.yaml"),
        ],
    }
    if compare_name not in compare_map:
        raise ValueError(f"Unsupported compare target: {compare_name}")
    return compare_map[compare_name]


def write_comparison_summary(compare_name: str, results: list[dict[str, Any]]) -> None:
    artifacts_root = Path(os.environ.get("RECURSIVE_UNETS_ARTIFACTS_DIR", "artifacts"))
    artifacts_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = artifacts_root / f"{timestamp}_{compare_name}.json"
    best = sorted(results, key=lambda item: item["best_metric"], reverse=True)
    write_json(
        output_path,
        {
            "compare_name": compare_name,
            "results": results,
            "winner": best[0]["experiment_name"] if best else None,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and compare U-Net research experiments.")
    parser.add_argument("--config", type=str, help="Path to a single experiment YAML.")
    parser.add_argument("--compare", type=str, help="Named comparison suite to run.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.config and not args.compare:
        raise SystemExit("Pass either --config or --compare.")

    load_root_env()
    results: list[dict[str, Any]] = []

    if args.compare:
        for path in comparison_paths(args.compare):
            config = apply_environment_defaults(load_config(path))
            for expanded in expand_ablation(config):
                results.append(train_experiment(expanded))
        write_comparison_summary(args.compare, results)
        return

    config = apply_environment_defaults(load_config(args.config))
    for expanded in expand_ablation(config):
        results.append(train_experiment(expanded))

    if len(results) > 1:
        write_comparison_summary(Path(args.config).stem, results)


if __name__ == "__main__":
    main()
