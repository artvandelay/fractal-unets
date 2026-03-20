from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate run summaries into a CSV table.")
    parser.add_argument("--runs-dir", type=str, default="runs")
    parser.add_argument("--output", type=str, default="artifacts/results.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    rows = []
    for summary_path in sorted(runs_dir.glob("*/summaries/results.json")):
        with summary_path.open("r", encoding="utf-8") as handle:
            rows.append(json.load(handle))

    if not rows:
        print(f"No run summaries found under {runs_dir}.")
        return

    frame = pd.DataFrame(rows).sort_values(
        by=["experiment_name", "best_metric"],
        ascending=[True, False],
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    print(frame.to_string(index=False))
    print(f"\nSaved aggregate table to {output_path}")


if __name__ == "__main__":
    main()
