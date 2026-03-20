# Contributing

Thanks for helping move this experiment forward.

## Project Posture

This repository is an early experimental research repo. Please optimize for clarity, fair comparisons, and reproducibility before optimizing for novelty claims.

## Environment

Use `uv` and create Python environments in `~/pyenv`.

```bash
uv venv ~/pyenv/recursive-unets --python 3.11
source ~/pyenv/recursive-unets/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
```

## First Things To Read

- `README.md`
- `docs/experiment_protocol.md`
- `docs/limitations.md`
- `docs/research_context.md`
- `ROADMAP.md`

## Recommended Workflow

1. Start from a pilot config before touching longer runs.
2. Keep comparisons controlled unless the goal is explicitly an ablation.
3. Save all evidence through the existing `runs/` directory structure.
4. Summarize conclusions with both quality and efficiency metrics.

## Common Commands

```bash
uv run python -m recursive_unets.cli.train_compare --config configs/experiment/pilot_baseline.yaml
uv run python -m recursive_unets.cli.train_compare --config configs/experiment/pilot_fractal.yaml
uv run python -m recursive_unets.cli.train_compare --compare baseline_vs_fractal
uv run python scripts/aggregate_results.py --runs-dir runs --output artifacts/results.csv
uv run ruff check src scripts
```

## Experiment Norms

- Keep train/validation split policy, augmentations, optimizer, scheduler, loss, and checkpoint rule fixed when comparing architectures.
- When comparing `FractalUNet` against `UNet`, prefer parameter matching unless the experiment is explicitly about scale.
- Distinguish smoke runs, pilot runs, and main runs in both config names and written summaries.
- Do not describe local smoke results as benchmark-comparable results.

## Naming Guidance

Use experiment names that make the intent obvious:

- `pilot_baseline_unet`
- `pilot_fractal_decoder_order3`
- `main_baseline_unet`
- `main_fractal_decoder_order3`
- `ablation_fractal_order_2`

Good names encode the stage, model family, and the changed factor.

## Reporting Expectations

Each meaningful contribution should answer:

- What changed?
- What was held fixed?
- Which config was run?
- Is the evidence smoke-only, pilot-level, or main-comparison level?
- Did quality, parameter count, runtime, or memory move in a meaningful way?

Use `docs/results_template.md` as the reporting baseline.

## Good First Contributions

- improve documentation and experiment reporting
- add support for official split evaluation
- add multi-seed summaries
- add stronger baselines or broader datasets
- tighten reproducibility and contributor tooling

## Pull Request Guidance

Small, focused pull requests are easiest to review. Include the relevant config path, a short result summary, and any limitations or caveats that still apply.
