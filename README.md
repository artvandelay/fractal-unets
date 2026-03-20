# Recursive U-Nets

Early experimental research repo for testing whether recursive or fractal structure inside a U-shaped segmentation network helps under controlled training conditions.

## Experimental Status

This repository is an early-stage idea, not a benchmark-grade segmentation stack.

- The current setup is intended for controlled architectural comparison, not state-of-the-art claims.
- Visible run artifacts are smoke-level local runs, not a validated results package.
- The default Oxford-IIIT Pet evaluation currently uses a seeded validation split from `trainval`, so numbers here should not be read as directly comparable to papers using official test-set protocols.
- The most credible question this repo asks today is: does a parameter-matched `FractalUNet` help relative to a strong `UNet` baseline under the same recipe?

## Why This Repo Exists

Modern segmentation SOTA is largely driven by pretrained encoders, transformer-CNN hybrids, and foundation-style models. That makes this repo deliberately small in scope: it isolates one architectural question inside a clean, from-scratch experiment scaffold.

If you want a compact codebase to extend, audit, or repurpose for recursion-focused segmentation research, this is meant to be a good starting point.

## What Is Implemented

- `UNet`: residual double-conv encoder-decoder baseline with GroupNorm
- `FractalUNet`: U-Net variant with recursive `FractalBlock` structure
- parameter matching for fairer baseline-versus-fractal comparisons
- layered YAML configs for pilot runs, main runs, and ablations
- immutable run directories with resolved configs, metrics logs, checkpoints, and JSON summaries
- CSV aggregation for completed runs

## What This Repo Is Not

- not a claim of segmentation SOTA
- not a polished general-purpose library
- not yet a comprehensive reproducibility package with CI, tests, multi-seed reports, or official-benchmark results

## Quick Start

This project is designed to use `uv` and an external environment in `~/pyenv`.

```bash
uv venv ~/pyenv/recursive-unets --python 3.11
source ~/pyenv/recursive-unets/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
```

Environment defaults live in the root `.env` file:

```bash
RECURSIVE_UNETS_DATA_DIR=data
RECURSIVE_UNETS_RUNS_DIR=runs
RECURSIVE_UNETS_ARTIFACTS_DIR=artifacts
```

## Running Experiments

Run a baseline pilot:

```bash
uv run python -m recursive_unets.cli.train_compare --config configs/experiment/pilot_baseline.yaml
```

Run a fractal pilot:

```bash
uv run python -m recursive_unets.cli.train_compare --config configs/experiment/pilot_fractal.yaml
```

Run the main baseline-versus-fractal comparison:

```bash
uv run python -m recursive_unets.cli.train_compare --compare baseline_vs_fractal
```

Run an ablation config:

```bash
uv run python -m recursive_unets.cli.train_compare --config configs/experiment/ablation_fractal_scope.yaml
```

Aggregate completed runs:

```bash
uv run python scripts/aggregate_results.py --runs-dir runs --output artifacts/results.csv
```

## Observed Local Smoke Result

One visible local smoke run in `runs/` reports the following baseline result:

| Experiment | Model | Best Dice | Params | Device | Epochs Completed | Note |
| --- | --- | ---: | ---: | --- | ---: | --- |
| `smoke_baseline_unet` | `UNet` | `0.7795` | `30.4M` | `mps` | `1` | Local smoke run only; not benchmark-comparable |

Treat this as evidence that the training path works, not as a scientific conclusion.

## Research Framing

The key design choice in this repo is not just adding fractal blocks, but doing so under explicit fairness constraints:

- keep split, optimizer, scheduler, loss, augmentations, and checkpoint policy fixed
- vary the local block family unless an experiment explicitly says otherwise
- use parameter matching when comparing `FractalUNet` to `UNet`
- compare accuracy and efficiency together

That makes this repo more useful as an experiment harness than as a leaderboard submission.

## Repository Layout

- `src/recursive_unets/models/`: model implementations and shared blocks
- `src/recursive_unets/data/`: Oxford-IIIT Pet dataset pipeline
- `src/recursive_unets/engine/`: training and evaluation loop
- `configs/`: layered experiment definitions
- `docs/experiment_protocol.md`: contributor-facing experiment contract
- `docs/research_context.md`: segmentation landscape and related directions
- `docs/limitations.md`: current constraints and non-goals
- `docs/results_template.md`: template for reporting evidence cleanly
- `scripts/aggregate_results.py`: summary table generation

## Contributing

Contributions are welcome, especially around:

- stronger evaluation protocols
- official split support and multi-seed reporting
- compute-matched baselines
- broader datasets and harder tasks
- documentation and experiment hygiene

Start with `CONTRIBUTING.md`, then review `docs/experiment_protocol.md`, `docs/limitations.md`, and `ROADMAP.md`.

## Notes For Apple Silicon

- device selection prefers `mps`, then `cuda`, then `cpu`
- default configs start with `256x256` images and small batches
- mixed precision is intentionally off by default
- pilot runs are the safest first step before longer comparisons

## Additional Context

- Research context: `docs/research_context.md`
- Current limitations: `docs/limitations.md`
- Reporting template: `docs/results_template.md`
- Future work: `ROADMAP.md`

## License

MIT. See `LICENSE`.
