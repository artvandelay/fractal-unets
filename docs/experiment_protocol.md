# Experiment Protocol

## Objective

This repository tests one narrow question:

Does recursive or fractal structure inside a U-shaped segmentation network improve a strong `UNet` baseline when the rest of the training recipe is held fixed?

## Default Comparison Contract

- baseline: `UNet`
- candidate: `FractalUNet`
- dataset: `Oxford-IIIT Pet`
- primary metrics: `Dice`, `IoU`
- efficiency metrics: `parameter_count`, `epoch_seconds`, `observed_memory_mb`

## Controls That Should Stay Fixed

When comparing baseline and fractal variants, keep these fixed unless the experiment explicitly states otherwise:

- train and validation split policy
- image size and augmentation policy
- optimizer and scheduler
- epoch budget
- loss definition
- normalization family
- activation function
- checkpoint selection rule

## Comparison Expectations

- Use parameter matching when the goal is a fair architecture comparison.
- Report both quality and efficiency, not only `best_metric`.
- Distinguish smoke runs from pilot runs and main runs.
- Treat local smoke evidence as implementation validation, not benchmark evidence.

## Experiment Ladder

### Smoke

- confirms the code path runs end to end
- useful for sanity checks on device, memory, and logging
- not suitable for scientific claims

### Pilot

- short controlled runs
- used to validate convergence behavior and gross quality differences
- acceptable for deciding which comparisons deserve longer runs

### Main

- longer baseline-versus-fractal comparison
- same budget for both models
- intended for aggregate reporting across multiple completed runs

### Ablation

- `fractal_scope`: `decoder_only` vs `full`
- `fractal_order`: `1`, `2`, `3`
- future candidates:
  - `merge_op`
  - `shared_weights`
  - `deep_supervision`
  - `path_drop`

## Reproducibility Rules

- every run saves `resolved_config.yaml`
- every run writes metrics to `logs/metrics.jsonl`
- every run writes a summary JSON to `summaries/results.json`
- best and last checkpoints are always saved
- environment defaults come from the root `.env`
- written conclusions should always name the config that produced them

## Minimum Reporting Table

- `experiment_name`
- `model_name`
- `best_metric`
- `parameter_count`
- `elapsed_seconds`
- `observed_memory_mb`
- `run_dir`

## Minimum Qualitative Review

- inspect masks where baseline fails and fractal succeeds
- inspect masks where fractal over-segments
- track whether gains come from boundaries, interiors, or shape recovery

## Current Caveat

The default Oxford-IIIT Pet setup in this repository uses a seeded validation split from `trainval`. Until contributors add official test-set evaluation or a stronger benchmark protocol, reported numbers should be treated as internal experimental evidence only.
