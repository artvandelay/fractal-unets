# Limitations

## Scope

This repository is an early experimental repo. It is useful for controlled architecture comparisons, but it is not yet a complete reproducibility or benchmark package.

## Evaluation Limitations

- The default Oxford-IIIT Pet setup uses a seeded validation split from `trainval`, not the official test split.
- Current visible artifacts are smoke-level local runs, not a multi-run results suite.
- There is no built-in multi-seed aggregation workflow yet.
- A single small dataset is not enough to support broad claims about segmentation performance.

## Modeling Limitations

- The comparison is currently focused on a from-scratch `UNet` versus `FractalUNet`.
- Modern segmentation systems often benefit from pretrained encoders, stronger decoders, and transformer-based components that are outside the current scope.
- Parameter matching is implemented, but compute-matched comparison is not yet first-class.

## Engineering Limitations

- There is no automated test suite yet.
- There is no CI pipeline yet.
- There is no standalone inference or demo script for loading checkpoints and running them on arbitrary images.
- The repo assumes a relatively hands-on research workflow rather than a polished user product.

## Reproducibility Limitations

- Results can shift across `mps`, `cuda`, and `cpu`.
- Runtime and memory measurements are useful for local comparison but should not be treated as universal numbers.
- Dependency ranges are broad enough that behavior may drift over time unless installs are pinned consistently.
- Dataset download and local filesystem layout still rely on contributor discipline and documented conventions.

## Communication Limits

If you reuse or extend this repository publicly, the safest claims are:

- the codebase supports controlled architecture experiments
- the current results are preliminary
- stronger evidence still requires better evaluation protocol and broader baselines

Avoid treating local smoke numbers as benchmark-grade conclusions.
