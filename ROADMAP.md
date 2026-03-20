# Roadmap

## Current Phase

Make this repository easy to understand, easy to reproduce locally, and honest about what evidence it does and does not contain.

## Near-Term

- complete baseline versus fractal pilot evidence for both model families
- report multi-seed pilot summaries instead of single-run snapshots
- add explicit support for official Oxford-IIIT Pet test-set evaluation
- surface compute alongside parameter matching
- add a small inference script for qualitative inspection of checkpoints

## Medium-Term

- strengthen the baseline family beyond the current residual U-Net
- compare parameter-matched and compute-matched variants side by side
- expand ablations for `fractal_order`, `fractal_scope`, `shared_weights`, `path_drop`, and `deep_supervision`
- add reporting scripts that summarize mean and variance across seeds
- add a lightweight automated test and lint workflow

## Longer-Term

- test on a harder or more representative segmentation benchmark
- explore pretrained encoders or hybridized backbones while preserving clean comparisons
- study whether the fractal idea helps on boundary-heavy or low-data regimes
- publish a cleaner experiment report once the evaluation protocol is stronger

## Non-Goals For Now

- claiming state-of-the-art segmentation results
- turning this into a broad production segmentation framework
- adding many features before the evaluation story is trustworthy
