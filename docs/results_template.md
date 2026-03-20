# Results Template

## Evidence Level

Before filling tables, label the evidence:

- `smoke`: confirms the pipeline runs
- `pilot`: early directional evidence
- `main`: stronger controlled comparison
- `benchmark-comparable`: only use this label when the evaluation protocol genuinely matches an external benchmark setup

## Main Table

| Evidence Level | Experiment | Model | Best Metric | Params | Time (s) | Memory (MB) | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| main | main_baseline_unet | UNet |  |  |  |  |  |
| main | main_fractal_decoder_order3 | FractalUNet |  |  |  |  |  |

## Ablation Table

| Evidence Level | Experiment | Fractal Scope | Fractal Order | Best Metric | Params | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| main | ablation_fractal_scope_decoder_only | decoder_only | 3 |  |  |  |
| main | ablation_fractal_scope_full | full | 3 |  |  |  |
| main | ablation_fractal_order_1 | decoder_only | 1 |  |  |  |
| main | ablation_fractal_order_2 | decoder_only | 2 |  |  |  |
| main | ablation_fractal_order_3 | decoder_only | 3 |  |  |  |

## Local Smoke Snapshot

Keep smoke evidence in its own table so it is not confused with benchmark-style reporting.

| Evidence Level | Experiment | Model | Best Dice | Params | Device | Epochs Completed | Notes |
| --- | --- | --- | ---: | ---: | --- | ---: | --- |
| smoke | smoke_baseline_unet | UNet | 0.7795 | 30401249 | mps | 1 | Visible local run only; not benchmark-comparable |

## Questions To Answer

- Does the fractal variant win under the same training recipe?
- If it wins, does it still win after controlling for parameter count?
- If it wins, is the gain still present across multiple seeds?
- Is decoder-only fractality enough, or does the full network help?
- Are gains consistent or unstable across seeds and devices?
