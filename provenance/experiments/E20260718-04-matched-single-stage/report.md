# E20260718-04: Matched-Budget Single-Stage Terminal Baseline

> Status: accepted-with-infold-protocol-boundary  
> Date: 2026-07-18  
> Owner: Codex

## Question

Does the geometry-conditioned cascade retain its field-accuracy advantage over a
direct width predictor with comparable total capacity and a conservative
optimization budget?

## Protocol

1. Count trainable parameters in the seed-40 P2 and P3 checkpoints.
2. Select a direct WidthFNOFiLM width whose parameter count is within 5% of the
   combined cascade.
3. Zero all terminal geometry channels with `geometry_input_mode=none`; the
   baseline receives only deployable initial fields and parameter vectors.
4. Train seeds 40--44 on the fixed 333/71/71 split.
5. Give the direct model 18,480 optimizer steps, equal to 120 P2 epochs at batch
   4 plus 200 P3 epochs at batch 8. Because every direct step uses the combined
   model capacity, this is a conservative upper compute allowance.
6. Compare active MAE/RMSE, volume, mean/maximum width, outside width and paired
   hierarchical seed/case intervals on the same 71 test cases.

## Acceptance

- direct parameter count within 5% of P2+P3;
- no terminal support, SDF or boundary-distance channels reach the baseline;
- five independent seeds finish with the same split and checkpoint rule;
- per-case predictions and paired statistics retained.

## Capacity Calibration

The seed-40 P2 and P3 checkpoints contain 1,224,063 and 1,229,300 parameters,
or 2,453,363 combined. A direct FNO with 34 base channels contains 2,464,340
parameters, only 0.447% above the cascade. The staged protocol uses 18,480
optimizer steps; at direct batch size 8 this corresponds to 440 epochs.

## Results

Calibration and information-leakage checks pass. The first launch exposed a
missing CLI binding for the already implemented `geometry_input_mode=none`
dataset path and stopped before optimization. The parser binding was added and
syntax-checked; five-seed training then completed on both GPUs.

| Model | Active MAE (mm) | Active RMSE (mm) | Outside width (mm) | Volume error (%) | Max-width error (%) |
|---|---:|---:|---:|---:|---:|
| Matched Direct-W | 0.3439 +/- 0.0166 | 0.4871 +/- 0.0251 | 0.003033 +/- 0.000621 | 3.056 +/- 0.222 | 2.984 +/- 0.260 |
| Stage-2 cascade | 0.3208 +/- 0.0100 | 0.4592 +/- 0.0133 | 0.000677 +/- 0.000129 | 2.653 +/- 0.344 | 2.872 +/- 0.512 |

The paired difference is defined as Direct-W minus cascade. Active MAE improves
by 0.02302 mm with a two-level 95% bootstrap interval of
[0.00008, 0.04498] mm and favors the cascade in 4/5 seeds. Outside width
improves by 0.002357 mm with interval [0.001717, 0.003075] mm and favors the
cascade in 5/5 seeds. The RMSE, volume and maximum-width intervals include zero.

## Decision

All pre-registered execution gates pass. The active-MAE interval is narrowly
above zero, so the experiment supports a decomposition advantage under the
fixed in-fold protocol. It does not remove the stacking caveat from
E20260718-01: OOF Mixed reaches 0.3479 mm, close to and slightly above the
matched Direct-W mean. The paper must therefore report both findings and must
not claim universal cascade dominance under leakage-safe training.

Artifacts: `runs/E20260718-04-matched-single-stage/summary.json`, five
`direct_matched_s*/metrics.json` files, per-case predictions, logs and state
markers.
