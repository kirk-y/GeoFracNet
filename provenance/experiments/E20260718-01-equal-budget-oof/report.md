# E20260718-01: Equal-Budget OOF Geometry Interface Audit

> Status: accepted-with-stacking-caveat  
> Date: 2026-07-18  
> Owner: Codex

## Question

How much downstream performance change is caused by upstream training-case
membership when OOF and in-fold geometry use the same five 80%-data P2 models?

## Design

The existing five cross-fit P2 checkpoints provide OOF predictions. For each
target fold, a matched P2 control is trained on exactly the same number of cases
as its OOF partner while including all target-fold cases. The excluded control
cases are selected deterministically with cluster stratification. Both models
use the same architecture, epoch budget, initialization seed and 265--269 cases,
with an exact count match inside every pair. Validation and final test geometry
use the same full-data P2 checkpoint for both downstream interfaces.

Pred-only and 40:60 predicted/GT Mixed P3 models are trained for seeds 40--44
with the same initialization, hyperparameters and 120-epoch budget. This isolates
membership bias from the previous full-data-versus-80%-data comparison.

## Acceptance

- all 333 training cases occur exactly once in the held-fold assembly;
- zero OOF train-membership violations;
- every matched in-fold case is present in its predictor training set;
- every OOF/matched P2 pair has exactly the same training-case count;
- all 20 P3 runs and per-case evaluations complete;
- report mean/sample SD and paired seed/case bootstrap intervals.

Scientific results are retained regardless of direction. The leakage-safe OOF
result becomes the conservative manuscript result. If OOF Mixed is not
competitive with Direct-W, the decomposition claim must be narrowed.

## Data And Commands

```text
field dataset: runs/E20260624-04-p2p3-nop1-stable-time/field_nop1_c224
existing OOF folds: runs/E20260712-12-oof-geometry-width
split: 333/71/71, split seed 40
seeds: 40,41,42,43,44
command: bash scripts/experiments/submission_evidence/run_equal_budget_oof.sh
run dir: runs/E20260718-01-equal-budget-oof
```

## Results

The preregistered membership audit passed. The five paired P2 training counts
are 265/265, 266/266, 266/266, 266/266 and 269/269. All 333 target cases occur
exactly once, no target case occurs in its OOF training split, and every target
case occurs in the paired in-fold control split. All 20 downstream runs and
per-case evaluations completed.

| Interface | Variant | Active MAE (mm) | RMSE (mm) | Outside width (mm) |
|---|---|---:|---:|---:|
| OOF | Pred-only | 0.371281 +/- 0.003415 | 0.517315 +/- 0.004298 | 0.000536 +/- 0.000020 |
| OOF | Mixed | 0.347859 +/- 0.005205 | 0.489086 +/- 0.004897 | 0.000653 +/- 0.000024 |
| In-fold | Pred-only | 0.342375 +/- 0.002892 | 0.483331 +/- 0.002938 | 0.000566 +/- 0.000017 |
| In-fold | Mixed | 0.330701 +/- 0.004297 | 0.468758 +/- 0.003671 | 0.000627 +/- 0.000008 |

The paired OOF-minus-in-fold active-MAE differences are 0.028907 mm
([0.019524, 0.038293]) for Pred-only and 0.017158 mm
([0.009083, 0.025597]) for Mixed. Mixed remains better than Pred-only under
OOF geometry by -0.023423 mm ([-0.032632, -0.015103]). Thus mixed conditioning
survives the leakage-safe interface, but the original in-fold protocol is
measurably optimistic. OOF Mixed is not better than the existing complete-
pipeline Direct-W mean, so a universal cascade-accuracy claim is not retained.

## Reproduction Checklist

- [x] Registered before launch.
- [x] Fixed data and split identified.
- [x] Membership stop rule implemented.
- [x] Exact command and run directory recorded.
- [x] Membership audit passed.
- [x] Twenty P3 runs completed.
- [x] Per-case metrics and bootstrap completed.
- [x] Registry decision updated.
