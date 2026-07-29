# E20260714-06: Reviewer 2 experimental rigor extension

> Status: accepted-with-caveat
> Date: 2026-07-14
> Owner: Codex

## Question

Are the full FracGeoNet--FracWidthNet pipeline, difficult-subdomain performance,
and the C475 mixed-geometry ratio conclusion stable under controlled repeats?

## Preregistered protocol

1. Extend the independent from-scratch pipeline from seeds 40--42 to 40--44.
   Each new seed trains FracGeoNet, Direct-W, Pred-only, and Pred/GT mixed without
   checkpoint reuse.
2. Evaluate all five seeds on the fixed 71-case test set by cluster count,
   high-Q, low-fk, their joint regime, and high-cluster joint regimes. Report
   subgroup size and paired two-level bootstrap intervals.
3. On C475, fix the seed-40 predicted-geometry dataset and compare predicted/GT
   sampling ratios 2:8, 4:6, and 6:4 with model seeds 40--42. Ratio conclusions
   use validation data only; test metrics are excluded from ratio selection and
   summary.

## Primary quantities

- Full pipeline: P2 IoU/Dice and P3 active MAE/RMSE for Direct-W, Pred-only, and
  mixed training.
- Difficult subdomains: subgroup sample size, P2 IoU, mixed P3 active MAE, and
  paired mixed-minus-control differences.
- Ratio sensitivity: validation active MAE mean, sample SD, and paired interval
  relative to the frozen 4:6 protocol.

## Interpretation gates

- Do not claim universal mixed dominance unless it wins every independent seed.
- Treat subgroups with fewer than 10 cases as diagnostic only.
- Treat the ratio sweep as sensitivity analysis, not post-hoc replacement of the
  frozen 4:6 main protocol.
- Keep high-Q and cluster-count confounding explicit in the report.

## Results

### Complete five-seed pipeline

| Seed | FracGeoNet IoU | Direct-W MAE (mm) | Pred-only MAE (mm) | Mixed MAE (mm) |
|---:|---:|---:|---:|---:|
| 40 | 0.940159 | 0.3280 | 0.3209 | 0.3095 |
| 41 | 0.937157 | 0.3620 | 0.3284 | 0.3325 |
| 42 | 0.938017 | 0.3486 | 0.3412 | 0.3126 |
| 43 | 0.934947 | 0.3433 | 0.3385 | 0.3205 |
| 44 | 0.939177 | 0.3318 | 0.3472 | 0.3291 |
| Mean +/- sample SD | 0.937892 +/- 0.002001 | 0.3428 +/- 0.0136 | 0.3352 +/- 0.0105 | 0.3208 +/- 0.0100 |

The corresponding complete Mixed-path summary is P2 Dice
`0.9674 +/- 0.0011`, width RMSE `0.4592 +/- 0.0133 mm`, volume relative error
`2.65 +/- 0.34%`, maximum-width relative error `2.87 +/- 0.51%`, and outside
width `0.000677 +/- 0.000129 mm`. Each geometry run uses its independently
validation-selected probability threshold (0.65--0.95); the width interface is
fixed to probability geometry plus 0.50 hard support. Per-seed values and the
three fixed-plane diagnostics used by manuscript Figure 5 are recorded in
`runs/E20260714-06-reviewer2-rigor-extension/summaries/full_pipeline_five_seed.md`.

Mixed beats Direct-W in 5/5 seeds and Pred-only in 4/5 seeds. Across the same
five seeds and 71 paired test cases, mixed-minus-Direct active MAE is -0.0219 mm
with a two-level 95% interval of [-0.04375, +0.00004] mm. Mixed-minus-Pred-only
is -0.0144 mm with interval [-0.02674, -0.00190] mm. The complete repeats support
an average mixed benefit and a paired improvement over Pred-only, but the
Direct-W interval narrowly includes zero and seed 41 remains a Pred-only win.

### Difficult subdomains

Thresholds are fixed from all C475 cases at Q p60 = 1.126206 and fk p40 =
4.814496e-8. Values below average over five independently trained pipelines and
the cases in each fixed-test subgroup.

| Group | n | P2 IoU | Mixed MAE (mm) | Mixed-Direct (mm) | Mixed-Pred (mm) |
|---|---:|---:|---:|---:|---:|
| All | 71 | 0.9379 | 0.3208 | -0.0219 | -0.0144 |
| Nclu=1 | 15 | 0.9557 | 0.2796 | -0.0249 | -0.0213 |
| Nclu=2 | 14 | 0.9145 | 0.3821 | -0.0010 | -0.0042 |
| Nclu=3 | 17 | 0.9507 | 0.2552 | -0.0401 | -0.0235 |
| Nclu=4 | 13 | 0.9478 | 0.2547 | -0.0291 | -0.0081 |
| Nclu=5 | 12 | 0.9140 | 0.4657 | -0.0090 | -0.0115 |
| High Q | 36 | 0.9382 | 0.3292 | -0.0250 | -0.0131 |
| Low fk | 32 | 0.9308 | 0.2663 | -0.0047 | -0.0134 |
| High Q and low fk | 13 | 0.9286 | 0.2513 | -0.0233 | -0.0099 |
| Nclu>=4 | 25 | 0.9316 | 0.3559 | -0.0194 | -0.0097 |

Nclu=5 is the clearest in-domain difficult group. High Q is correlated with
cluster count in this sampled test split, and the eight-case joint high-Q,
low-fk, Nclu>=4 subgroup remains diagnostic only. These random-test subgroup
statistics do not replace the strict joint-regime OOD holdout.

### C475 mixed-ratio sensitivity

The sweep fixes the seed-40 FracGeoNet predicted-geometry dataset and uses only
the 71 validation cases for the following summary.

| Predicted/GT ratio | Validation MAE (mm) | Seed SD (mm) | Paired delta vs 4:6 (mm), 95% interval |
|---:|---:|---:|---:|
| 2:8 | 0.3120 | 0.0029 | -0.00047 [-0.00655, 0.00579] |
| 4:6 | 0.3125 | 0.0069 | reference |
| 6:4 | 0.3162 | 0.0030 | +0.00378 [-0.00339, 0.01180] |

Neither neighboring ratio differs from 4:6 with an interval excluding zero.
This confirms local ratio insensitivity on C475; it does not establish 4:6 as a
unique optimum or justify changing the protocol after observing test results.

## Decision

Accept with caveats. Replace the three-seed full-pipeline table with the five-seed
result, add the validation-only ratio sensitivity and in-domain subgroup table,
and retain the seed-41 counterexample. Claims must distinguish the controlled
shared-initialization five-seed experiment from these complete independent
repeats and must keep strict OOD evidence separate from random-test subgroups.

## Reproduction checklist

- [x] Experiment registered before launch.
- [x] Exact commands and configuration recorded.
- [x] Seeds 43 and 44 trained without checkpoint reuse.
- [x] All nine ratio runs completed on the fixed split and upstream geometry.
- [x] Per-case metrics retained for every model and seed.
- [x] 50,000-draw paired two-level bootstrap completed.
- [x] Machine-readable JSON and Markdown summaries written under `runs/`.
