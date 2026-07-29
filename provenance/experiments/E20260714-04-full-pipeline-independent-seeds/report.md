# E20260714-04: Independent full P2-P3 pipeline repeats

> Status: accepted
> Date: 2026-07-14
> Owner: Codex
> Related registry row: `E20260714-04-full-pipeline-independent-seeds`

## 1. Summary

This experiment tests full-cascade training stability and the central width
comparison without shared checkpoints. Unlike `E20260709-01-paper-core-stability`,
every repeat trains FracGeoNet, Direct-W, Pred-only, and mixed FracWidthNet from
random initialization. Pred-only and mixed receive predicted geometry from the
matching independently trained geometry model.

## 2. Research Question

Are terminal geometry and width metrics stable when the complete P2-P3 pipeline
and its Direct-W/Pred-only controls are independently trained from scratch?

## 3. Hypothesis

The independently trained pipelines should preserve the current geometry/width
accuracy ranking, with P2 IoU remaining near 0.94 and P3 active MAE remaining
near the established 0.30 mm range.

## 4. Relation To Previous Experiments

| Previous experiment | What it showed | How this experiment differs |
|---|---|---|
| `E20260709-01-paper-core-stability` | Mixed beats Direct and Pred-only across five downstream seeds. | The prior experiment shares one P2 checkpoint and one P3 warm start; this run repeats both stages independently. |
| `E20260712-12-oof-geometry-width` | Mixed remains better within a weaker OOF geometry interface. | OOF tests training-interface optimism; this experiment tests full-pipeline stochastic stability on the deployed interface. |

## 5. Data

```text
dataset_id: C475/C224 fixed-Ta600 terminal
field_dataset: runs/E20260624-04-p2p3-nop1-stable-time/field_nop1_c224
gt_geometry_width_dataset: runs/E20260624-04-p2p3-nop1-stable-time/width_gtgeo_nop1_c224
case_count: 475
train/val/test: 333/71/71
split_seed: 40 for every repeat
normalization: fit from the fixed training split only
```

## 6. Model And Config

```text
P2: FNO-FiLM, base_channels=24, 120 epochs, batch=4
P3: FNO-FiLM, base_channels=24, 200 epochs, batch=8
width protocols: Direct-W, matching-P2 Pred-only, matching-P2/GT mixed 0.4/0.6
P2 seeds: 40, 41, 42 from random initialization
P3 seeds: 40, 41, 42 from random initialization
warm_start: none
```

## 7. Command And Environment

```text
server: root@10.28.63.201:2234
gpus: 2 x NVIDIA RTX 3090
python: /data/workspace/.venv/bin/python
command: bash runs/E20260714-04-full-pipeline-independent-seeds/run.sh
run_dir: runs/E20260714-04-full-pipeline-independent-seeds
```

## 8. Metrics And Gates

- Per-seed P2 test IoU and Dice.
- Per-seed Direct-W, Pred-only and mixed active MAE/RMSE, relative volume error,
  relative maximum-width error, and outside width.
- Across-seed mean and sample standard deviation.

Acceptance gates:

```text
all three pipelines complete without checkpoint reuse;
mean P2 IoU >= 0.92;
mean P3 active MAE <= 0.35 mm;
no seed P3 active MAE > 0.40 mm;
Mixed beats Direct-W and Pred-only in at least 2/3 matched seeds.
```

## 9. Results And Observations

All three repeats completed without checkpoint reuse. Each seed trained a new
FracGeoNet and three new FracWidthNet variants from random initialization.

| Seed | P2 IoU | Direct-W MAE (mm) | Pred-only MAE (mm) | Mixed MAE (mm) |
|---:|---:|---:|---:|---:|
| 40 | 0.940159 | 0.3280 | 0.3209 | 0.3095 |
| 41 | 0.937157 | 0.3620 | 0.3284 | 0.3325 |
| 42 | 0.938017 | 0.3486 | 0.3412 | 0.3126 |

Across independently trained pipelines:

```text
P2 IoU:              0.938445 +/- 0.001546
P2 Dice:             0.967665 +/- 0.000868
Direct-W MAE:        0.3462 +/- 0.0171 mm
Pred-only MAE:       0.3302 +/- 0.0102 mm
Pred/GT mixed MAE:   0.3182 +/- 0.0125 mm
Direct-W RMSE:       0.4805 +/- 0.0184 mm
Pred-only RMSE:      0.4676 +/- 0.0046 mm
Pred/GT mixed RMSE:  0.4557 +/- 0.0156 mm
```

Mixed beats Direct-W in 3/3 matched seeds and Pred-only in 2/3. Its mean MAE is
0.0280 mm below Direct-W and 0.0120 mm below Pred-only. Seed 41 is the important
counterexample: mixed is 0.0041 mm worse than Pred-only. The independent result
therefore supports an average mixed-training benefit, not universal per-run
dominance. Compared with the shared-warm-start five-seed estimate
(`0.3067 +/- 0.0035` mm), from-scratch mixed training is slightly less accurate
and materially more variable (`0.3182 +/- 0.0125` mm).

## 10. Decision

Accept. Every preregistered gate passes:

- all three full pipelines and all three width controls completed;
- mean P2 IoU is 0.9384, above the 0.92 gate;
- mean mixed MAE is 0.3182 mm, below the 0.35 mm gate;
- no mixed seed exceeds 0.40 mm;
- mixed beats Direct-W in 3/3 and Pred-only in 2/3 matched seeds.

Use this experiment as the conservative full-pipeline stability statement. Keep
the five-seed shared-initialization experiment for the narrower paired
downstream comparison, and state its protocol explicitly.

## 11. Reproduction Checklist

- [x] Exact command recorded.
- [x] Config recorded.
- [x] Dataset paths and fixed split recorded.
- [x] Independent training seeds recorded.
- [x] Run directory recorded.
- [x] All three pipelines completed.
- [x] Metrics copied into this report.
- [x] Registry decision updated.
