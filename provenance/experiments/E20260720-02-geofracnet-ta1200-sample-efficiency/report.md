# E20260720-02-geofracnet-ta1200-sample-efficiency: GeoFracNet long-time adaptation

> Status: completed-evaluated
> Date: 2026-07-20
> Owner: Codex

## 1. Question

Can a limited number of 1200 s process-labelled cases extend a 600 s GeoFracNet time-query checkpoint to the 600--1200 s interval?

## 2. Data and leakage audit

The frozen starting checkpoint is `E20260720-01/D_seed40`. Both adaptation datasets replay 275 process-labelled 600 s training cases.

| Dataset | Long-time case pool | Nclu distribution | Train/val/test long-time cases |
|---|---:|---|---|
| adapt_25 | 25 | 5/5/5/5/5 | 19/2/4 |
| adapt_all | 148 | 40/39/35/27/7 | 99/24/25 |
| independent evaluation | 28 | 5/5/5/7/6 | external only |

Case-ID overlap is zero between either long-time adaptation pool and the 28-case evaluation set. The evaluation cases are also absent from the 600 s process-training set and replay stream. The experiment therefore measures time-domain extension on unseen numerical cases, not memorization of the long-time labels.

## 3. Adaptation protocol

```text
initialization: E20260720-01/D_seed40 geometry and width checkpoints
architecture: two-stage FNO-FiLM GeoFracNet
optimizer budget: 3000 updates per subnetwork
learning rate: 1e-4
geometry mixture for width training: 40% predicted, 60% true
test input: predicted geometry only
time encoding scale: 1800 s
seed: 40
external evaluation cases: 28
```

The two labelled pools test whether 25 newly simulated cases capture most of the attainable extension. They do not constitute a complete sample-efficiency curve or a minimum-data estimate.

## 4. Results

Nominal times are reported; stored process timestamps are 5 s earlier.

| Model | Metric | 600 s | 780 s | 1020 s | 1200 s |
|---|---|---:|---:|---:|---:|
| Frozen 600 s model | geometry IoU | 0.9529 | 0.9142 | 0.7953 | 0.6899 |
| +25 long-time cases | geometry IoU | 0.9710 | 0.9524 | 0.9235 | 0.9045 |
| +148 long-time cases | geometry IoU | 0.9676 | 0.9504 | 0.9315 | 0.9168 |
| Frozen 600 s model | width MAE (mm) | 0.329 | 0.553 | 1.035 | 1.458 |
| +25 long-time cases | width MAE (mm) | 0.218 | 0.319 | 0.461 | 0.594 |
| +148 long-time cases | width MAE (mm) | 0.225 | 0.313 | 0.388 | 0.482 |

At 1200 s, the 25-case pool raises IoU by 0.2146 and reduces width MAE by 59.2% relative to the frozen 600 s model. The 148-case pool raises IoU by 0.2269 and reduces MAE by 66.9%. The 25-case result captures most of the geometry improvement, while the larger pool provides a clearer additional width benefit near the horizon.

## 5. Decision and limits

The result supports the secondary claim that a small labelled long-time pool can extend GeoFracNet's supervised query interval while preserving its 600 s result. It is not zero-shot temporal extrapolation: the adapted models use labels through 1200 s. Because adaptation currently uses one initialization seed and only two labelled-pool sizes, the experiment does not determine the minimum required sample count or training-seed uncertainty.

## 6. Artifacts

```text
baseline evaluation: runs/E20260720-02-geofracnet-ta1200-sample-efficiency/baseline_D_seed40_external/metrics.json
adaptation runs: runs/E20260720-02-geofracnet-ta1200-sample-efficiency/adapt_{25,all}_seed40_u3000
figure: ../E20260720-01-geofracnet-time-query-paired/figures/fig_geofracnet_long_time_adaptation.pdf
frozen evaluator: v4/scripts/evaluate_geofracnet_time_query.py
```
