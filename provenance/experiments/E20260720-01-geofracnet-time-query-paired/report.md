# E20260720-01-geofracnet-time-query-paired: GeoFracNet training-range time query

> Status: completed-evaluated
> Date: 2026-07-20
> Owner: Codex

## 1. Question

Does process supervision give the two-stage GeoFracNet cascade reliable time-query and interpolation ability within the 600 s simulation interval?

## 2. Formal protocol

```text
dataset: process_prod393_stride4_c160
cases: 393
nominal query times: 60, 140, 220, 300, 380, 460, 540, 600 s
stored timestamps: 55, 135, 215, 295, 375, 455, 535, 595 s
split: case-level 275/59/59, split_seed=42
model: FracGeometryNet -> predicted geometry -> FracWidthNet
backbone: FNO-FiLM, 24 base channels for each subnetwork
time encoding: raw Ta removed; t/1800, sqrt(t/1800), normalized log1p(t)
width training geometry: 40% predicted and 60% true geometry
test geometry: predicted geometry only, hard threshold=0.50
budget: 6000 optimizer updates for each subnetwork
seeds: 40, 41, 42, 43, 44
```

Three matched-budget protocols were compared:

- A: terminal-only supervision at nominal 600 s.
- B: supervision at all eight process times.
- I: supervision at 60, 140, 300, 460 and 600 s; 220, 380 and 540 s were held out.

The earlier equal-epoch A/B/D runs are convergence diagnostics because all-time epochs contain more optimizer updates. The formal inference uses the matched-update A/B/I runs above.

## 3. Results

Values are mean +/- sample standard deviation across five independently initialized runs.

| Protocol | All-time IoU | All-time width MAE (mm) | 600 s IoU | 600 s width MAE (mm) | Held-out IoU | Held-out width MAE (mm) |
|---|---:|---:|---:|---:|---:|---:|
| A terminal-only | 0.5633 +/- 0.0055 | 0.992 +/- 0.019 | 0.9431 +/- 0.0023 | 0.273 +/- 0.005 | 0.6394 +/- 0.0066 | 1.182 +/- 0.024 |
| B all-time | 0.9519 +/- 0.0017 | 0.248 +/- 0.014 | 0.9417 +/- 0.0021 | 0.287 +/- 0.011 | 0.9465 +/- 0.0036 | 0.238 +/- 0.015 |
| I sparse-time | 0.9537 +/- 0.0029 | 0.250 +/- 0.010 | 0.9450 +/- 0.0075 | 0.279 +/- 0.010 | 0.9397 +/- 0.0043 | 0.268 +/- 0.011 |

At the three held-out times, I retains 99.3% of B's mean IoU, while its width MAE is 12.7% higher than B. Every seed passes the preregistered interpolation gates. Process supervision removes the strong early-time failure of terminal-only training without reducing terminal accuracy at the matched update budget.

## 4. Decision

The experiment supports two bounded conclusions:

1. Process supervision enables the GeoFracNet cascade to query geometry and width fields within the supervised time range.
2. Supervision can be moderately sparse in time: the three omitted intermediate times remain close to the all-time reference.

The result does not establish extrapolation beyond 600 s. Long-horizon supervised adaptation is evaluated separately in E20260720-02.

## 5. Artifacts

```text
runs: runs/E20260720-01-geofracnet-time-query-paired/{A,B,I}_matched_seed{40..44}
gate: runs/E20260720-01-geofracnet-time-query-paired/matched_seed40_gate.json
summary: figures/geofracnet_time_query_summary.json
figure: figures/fig_geofracnet_time_query_within_range.pdf
plot script: scripts/experiments/submission_evidence/plot_geofracnet_time_query_results.py
```

The invalid ResUNet pilot with a 0.005 m width cap remains archived under `diagnostic_invalid_width_cap005` and is excluded from all results.
