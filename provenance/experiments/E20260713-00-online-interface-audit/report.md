# E20260713-00: Threshold-Matched Online P2-P3 Interface Audit

> Status: accepted
> Date: 2026-07-13
> Dataset: C475 fixed test split, 71 cases, split seed 40

## Question

How much of the apparent mismatch between paper accuracy and threshold-0.90
efficiency comes from the hard-support threshold, and how much comes from
replacing the probability geometry condition with a binary mask?

## Protocol

The FracGeoNet and FracWidthNet checkpoints are frozen. Every variant uses the
same test cases, predicted SDF, vector normalization, and width checkpoint. Only
the P3 geometry-mask input and final hard-support threshold change.

| Variant | P3 mask condition | Hard support |
|---|---:|---:|
| `prob_hard05` | probability | 0.50 |
| `prob_hard09` | probability | 0.90 |
| `binary05_hard05` | binary at 0.50 | 0.50 |
| `binary09_hard09` | binary at 0.90 | 0.90 |

## Results

| Variant | P2 IoU | Active MAE (mm) | Active RMSE (mm) | Union MAE (mm) | Active volume error (%) | Active wmax error (%) |
|---|---:|---:|---:|---:|---:|---:|
| `prob_hard05` | 0.94125 | **0.30242** | **0.43677** | **0.30380** | **2.5645** | **3.0444** |
| `prob_hard09` | **0.94222** | 0.30563 | 0.44525 | 0.30942 | 2.5929 | **3.0444** |
| `binary05_hard05` | 0.94125 | 0.30357 | 0.43886 | 0.30469 | 2.5632 | 3.0638 |
| `binary09_hard09` | **0.94222** | 0.31186 | 0.45616 | 0.31223 | 2.7827 | 3.1137 |

The strict threshold-0.90 binary deployment path raises active MAE by 0.00943
mm (3.12%) relative to the original probability/0.50 interface. Raising only the
hard-support threshold while retaining probability conditioning raises MAE by
0.00320 mm (1.06%). The remaining regression is primarily caused by replacing
the probability condition seen during P3 training with a binary field.

## Decision

Use `prob_hard09` as the formal online interface: it preserves the validation-
selected 0.90 support boundary while retaining the probability condition on
which FracWidthNet was trained. Its 0.3056 mm active MAE remains close to the
published representative 0.3024 mm result, and the threshold-matched support IoU
is 0.9422. Exact-interface timing over the same 71 cases gives GPU b1/b8 and CPU
b1 medians of 7.554/3.944/78.772 ms per case. Relative to the 621.4377 s median
DDM-FVM production time, GPU b8 and CPU b1 correspond to approximately
$1.5758\times10^5$ and $7.889\times10^3$ speedups under the stated task boundary.

The five-seed core ablation remains tied to its original probability/0.50
training interface and must be labelled as such. The hard-support-versus-learned-
geometry contribution still requires E20260713-01.

## Artifacts

- `runs/E20260713-00-online-interface-audit/summary_test.json`
- `runs/E20260713-00-online-interface-audit/per_case_test.csv`
- `runs/E20260713-00-online-interface-audit/efficiency_prob_hard09.json`
- `v4/scripts/evaluate_online_p2p3_interface.py`
