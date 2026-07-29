# E20260718-02: Five-Seed Formal Deployment Interface Audit

> Status: accepted  
> Date: 2026-07-18  
> Owner: Codex

## Question

Are all five independently trained terminal pipelines stable under the formal
probability-geometry and 0.90 hard-support online interface?

## Design

Freeze the five complete P2/P3 pipelines from seeds 40--44. Evaluate every seed
on the same 71 C475 test cases with `prob_hard05` and `prob_hard09`. No training,
threshold selection or checkpoint selection is performed here.

## Acceptance

- all five seeds use identical case IDs;
- report IoU, Dice, front distance, active/union width errors, volume error and
  outside/false-positive width for both thresholds;
- report paired 0.90-minus-0.50 deltas;
- formal 0.90 gate: mean IoU >= 0.92 and mean active MAE <= 0.35 mm.

## Command

```text
command: GPU=1 bash scripts/experiments/submission_evidence/run_five_seed_deployment_interface.sh
run dir: runs/E20260718-02-five-seed-deployment-interface
```

## Results

| Interface | P2 IoU | Active MAE (mm) | RMSE (mm) | Union MAE (mm) | Outside width (mm) |
|---|---:|---:|---:|---:|---:|
| probability + hard 0.50 | 0.935199 +/- 0.003864 | 0.320843 +/- 0.010041 | 0.459206 +/- 0.013307 | 0.323416 +/- 0.009095 | 0.000677 +/- 0.000129 |
| probability + hard 0.90 | **0.937758 +/- 0.002077** | 0.323831 +/- 0.010558 | 0.467558 +/- 0.015120 | 0.329438 +/- 0.009715 | **0.000592 +/- 0.000106** |

Raising the final support threshold from 0.50 to 0.90 increases active MAE by
0.002989 mm on average while reducing mean width outside the true support by
0.000085 mm. The formal 0.90 interface passes both preregistered gates.

## Decision

Accept probability geometry plus 0.90 hard support as the formal deployment
interface. Keep the 0.50 mechanism experiments explicitly labelled as controlled
ablation results rather than online performance.

## Reproduction Checklist

- [x] Registered before launch.
- [x] Five checkpoint identities fixed.
- [x] Exact command and metrics fixed.
- [x] Five evaluations completed.
- [x] Aggregate table completed.
- [ ] Registry decision updated.
