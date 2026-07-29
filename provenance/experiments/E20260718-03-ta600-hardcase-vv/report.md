# E20260718-03: Ta600 Five-Cluster Hard-Case V&V

> Status: accepted-as-sensitivity-with-residual-caveat  
> Date: 2026-07-18  
> Owner: Codex

## Question

Are difficult five-cluster terminal labels stable under spatial and temporal
refinement at 600 s, and what final coupling residual remains at each solve?

## Design

Use one fixed N5 coupled case with `Q=1.0 m3/s`, `fk=3e-8`, `Dclu=30 m` and
50-s PKN initialization. Spatial levels are dd=8/5/4 m at dt=5 s. Temporal
levels are dt=10/5/2.5 s at dd=5 m. All cases run to 600 s.

The solver now records a lightweight row after every coupled call: active system
size, time, outer iteration, coupling iterations, final update residual,
tolerance and convergence flag. Dense residual matrices are not copied by this
diagnostic.

## Acceptance

- residual-export smoke compiles and produces finite, non-empty rows;
- all five long cases complete export validation without silent fallback;
- residual coverage and non-converged calls are reported;
- geometry/front/area/volume/mean-width/max-width refinement deltas are reported;
- strict convergence language requires decreasing deltas, width changes <=5%
  and area/volume changes <=10% for fine versus reference.

## Commands

```bash
cmake --build DDM-FVM/HydraulicFracuringSimulation/build -j2
CUDA_VISIBLE_DEVICES=1 /data/workspace/.venv/bin/python \
  scripts/data/run_physics_validation_cases.py \
  --config configs/data/ddmfvm_ta600_hardcase_vv_smoke_20260718.json
/data/workspace/.venv/bin/python v4/scripts/validate_solver_residual_log.py \
  --dataset-root datasets/ddmfvm_ta600_hardcase_vv_smoke_20260718 \
  --output runs/E20260718-03-ta600-hardcase-vv/smoke_residual_summary.json \
  --require-final-converged
```

## Results

All five Ta=600 s cases completed and passed export validation. For spatial
refinement, medium-to-fine changes were 1.840% in area, 0.241% in volume,
2.119% in mean width and 2.373% in maximum width; front Chamfer and Hausdorff
distances fell from 6.111/22.136 m to 2.845/9.220 m. For temporal refinement,
medium-to-fine changes were 3.529% in area, 4.529% in volume, 0.966% in mean
width and 1.163% in maximum width; front distances fell from 3.982/15.000 m to
2.102/10.000 m. The fine/reference field-integral gates pass, but spatial area
and volume changes are not strictly monotone, so the result supports bounded
sensitivity rather than grid/time-step independence.

Residual coverage is complete but exposes a solver limitation. Depending on
the discretization, the last outer call failed the 1e-3 coupling tolerance at
7/50 to 159/230 solved times. The fine-time case had the largest final residual
(16.8402). These completed labels are suitable for a fixed-discretization
surrogate audit, but the result does not establish a converged continuous-
physics reference solution.

The shared `run_summary.json` lost three rows because the two GPU workers wrote
it concurrently. The five per-worker records, final fields and validation logs
were retained; the merged summary was reconstructed from those immutable logs.
