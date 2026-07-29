# E20260711-08: Post-fix DDM-FVM multilevel convergence

## Objective

Quantify numerical-label sensitivity after the aligned-grid/injection-position fixes for one-, three-, and five-cluster cases. Spatial and temporal refinement are separated, and terminal support, front, volume, and width metrics are evaluated.

## Design

- Fixed physical domain and terminal time: `Mx=1000 m`, `Ta=300 s`, `init_time=50 s`.
- Spatial axis: `dd=8, 5, 4 m` at `dt=5 s`.
- Temporal axis: `dt=10, 5, 2.5 s` at `dd=5 m`.
- Cluster cases: N1 (`Dclu=20 m`, `Q=0.4 m3/s`), N3 (`Dclu=30 m`, `Q=0.6 m3/s`), N5 (`Dclu=30 m`, `Q=1.0 m3/s`).
- Eight new cases were run; seven matching post-fix cases from E20260709-04 and E20260709-06 were reused.
- Front discrepancy is measured per cluster in physical coordinates using symmetric Chamfer and Hausdorff distances.

## Execution

- Smoke test: 3/3 solver runs and export validators passed after using a clean output root and a 100 s terminal time.
- Full new matrix: 8/8 cases passed; no timeout or validation failure.
- Analysis: 12 pairwise comparisons, no missing source.

## Results

| Axis | Pair | abs area change | abs volume change | abs mean/max width change | front Chamfer | front Hausdorff |
|---|---|---:|---:|---:|---:|---:|
| Spatial | 8 to 5 m | 0.05--1.50% | 0.38--0.45% | 0.50--2.86% | 4.88--5.97 m | 15.30--20.22 m |
| Spatial | 5 to 4 m | 1.63--2.88% | 0.27--0.49% | 2.06--3.25% | 2.35--2.60 m | 6.71--8.25 m |
| Temporal | 10 to 5 s | 16.89--21.12% | 20.94--22.71% | 0.80--4.59% | 5.82--6.46 m | 20.00 m |
| Temporal | 5 to 2.5 s | 6.84--8.35% | 8.65--9.12% | 0.72--2.20% | 2.50--2.93 m | 10.00 m |

Spatial refinement gives stable integrated volume and a clear decrease in front distance, although area is not strictly monotone. Temporal discrepancies consistently decrease under refinement, but the 5-to-2.5 s area/volume changes remain about 7--9%; this is not sufficient to claim an asymptotic grid/time-step independent solution.

## Decision

The evidence supports the paper wording “bounded discretization sensitivity and consistent refinement trend on representative N1/N3/N5 cases.” It does **not** support “strict convergence over the production parameter domain,” “grid-independent labels,” or error relative to the continuous physical solution.

## Artifacts

- Configuration: `configs/data/ddmfvm_postfix_convergence_20260711.json`
- Source manifest: `configs/data/ddmfvm_postfix_convergence_sources_20260711.json`
- Analyzer: `v4/scripts/analyze_ddmfvm_multilevel_convergence.py`
- Machine-readable results: `runs/E20260711-08-ddmfvm-postfix-convergence/analysis/convergence_metrics.json`
- Pair table: `runs/E20260711-08-ddmfvm-postfix-convergence/analysis/convergence_pairs.csv`
