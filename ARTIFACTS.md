# Release Assets

## Included binary assets

| Asset | Provenance | Purpose |
|---|---|---|
| `artifacts/checkpoints/terminal_seed40/geometry/model.pt` | `E20260714-04`, seed 40, `p2_geometry` | Frozen FracGeometryNet weights |
| `artifacts/checkpoints/terminal_seed40/width/model.pt` | `E20260714-04`, seed 40, `p3_mixed_from_scratch` | Frozen FracWidthNet weights |
| `artifacts/minimal_test/dataset.npz` | Five cases sliced from the C475 terminal dataset | Inference verification only |
| `artifacts/minimal_test/expected/` | Regenerated with the packaged evaluator on CPU | Regression-test reference |
| `artifacts/checkpoints/time_query_all_times_seed40/` | `E20260720-01`, formal protocol B, seed 40 | Frozen time-query model |
| `artifacts/time_query_minimal_test/` | Five formal test cases at eight query times | Time-query verification |
| `artifacts/smoke_train/` | Ten cases with four-update reference metadata | Training-path verification |

The checkpoint files are approximately 9.2 MB each and the compressed verification
dataset is approximately 1.1 MB. Their exact byte-level identities are recorded in
`SHA256SUMS`.

## Full evidence retained outside this package

The full terminal dataset contains 475 accepted cases. Process-supervision and
long-time adaptation datasets are also retained in the canonical project workspace.
They are not copied here because this package is intended to remain a small
verification release. Canonical paths and experiment identifiers are listed in
`docs/EXPERIMENT_EVIDENCE.md` and `provenance/experiments/`.

## Distribution

The parent repository ignores `*.pt` and `*.npz`. A public release must distribute
the assets through Git LFS, a versioned release archive, or a research data
repository, and must retain `SHA256SUMS` beside them. The code and data license is
still pending; see `LICENSE_PENDING.md`.
