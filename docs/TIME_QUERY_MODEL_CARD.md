# Time-query Model Card

## Frozen model

The representative time-query release is protocol B, seed 40, from
`E20260720-01-geofracnet-time-query-paired`. It uses Process Supervision at all eight
stored process times and the same FracGeometryNet-to-FracWidthNet cascade as the
terminal model.

The query-time features are absolute time divided by 1800 s, its square root, and a
normalized `log1p` transform. The raw numerical-simulation terminal time is removed
from the condition vector. FracWidthNet is evaluated using predicted geometry only.

## Minimal test

`artifacts/time_query_minimal_test/dataset.npz` contains five cases from the formal
split-seed-42 test set and eight snapshots per case at 55, 135, 215, 295, 375, 455,
535, and 595 s. The test split contains no five-cluster cases, so the subset preserves
strict test isolation and covers one to four clusters instead of adding a training
case for cosmetic coverage.

Run:

```bash
python scripts/evaluate_geofracnet_time_query.py \
  --run-dir artifacts/checkpoints/time_query_all_times_seed40 \
  --dataset-dir artifacts/time_query_minimal_test \
  --output results/time_query_minimal_test.json \
  --batch-size 8 \
  --device auto
```

On the frozen CPU reference, the 40 snapshots give a mean geometry IoU of 0.9586 and
a mean fracture-domain width MAE of 0.226 mm. These subset metrics verify the released
checkpoint; the five-seed paper estimates remain in the experiment report.

## Scope

This checkpoint supports time-conditioned prediction inside the supervised
55--595 s interval. It does not establish zero-shot extrapolation beyond 600 s. The
1200 s small-sample adaptation experiment is retained as separate evidence and is not
silently merged into this checkpoint.
