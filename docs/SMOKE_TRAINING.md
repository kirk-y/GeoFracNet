# Small-scale Training Reproduction

## Purpose

The smoke-training package verifies that the released source can load process data,
train FracGeometryNet and FracWidthNet, save both checkpoints, reload them, and
evaluate the cascade. It is not a reduced paper experiment and its accuracy must not
be compared with the fully converged models.

## Data

`artifacts/smoke_train/dataset.npz` contains 10 cases and 80 snapshots. Two cases are
selected for each cluster count from one to five. The fixed smoke split contains six
training, two validation, and two test cases.

## Run

From the release root:

```bash
python scripts/run_smoke_training.py
```

The command uses a small ResUNet backbone, eight base channels, and four optimizer
updates for each subnetwork. On the reference RTX 3090 environment it took about two
seconds after imports and data loading.

## Acceptance criteria

The run passes when all of these files are produced:

```text
results/smoke_train/geometry/model.pt
results/smoke_train/width/model.pt
results/smoke_train/protocol.json
results/smoke_train/metrics.json
```

Both checkpoints must load successfully and every reported metric must be finite.
The frozen reference metadata under `artifacts/smoke_train/expected/` records the
tested protocol, but metric equality is not required because this intentionally tiny
optimization budget is sensitive to hardware and library details.
