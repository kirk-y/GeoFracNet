# Source Provenance

This release candidate was assembled from the canonical server workspace
`/root/workspace/hfse2e-model` on 2026-07-29.

The terminal checkpoints come from:

```text
runs/E20260714-04-full-pipeline-independent-seeds/seed40/p2_geometry/model.pt
runs/E20260714-04-full-pipeline-independent-seeds/seed40/p3_mixed_from_scratch/model.pt
```

The five-case dataset is sliced without transformation from:

```text
runs/E20260624-04-p2p3-nop1-stable-time/field_nop1_c224/dataset.npz
```

Expected metrics are regenerated with the packaged evaluator, not copied from a paper
table. The original full-test reference is
`runs/E20260718-02-five-seed-deployment-interface/seed40/`.

Historical training runs recorded dirty Git workspaces, and some submission-evidence
scripts were not tracked at run time. The package therefore freezes the surviving
source files and validates inference, but the historical commit ID alone is not a
complete training-source identifier. `SHA256SUMS` is the authoritative integrity list
for this assembled directory.

