# Reproducibility Levels

## Level 1: frozen inference

The terminal and time-query checkpoint pairs, minimal datasets, evaluators, expected
outputs, and SHA-256 identities are included. This level is directly executable.

## Level 2: training-path verification

The smoke dataset and fixed command exercise both training stages with a very small
budget. This verifies the software path, not convergence or paper accuracy.

## Level 3: full paper retraining

Full retraining requires the C475 terminal dataset or the 393-case process dataset,
the formal budgets in `provenance/experiments/`, and suitable GPU resources. The full
datasets are retained on the canonical server but are not included in this compact
release candidate.

## Historical boundary

The source snapshot is based on Git commit
`ba95921979d804265afb0ddab1f706bf6a691f86` plus the surviving working-tree source
frozen on 2026-07-29. Several formal scripts were untracked during historical runs,
and `v4/scripts/train_width_model.py` had local modifications. Therefore the release
source and its hashes, rather than the Git commit alone, define this candidate.
