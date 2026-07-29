# GeoFracNet

GeoFracNet is a geometry-conditioned neural surrogate for a full three-dimensional,
multi-cluster hydraulic-fracture propagation model. It first predicts the fracture
support and signed-distance fields with FracGeometryNet, then reconstructs fracture
widths with FracWidthNet using the predicted geometry as an explicit condition.

This directory is a reproducibility-oriented release candidate. It contains the
inference and training source, one representative terminal checkpoint pair, a
five-case verification dataset, expected metrics, and provenance records for the
paper experiments. The complete C475 and time-conditioned training datasets are not
included because of their size.

Release snapshot: `v0.1.0-rc1`.

## Scope

The included terminal model maps a 50 s PKN-type initial state and a condition vector
to fracture geometry and width fields at 600 s. The verification subset contains five
held-out synthetic cases with one to five fracture clusters.

The package supports these bounded claims:

- terminal inference with the frozen seed-40 GeoFracNet cascade;
- separate geometry and fracture-domain width metrics;
- deterministic comparison with the recorded expected outputs;
- inspection of the training and evaluation implementation used by the paper.

It does not establish field-data validity, cross-solver generalization, arbitrary
three-dimensional topology prediction, or zero-shot long-time extrapolation.

## Quick Start

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/evaluate_terminal.py \
  --field-dataset artifacts/minimal_test \
  --p2-checkpoint artifacts/checkpoints/terminal_seed40/geometry/model.pt \
  --p3-checkpoint artifacts/checkpoints/terminal_seed40/width/model.pt \
  --out-dir results/minimal_test \
  --split all \
  --device auto
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`; the evaluation command is otherwise unchanged apart
from line continuation syntax.

Compare the generated `results/minimal_test/per_case_all.csv` and
`summary_all.json` with the files under `artifacts/minimal_test/expected/`.

Run the automated regression check with:

```bash
python scripts/verify_expected.py results/minimal_test/per_case_all.csv
```

The frozen CPU reference contains 20 rows: five cases evaluated with four geometry
interface variants. The default `prob_hard05` variant gives a mean geometry IoU of
0.9293 and a mean fracture-domain width MAE of 0.3268 mm on this small verification
subset. These five-case values are regression targets, not paper-level estimates.

## Time-query Verification

The release also contains the formal all-time Process Supervision checkpoint and a
five-case, eight-time test subset. See `docs/TIME_QUERY_MODEL_CARD.md` for the command,
metrics, and claim boundary.

## Training Smoke Test

Run `python scripts/run_smoke_training.py` to exercise both training stages on the
included 10-case dataset. This test verifies the training path and checkpoint output;
it does not reproduce converged paper accuracy. See `docs/SMOKE_TRAINING.md`.

## Directory Layout

```text
GeoFracNet/
  artifacts/
    checkpoints/terminal_seed40/  representative FracGeometryNet/FracWidthNet weights
    minimal_test/                 five held-out cases and expected metrics
  docs/                           model, dataset, and evidence documentation
  provenance/experiments/         experiment reports, commands, and configurations
  scripts/                        training, evaluation, and dataset preparation code
  src/                            model and loss implementations
  results/                        generated locally; not a release artifact
```

See `ARTIFACTS.md` for the binary-asset provenance and distribution boundary.
Exact and compatible environments are documented under `environment/`.
The Chinese data and result reproduction guide is available at
`docs/DATA_REPRODUCTION_zh.md`.

## Training Data

The full paper evidence uses 475 accepted terminal cases, 393 process-supervision
cases, and separate long-time adaptation/evaluation sets. Their sizes and canonical
server locations are documented in `docs/EXPERIMENT_EVIDENCE.md`. The five-case
subset is for verification only and must not be used to retrain the model.

## Reproducibility Boundary

The checkpoints and minimal dataset are release assets rather than normal Git source
files. The parent repository ignores `*.pt` and `*.npz`; publish them through Git LFS,
an archived release, or an institutional data repository together with
`SHA256SUMS`.

Some historical experiments were run from a dirty working tree. This package freezes
the server files that remained available on 2026-07-29 and reproduces the frozen
inference path. It is not a cryptographically complete reconstruction of every
historical training workspace.

The expected files were generated on CPU and are bitwise repeatable in the tested
environment. GPU kernels or different numerical libraries can produce small changes
near the support threshold. Use a documented numerical tolerance when verifying on a
different hardware or software stack.

## License

No open-source license has been selected yet. See `LICENSE_PENDING.md`. A license
must be chosen before public release; otherwise third parties do not receive legal
permission to reuse the code.
