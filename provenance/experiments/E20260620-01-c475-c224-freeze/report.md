# E20260620-01-c475-c224-freeze: C475 224-crop three-stage data freeze

> Status: running
> Date: 2026-06-20
> Owner: Codex
> Related registry row: `E20260620-01-c475-c224-freeze`

---

## 1. Summary

Refresh the canonical 224-crop three-stage terminal dataset stack after the large repaired Ta600 physics export reached its current final accepted set. This replaces the earlier 461-sample freeze from `E20260619-03-c224-three-stage-freeze` with a dataset generated from the latest accepted production cases.

---

## 2. Research Question

```text
Can the 224-crop P1/P2/P3 data stack be refreshed from the completed 475-case production export?
```

---

## 3. Hypothesis

```text
The E19-03 freeze recipe should rebuild cleanly with more samples because the loader filters accepted states and the final export uses the same repaired physics schema. The larger accepted set should improve or at least stabilize downstream P1/P2/P3 metrics.
```

---

## 4. Relation To Previous Experiments

| Previous experiment | What it showed | How this experiment differs |
|---|---|---|
| `E20260619-03-c224-three-stage-freeze` | Rebuilt a 461-sample 224-crop freeze and restored the FVM/DDM augmented P3 route | Reruns the same recipe after the production export reached 475 accepted cases |
| `E20260619-04-c224-stable-backbone` | Accepted a stable mixed-geometry terminal P3 backbone on the 461-case freeze | This experiment only prepares the refreshed data basis for the next backbone rerun |

---

## 5. Data

```text
dataset_id: ds_ddmfvm_repaired_ta600_physics_v2/production_initial -> E20260620-01-c475-c224-freeze
dataset_path: /root/workspace/hfse2e-model/datasets/ds_ddmfvm_repaired_ta600_physics_v2/production_initial
simulator_version: repaired scalar-root Ta600 production export, compact physics_npz v2
export_script: production export from E20260614-07 / current production_initial folder
export_config: balanced 500-case Ta600 queue with post-run accepted-state filtering
case_count: expected 475 accepted raw cases before loader-specific gates
time_points: terminal Ta600 for this freeze
train_split: script default/fixed seed 40 where applicable
val_split: script default/fixed seed 40 where applicable
test_split: script default/fixed seed 40 where applicable
failed_case_policy: only accepted state files are loaded; failed/invalid cases remain excluded
normalization: unchanged from E19-03 scripts
```

---

## 6. Model And Config

```text
model: staged P1 OOF macro -> P2 online FNO-FiLM geometry -> P3 width datasets
code_paths:
  v4/scripts/build_production_physics_dataset.py
  v4/scripts/build_oof_terminal_macro_predictions.py
  v4/scripts/build_online_p1_field_dataset.py
  v4/scripts/train_global_field_model.py
  v4/scripts/build_width_dataset.py
  v4/scripts/build_width_dataset_from_field_model.py
  v4/scripts/augment_terminal_fvm_fields.py
  v4/scripts/augment_terminal_ddm_fields.py
config_path: docs/experiments/E20260620-01-c475-c224-freeze/config.yaml
important_overrides: crop_size=224, step_stride=4, seed=40, P2 FNO-FiLM e30, DDM rows_per_case=16
baseline: E20260619-03-c224-three-stage-freeze
```

---

## 7. Command And Environment

```text
git_commit: recorded in runs/E20260620-01-c475-c224-freeze/git.txt before launch
branch: codex/docs-experiment-governance
server: /root/workspace/hfse2e-model
gpu: server default CUDA selection
python: /data/workspace/.venv/bin/python
environment: existing project virtual environment
seed: 40
command: bash runs/E20260620-01-c475-c224-freeze/run_freeze_pipeline.sh
run_dir: /root/workspace/hfse2e-model/runs/E20260620-01-c475-c224-freeze
```

---

## 8. Metrics

| Metric | Value | Notes |
|---|---:|---|
| raw accepted cases | 475 | From current production export summary/state audit |
| frozen samples | pending | To be read from `freeze_manifest.json` |
| P1 test mean relative MAE | pending | To be read from `p1_oof_terminal_macro_metrics.json` |
| P2 test IoU | pending | To be read from `p2_online_oof_fno_seed40_e30/metrics.json` |
| pred-geometry P3 dataset mean IoU | pending | To be read from width dataset summary |

---

## 9. Results And Observations

Pending run completion.

---

## 10. Decision

```text
pending
```

Reason:

```text
The run has been registered and queued; acceptance requires manifest and sanity metrics.
```

Next action:

```text
After completion, start E20260620-02 stable backbone rerun using the refreshed freeze.
```

---

## 11. Reproduction Checklist

- [x] Exact command recorded.
- [x] Config copied or linked.
- [x] Dataset ID and path recorded.
- [x] Seed recorded.
- [x] Run directory recorded.
- [ ] Exact git commit recorded on server at launch.
- [ ] Train/val/test split recorded from generated summaries.
- [ ] Metrics copied into this report.
- [ ] Decision entered in `docs/EXPERIMENT_REGISTRY.md`.
