# Commands

```bash
cd /root/workspace/hfse2e-model
/data/workspace/.venv/bin/python v4/scripts/calibrate_matched_single_stage.py \
  --p2-checkpoint runs/E20260714-04-full-pipeline-independent-seeds/seed40/p2_geometry/model.pt \
  --p3-checkpoint runs/E20260714-04-full-pipeline-independent-seeds/seed40/p3_mixed_from_scratch/model.pt \
  --output runs/E20260718-04-matched-single-stage/capacity_calibration.json
bash scripts/experiments/submission_evidence/run_matched_single_stage.sh
bash scripts/experiments/submission_evidence/finalize_matched_single_stage.sh
```

The training launcher waits for `E20260718-03`; the finalizer waits for the five
training seeds. Monitor with:

```bash
find runs/E20260718-04-matched-single-stage/state -maxdepth 1 -type f -printf '%f\n'
tail -f runs/E20260718-04-matched-single-stage/launcher.log
```
