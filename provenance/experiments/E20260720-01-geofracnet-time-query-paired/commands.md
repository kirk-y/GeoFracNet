# Commands

The commands below are the formal commands. Run at most one training process per GPU because the process dataset has a large host-memory footprint.

```bash
DATA=runs/E20260617-04-physics-long-and-process-gradual/process_prod393_stride4_c160
PY=/data/workspace/.venv/bin/python
COMMON="--dataset-dir ${DATA} --backbone fno --geometry-channels 24 --width-channels 24 --geometry-epochs 160 --width-epochs 160 --patience 25 --batch-size 8 --width-scale 0.05 --lambda-active 1.0 --lambda-log 0.5 --lambda-outside 0.1 --lambda-smooth 0.02 --lambda-profile 0.1 --lambda-geom-bins 0.1 --time-scale 1800 --mix-gt-ratio 0.6 --hard-threshold 0.5 --split-seed 42"

CUDA_VISIBLE_DEVICES=0 ${PY} v4/scripts/train_geofracnet_time_query.py ${COMMON} --protocol terminal --seed 40 --out-dir runs/E20260720-01-geofracnet-time-query-paired/A_seed40
CUDA_VISIBLE_DEVICES=1 ${PY} v4/scripts/train_geofracnet_time_query.py ${COMMON} --protocol all --seed 40 --out-dir runs/E20260720-01-geofracnet-time-query-paired/B_seed40
CUDA_VISIBLE_DEVICES=0 ${PY} v4/scripts/train_geofracnet_time_query.py ${COMMON} --protocol all --seed 40 --init-geometry runs/E20260720-01-geofracnet-time-query-paired/A_seed40/geometry/model.pt --init-width runs/E20260720-01-geofracnet-time-query-paired/A_seed40/width/model.pt --out-dir runs/E20260720-01-geofracnet-time-query-paired/D_seed40
```

Repeat the paired A/B/D commands for seeds 41--44 only after the corrected single-seed gate is verified. The interpolation command uses `--protocol interp --holdout-times 215,375,535` and is launched from the terminal-pretrained checkpoint.
