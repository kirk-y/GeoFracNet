# Commands

Smoke test:

```bash
EPOCHS=1 SEED=40 bash v4/scripts/run_hard_support_geometry_ablation.sh
```

Formal seed-40 gate:

```bash
EPOCHS=120 SEED=40 nohup bash v4/scripts/run_hard_support_geometry_ablation.sh \
  > runs/E20260713-01-hard-support-geometry-ablation/nohup_seed40_gate.log 2>&1 < /dev/null &
```

Monitor:

```bash
tail -n 40 runs/E20260713-01-hard-support-geometry-ablation/logs/geometry_no_hard_s40_e120.log
tail -n 40 runs/E20260713-01-hard-support-geometry-ablation/logs/mask_hard_only_s40_e120.log
nvidia-smi
```

Five-seed expansion after the seed-40 gate:

```bash
EPOCHS=120 nohup bash v4/scripts/run_hard_support_geometry_seed_expansion.sh \
  > runs/E20260713-01-hard-support-geometry-ablation/nohup_seed_expansion.log 2>&1 < /dev/null &
```
