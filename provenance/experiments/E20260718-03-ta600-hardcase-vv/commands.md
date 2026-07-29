# Commands

```bash
cd /root/workspace/hfse2e-model
cmake --build DDM-FVM/HydraulicFracuringSimulation/build -j2
bash scripts/experiments/submission_evidence/run_ta600_hardcase_vv.sh
```

The launcher waits for `E20260718-01` to finish. Monitor with:

```bash
find runs/E20260718-03-ta600-hardcase-vv/state -maxdepth 1 -type f -printf '%f\n'
tail -f runs/E20260718-03-ta600-hardcase-vv/launcher.log
```
