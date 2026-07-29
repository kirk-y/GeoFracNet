# Commands

Launch from the repository root:

```bash
nohup bash runs/E20260714-06-reviewer2-rigor-extension/run_all.sh \
  > runs/E20260714-06-reviewer2-rigor-extension/nohup.log 2>&1 < /dev/null &
echo $! > runs/E20260714-06-reviewer2-rigor-extension/pipeline.pid
```

Monitor:

```bash
tail -80 runs/E20260714-06-reviewer2-rigor-extension/logs/master.log
nvidia-smi
find runs/E20260714-06-reviewer2-rigor-extension/state -maxdepth 1 -type f -printf '%f\n' | sort
```

Rebuild summaries after all runs complete:

```bash
CUDA_VISIBLE_DEVICES=0 /data/workspace/.venv/bin/python \
  v4/scripts/summarize_reviewer2_rigor_extension.py \
  --run-dir runs/E20260714-06-reviewer2-rigor-extension \
  --bootstrap-draws 50000
```
