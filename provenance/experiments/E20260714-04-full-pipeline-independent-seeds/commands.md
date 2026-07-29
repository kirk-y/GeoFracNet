# Commands

Launch:

```bash
cd /root/workspace/hfse2e-model
nohup bash runs/E20260714-04-full-pipeline-independent-seeds/run.sh \
  > runs/E20260714-04-full-pipeline-independent-seeds/nohup.log 2>&1 < /dev/null &
echo $! > runs/E20260714-04-full-pipeline-independent-seeds/pipeline.pid
```

Monitor:

```bash
tail -f runs/E20260714-04-full-pipeline-independent-seeds/logs/master.log
nvidia-smi
```

The case split remains fixed at seed 40. Seeds 40--42 affect model
initialization and training order only.

After the matching P2/mixed pipelines finish, launch from-scratch Direct-W and
Pred-only controls:

```bash
nohup bash runs/E20260714-04-full-pipeline-independent-seeds/run_width_controls.sh \
  > runs/E20260714-04-full-pipeline-independent-seeds/nohup_width_controls.log 2>&1 < /dev/null &
echo $! > runs/E20260714-04-full-pipeline-independent-seeds/width_controls.pid
```
