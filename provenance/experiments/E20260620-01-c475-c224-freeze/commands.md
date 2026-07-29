# Commands

```bash
cd /root/workspace/hfse2e-model
bash runs/E20260620-01-c475-c224-freeze/run_freeze_pipeline.sh
```

Background launch:

```bash
cd /root/workspace/hfse2e-model
nohup bash runs/E20260620-01-c475-c224-freeze/run_freeze_pipeline.sh \
  > runs/E20260620-01-c475-c224-freeze/nohup_freeze.log 2>&1 < /dev/null &
echo $!
```

Monitor:

```bash
tail -f runs/E20260620-01-c475-c224-freeze/nohup_freeze.log
tail -n 80 runs/E20260620-01-c475-c224-freeze/logs/train_p2_online.log
df -h /root/workspace
```
