# Commands

```bash
CUDA_VISIBLE_DEVICES=1 /data/workspace/.venv/bin/python v4/scripts/evaluate_online_p2p3_interface.py --field-dataset runs/E20260624-04-p2p3-nop1-stable-time/field_nop1_c224 --p2-checkpoint runs/E20260624-04-p2p3-nop1-stable-time/p2_nop1_fno_s40_e120/model.pt --p3-checkpoint runs/E20260624-04-p2p3-nop1-stable-time/p3_nop1_mix_pred40_gt60_s40_e120_initstable/model.pt --out-dir runs/E20260713-00-online-interface-audit
```
