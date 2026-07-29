# E20260713-01: Hard-support and geometry-conditioning core ablation

> Status: completed-accepted  
> Date: 2026-07-13  
> Owner: codex  
> Related registry row: `E20260713-01-hard-support-geometry-ablation`

## 1. Research Question

宽度模块的收益中，有多少来自网络学习终态几何条件，又有多少来自确定性的硬支持域截断？

## 2. Hypothesis

完整几何条件应同时改善裂缝内部宽度重建和空间定位；硬支持域主要消除域外泄漏。若仅依赖硬截断即可复现完整模型的 active MAE，则论文不能把主要收益归因于几何条件学习。

## 3. Relation To Previous Experiments

| Experiment | Evidence reused | Remaining ambiguity |
|---|---|---|
| `E20260625-01` | Direct-W、Pred-only 和 Mixed 的 seed-40 基线 | 几何输入与硬支撑同时变化 |
| `E20260709-01` | Direct-W、Pred-only、Mixed 五种子稳定性 | 仍未单独关闭硬支撑 |
| `E20260713-00` | 正式在线阈值接口 | 不涉及重新训练和机制消融 |

## 4. Data And Split

- C475，固定 split seed 40，train/val/test 比例 0.70/0.15/0.15，测试集 71 个工况。
- P3 训练使用 predicted/GT geometry=40/60；验证和测试始终使用 predicted geometry。
- 模型种子先固定为 40；新对比达到 0.01 mm 门禁或改变结论时扩展 seeds 41--44。

## 5. Controlled Variants

| Variant | Network sees terminal geometry | Hard support | Status |
|---|---|---:|---|
| Direct-W | no | no | existing |
| Geometry-no-hard | mask + SDF + boundary distance | no | completed |
| Mask-hard-only | no; mask is hidden from network | yes, postprocessing only | completed |
| Pred-only-full | predicted full geometry | yes | existing |
| Mixed-full | predicted/GT full geometry | yes | existing main model |

`Mask-hard-only` 在数据加载时将终态 mask、SDF 和边界距离通道全部清零；原始 mask 以独立的 `support_mask` 张量保留，只允许进入输出截断，不进入 FNO。由此避免了“名为 hard-only、实际仍让网络看到 mask”的信息泄漏。

## 6. Fixed Training Budget

FNO-FiLM，base channels 24，120 epochs，batch size 8，与正式 seed-40 P3 使用相同 warm start、优化器、split 和基础损失。`Geometry-no-hard` 保留 geometry-bin loss；`Mask-hard-only` 因网络不可见边界距离而关闭该项。

## 7. Metrics

主指标为 test active MAE/RMSE；辅助指标为 active log MAE、域外宽度、相对体积/平均宽度/最大宽度误差。所有宽度展示统一换算为 mm。

## 8. Seed-40 Results

| Variant | Active MAE (mm) | Active RMSE (mm) | Outside width (mm) |
|---|---:|---:|---:|
| Direct-W | 0.3598 | 0.5088 | 0.004386 |
| Geometry-no-hard | 0.3107 | 0.4403 | 0.001910 |
| Mask-hard-only | 0.3634 | 0.5162 | 0.000611 |
| Pred-only-full | 0.3163 | 0.4523 | 0.000540 |
| Mixed-full | **0.3024** | **0.4368** | 0.000574 |

Seed-40 下，完整模型相对 Geometry-no-hard 的 active MAE 改善 0.0083 mm，低于 0.01 mm 门禁，但域外宽度降低约 70%；相对 Mask-hard-only 改善 0.0610 mm，表明终态几何条件学习具有独立贡献。按预注册规则扩展 seeds 41--44，避免用单种子夸大较小的硬支撑收益。

## 9. Five-Seed Results

| Variant | Active MAE (mm) | Active RMSE (mm) | Outside width (mm) | Volume error (%) |
|---|---:|---:|---:|---:|
| Direct-W | 0.3479±0.0086 | 0.4916±0.0111 | 0.004704 | 2.843 |
| Geometry-no-hard | 0.3125±0.0031 | 0.4431±0.0024 | 0.001993 | 2.819 |
| Mask-hard-only | 0.3625±0.0074 | 0.5135±0.0092 | 0.000622 | 2.788 |
| Pred-only-full | 0.3136±0.0039 | 0.4482±0.0037 | 0.000535 | 2.850 |
| Mixed-full | **0.3067±0.0035** | **0.4405±0.0031** | 0.000543 | **2.726** |

五种子配对结果中，Mixed-full 相对 Geometry-no-hard 和 Mask-hard-only 均为 5/5 获胜；Geometry-no-hard 相对 Direct-W 也为 5/5 获胜。Mask-hard-only 相对 Direct-W 为 0/5 获胜，说明只增加确定性裁剪并不能复现学习型几何条件的宽度精度收益。

## 10. Hierarchical Bootstrap

| Comparison | Metric | Mean delta (mm) | 95% CI (mm) | P(lower) |
|---|---|---:|---:|---:|
| Mixed-full vs Geometry-no-hard | active MAE | -0.00579 | [-0.01399, 0.00222] | 0.9260 |
| Mixed-full vs Geometry-no-hard | outside width | -0.001450 | [-0.001716, -0.001209] | 1.0000 |
| Mixed-full vs Mask-hard-only | active MAE | -0.05585 | [-0.08026, -0.03220] | 1.0000 |
| Geometry-no-hard vs Direct-W | active MAE | -0.03541 | [-0.06555, -0.00325] | 0.9845 |
| Mask-hard-only vs Direct-W | active MAE | 0.01465 | [-0.00195, 0.03296] | 0.0419 |

## 11. Decision

`accepted`

- 学习型终态几何条件是 active MAE 改善的主要来源，具有两个相互独立且区间排除零差异的对比证据。
- 硬支持域对 active MAE 的改善较小且分层 CI 跨零，不应写成主要精度模块。
- 硬支持域将域外宽度降低 72.7%，且 CI 完全小于零；其论文定位应是支持域一致性与裂缝外泄漏控制。
- `Mask-hard-only` 关闭 geometry-bin loss，因此该对比评价的是“完整几何条件包”而非单一输入通道；正文与 provenance 必须保留这一边界。

## 12. Reproduction Checklist

- [x] 实验已 dry-run 并注册。
- [x] 数据、split、seed、模型和固定预算已记录。
- [x] 新接口保持旧实验默认行为不变。
- [x] 1 epoch smoke test 通过；两条路径均完成训练、checkpoint 重载和逐样本评估。
- [x] seed-40 正式训练完成并生成统一五组对比表。
- [x] seeds 41--44 扩展完成。
- [x] 五种子汇总和 50,000 次分层 bootstrap 已生成。
- [x] 指标和结论回填注册表、论文及本报告。

## 13. Verification

- Git baseline: `9511afdd3f4fd76ef61dfe23ae80251e4180af41` on `codex/docs-experiment-governance`; dirty worktree snapshot recorded under the run directory.
- Hardware: two NVIDIA GeForce RTX 3090 GPUs; each seed trained Geometry-no-hard and Mask-hard-only concurrently on separate GPUs.
- Legacy checkpoint regression: the modified evaluator reproduced the existing seed-40 Mixed active MAE exactly (`0.00030242495534328325 m`, delta `0.0`).
- Python/Bash syntax checks passed; the paper numeric audit passed 25 canonical claims with zero missing or stale values.
- `manuscript_zh.tex` (39 pages) and `supplementary_zh.tex` (8 pages) compile without undefined references, LaTeX errors, Emergency stops, or Overfull boxes.
