# GeoFracNet 数据与结果复现说明

## 1. 复现范围

本仓库提供三个相互独立的复现层级：

1. **终态推理复现**：使用冻结的 FracGeometryNet 和 FracWidthNet 权重，对
   5 个留出工况预测 600 s 附近的裂缝几何场与宽度场。
2. **时间查询复现**：使用 Process Supervision 训练得到的冻结模型，对
   5 个测试工况在 55--595 s 的 8 个时刻进行查询。
3. **训练链路复现**：使用 10 个工况、80 个快照执行小预算训练，验证数据加载、
   两阶段优化、检查点保存、重新加载和级联评价是否正常。

最小数据用于软件和结果核验，不用于重新估计论文精度。完整论文训练仍需服务器上
保留的 C475 终态数据和 393 工况过程数据。

## 2. 获取二进制资产

模型权重和 NPZ 数据由 Git LFS 管理。克隆仓库后执行：

```bash
git lfs install
git lfs pull
```

若缺少 LFS 对象，`*.pt` 和 `*.npz` 将只是文本指针，不能用于推理或训练。

## 3. 环境与完整性

建议使用 Python 3.12。经验证的服务器环境为 PyTorch 2.11.0+cu128、NumPy
2.4.3、SciPy 1.17.1、CUDA 12.8 和 NVIDIA RTX 3090。精确环境信息见
`environment/runtime.json` 和 `environment/requirements-lock.txt`。

安装兼容依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

验证发布文件：

```bash
sha256sum -c SHA256SUMS
```

Windows 可使用 PowerShell 的 `Get-FileHash -Algorithm SHA256` 对照
`SHA256SUMS`。

## 4. 数据包说明

### 4.1 终态最小测试集

文件：`artifacts/minimal_test/dataset.npz`

- 工况数：5；
- 簇数覆盖：1--5；
- 空间输入：`x_field`，形状为 `5 x 32 x 224 x 224`；
- 条件向量：`x_vec`，形状为 `5 x 19`；
- 标签：`y_mask`、`y_sdf` 和 `y_width`，每项形状为
  `5 x 5 x 224 x 224`；
- 宽度单位：m，评价时转换为 mm；
- 原始划分：split seed 40 的测试集。

精确工况编号、数组类型和来源见 `artifacts/minimal_test/manifest.json`。

### 4.2 时间查询最小测试集

文件：`artifacts/time_query_minimal_test/dataset.npz`

- 工况数：5；快照数：40；
- 查询时刻：55、135、215、295、375、455、535 和 595 s；
- 所有工况均来自 split seed 42 的正式测试集；
- 严格测试集中没有五簇工况，因此该子集覆盖 1--4 簇，不使用训练工况补齐五簇。

### 4.3 小规模训练集

文件：`artifacts/smoke_train/dataset.npz`

- 工况数：10；快照数：80；
- 1--5 簇各选择 2 个工况；
- 固定划分为 6 个训练、2 个验证和 2 个测试工况；
- 仅用于验证训练代码链路，不用于报告科学性能。

## 5. 终态推理复现

```bash
python scripts/evaluate_terminal.py \
  --field-dataset artifacts/minimal_test \
  --p2-checkpoint artifacts/checkpoints/terminal_seed40/geometry/model.pt \
  --p3-checkpoint artifacts/checkpoints/terminal_seed40/width/model.pt \
  --out-dir results/minimal_test \
  --split all \
  --device auto

python scripts/verify_expected.py results/minimal_test/per_case_all.csv
```

冻结 CPU 参考中，默认 `prob_hard05` 接口的平均几何 IoU 为 0.9293，裂缝域
宽度 MAE 为 0.3268 mm。五工况结果是回归测试目标，不替代论文完整测试集统计。

## 6. 时间查询复现

```bash
python scripts/evaluate_geofracnet_time_query.py \
  --run-dir artifacts/checkpoints/time_query_all_times_seed40 \
  --dataset-dir artifacts/time_query_minimal_test \
  --output results/time_query_minimal_test.json \
  --batch-size 8 \
  --device auto
```

冻结 CPU 参考中，40 个快照的平均几何 IoU 为 0.9586，裂缝域宽度 MAE 为
0.226 mm。该检查点验证监督时间范围内的 time-conditioned prediction，不证明
600 s 以外的零样本外推。

## 7. 小规模训练复现

```bash
python scripts/run_smoke_training.py
```

成功标准如下：

- 生成 `results/smoke_train/geometry/model.pt`；
- 生成 `results/smoke_train/width/model.pt`；
- 生成 `protocol.json` 和 `metrics.json`；
- 两个检查点可以重新加载；
- 所有评价指标为有限值。

该命令对两个子网络各执行 4 次优化更新。低精度属于预期现象，不能据此评价模型
是否收敛。

## 8. 完整论文数据来源

完整数据由全三维多簇水力裂缝扩展模型 3D-MCHF 生成，并转换为神经网络所需的
网格场。发布候选包未复制大规模数据，但服务器保留以下证据：

- 475 个接受工况的终态数据和原始生产导出；
- 393 个工况、3144 个快照的 600 s 过程数据；
- 独立 1200 s 评价数据和 25/148 工况适配数据；
- 接受/拒绝记录、参数采样配置、划分种子及逐工况结果。

数据冻结流程见
`provenance/experiments/E20260620-01-c475-c224-freeze/`，时间查询流程见
`provenance/experiments/E20260720-01-geofracnet-time-query-paired/`。完整服务器
路径和资产状态汇总在 `docs/EXPERIMENT_EVIDENCE.md`。

## 9. 数值差异与结论边界

相同 CPU 环境下，冻结推理结果可以重复得到。CPU、GPU、cuDNN 和不同 PyTorch
版本可能在阈值附近产生轻微浮点差异，进而改变少量二值支持单元。历史 GPU 结果与
当前 CPU 结果的最大差异约为 IoU 5.64e-4、宽度 MAE 0.00235 mm。

本仓库可以验证现有权重、时间查询能力和训练软件链路。若要声称完整训练复现，还应
使用冻结源码和完整数据，从随机初始化重新完成正式五种子训练，并核对论文汇总表。
