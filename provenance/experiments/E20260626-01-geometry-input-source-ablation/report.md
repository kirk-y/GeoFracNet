# E20260626-01-geometry-input-source-ablation: Geometry input-source ablation and leakage sanity checks

> Status: accepted  
> Date: 2026-06-26  
> Owner: Codex  
> Related registry row: `E20260626-01-geometry-input-source-ablation`

## 1. Question

The no-P1 terminal geometry module reaches test IoU around 0.94. This experiment asks which input sources explain that accuracy and whether a label-leakage sanity check fails as expected.

## 2. Data

```text
source_dataset: runs/E20260624-04-p2p3-nop1-stable-time/field_nop1_c224
case_count: 475
crop: 224
split_seed: 40
train/val/test fractions: 0.70/0.15/0.15
```

## 3. Experiment Matrix

| Run | Dataset manipulation | Purpose |
|---|---|---|
| `full_e80` | no-P1 source unchanged | Fair 80-epoch reference under this protocol |
| `no_vector_e80` | set all `x_vec` entries to zero | Test contribution of physical/engineering vector |
| `vector_only_e80` | keep `x_vec` and coords only; zero initial field/valid channels | Test whether static parameters and coordinates alone explain geometry |
| `init_mask_only_e80` | keep initial mask and coords plus `x_vec`; zero initial width/SDF/valid | Test whether initial crack support dominates |
| `no_coords_e80` | zero coordinate channels | Test absolute-position/grid prior contribution |
| `no_sdf_e80` | zero initial SDF channels | Test distance-field contribution |
| `label_shuffle_train_e80` | shuffle train labels only; val/test labels remain true | Leakage sanity check; IoU should collapse |
| `simple_baselines` | initial-mask and isotropic dilation sweeps | Non-neural lower bounds |

## 4. Training Protocol

```text
model: GlobalFNOFiLM
conditioning: FiLM
base_channels: 24
epochs: 80
batch_size: 4
seed: 40
split_seed: 40
loss: BCE/Dice + 0.2 SDF + 1.0 width + 0.05 outside
```

## 5. Metrics

# Geometry input-source ablation summary

| Run | Test IoU | Delta vs Full | Dice | Thr | Width proxy MAE | Outside width | Best val IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 0.939898 | +0.000000 | 0.968571 | 0.65 | 0.0037552 | 6.99682e-07 | 0.936213 |
| No vector | 0.845860 | -0.094038 | 0.914604 | 0.90 | 0.00328724 | 1.31918e-05 | 0.840166 |
| Vector only | 0.930671 | -0.009227 | 0.963552 | 0.95 | 0.00369428 | 5.55291e-07 | 0.935050 |
| Init mask only | 0.943087 | +0.003189 | 0.970318 | 0.80 | 0.00367256 | 4.47692e-07 | 0.940666 |
| No coords | 0.938400 | -0.001498 | 0.967816 | 0.65 | 0.00377485 | 2.93292e-07 | 0.935557 |
| No SDF | 0.939479 | -0.000419 | 0.968414 | 0.70 | 0.00366758 | 5.63191e-07 | 0.938440 |
| Label shuffle train | 0.376404 | -0.563494 | 0.519838 | 0.30 | 0.00397495 | 0.000255375 | 0.478671 |

## Simple Baseline

Best isotropic dilation baseline: `initial_dilation_24`, micro IoU `0.568156`, mean IoU `0.565218`.

| baseline | micro IoU | mean IoU | FP/GT | FN/GT |
|---|---:|---:|---:|---:|
| initial_dilation_0 | 0.1024 | 0.1057 | 0.00% | 89.76% |
| initial_dilation_2 | 0.1475 | 0.1548 | 0.03% | 85.24% |
| initial_dilation_4 | 0.1989 | 0.2107 | 0.15% | 80.08% |
| initial_dilation_8 | 0.3114 | 0.3333 | 1.27% | 68.46% |
| initial_dilation_12 | 0.4190 | 0.4459 | 4.62% | 56.16% |
| initial_dilation_16 | 0.5062 | 0.5296 | 10.89% | 43.87% |
| initial_dilation_24 | 0.5682 | 0.5652 | 35.75% | 22.88% |
| initial_dilation_32 | 0.4913 | 0.4738 | 81.28% | 10.93% |
| initial_dilation_48 | 0.3016 | 0.2906 | 222.86% | 2.62% |
| initial_dilation_64 | 0.1929 | 0.1858 | 416.96% | 0.30% |
| initial_dilation_80 | 0.1316 | 0.1268 | 659.68% | 0.04% |
| initial_dilation_96 | 0.0953 | 0.0920 | 949.16% | 0.00% |
| initial_dilation_112 | 0.0734 | 0.0710 | 1262.55% | 0.00% |

## 6. Interpretation

1. The label-shuffle sanity check collapses from `0.939898` to `0.376404`, so the high geometry IoU is not explained by an obvious label leakage path.
2. The best isotropic initial-mask dilation baseline reaches only `0.568156` micro IoU, far below the neural geometry module. Therefore the geometry model is not merely learning a fixed expansion radius around the initial crack.
3. Removing all static physical/engineering vector inputs causes the largest meaningful degradation among valid ablations: `0.939898 -> 0.845860` (`-0.094038`). This shows that vector parameters such as `Nclu`, `Dclu`, `Q`, material/fluid properties, and time constants carry substantial geometry information.
4. `Vector only` remains high at `0.930671`, and `Init mask only` reaches `0.943087`. This indicates that the current terminal geometry benchmark is highly structured: static parameters, coordinates, cluster configuration, and initial support are already enough to describe most terminal support variation.
5. Removing coordinate channels or initial SDF barely changes IoU (`-0.001498` and `-0.000419`), so absolute coordinate channels and initial SDF are not the main source of the high score in this dataset/protocol.

## 7. Decision

```text
accepted-with-caveat
```

Reason:

```text
The ablation rules out an obvious label-leak explanation and shows that the geometry module learns much more than simple isotropic dilation. However, the high Vector-only and Init-mask-only scores mean that current random-split terminal geometry accuracy is strongly supported by structured dataset regularity and parameter/cluster priors. The paper should present geometry prediction as a parameter-conditioned structured expansion task, not as arbitrary free-form crack segmentation.
```

Next action:

```text
Use this experiment to justify the geometry module and to temper the claim. For stronger paper evidence, add at least one stricter OOD split, such as Nclu=5 holdout or high-Q/high-Nclu holdout, before making broad generalization claims.
```
