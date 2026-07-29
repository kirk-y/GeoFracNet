# GeoFracNet Model Card

## Model

GeoFracNet is a two-module cascade:

1. FracGeometryNet predicts per-cluster support probabilities and signed-distance
   fields from the initial spatial state and condition vector.
2. FracWidthNet receives the initial state and predicted geometry, then reconstructs
   per-cluster fracture-width fields. A fixed support threshold controls the final
   nonzero width domain.

The representative release checkpoint uses an FNO--FiLM implementation with 24 base
channels for both modules. The two checkpoints contain approximately 1.22 million
parameters each.

## Inputs and Outputs

- spatial input: `32 x 224 x 224` for the terminal five-cluster representation;
- condition vector: 19 stored columns in the frozen processed data, with the legacy
  macro-response columns disabled in the released no-macro-prior model;
- geometry output: five support-probability and signed-distance fields;
- width output: five fracture-width fields in metres.

Unused cluster channels are masked by the valid-cluster input. The released evaluator
reports widths in millimetres.

## Training Protocol

FracGeometryNet and FracWidthNet were trained separately. FracWidthNet used a 40:60
mixture of predicted and true geometry conditions during training and only predicted
geometry at inference. The representative terminal model is seed 40 from the five-run
independent pipeline.

## Intended Use

- verification of the paper's synthetic terminal-field results;
- rapid screening inside the fixed 3D-MCHF numerical domain;
- research on geometry-conditioned field reconstruction.

## Limitations

- trained on synthetic outputs from one fixed numerical model and parameter domain;
- maximum of five fixed fracture-plane channels;
- no validation against field measurements;
- no guarantee across solvers, discretizations, or out-of-domain engineering inputs;
- the terminal checkpoint does not provide arbitrary-time prediction;
- physical residuals were not used as primary training constraints.

## Representative Full-Test Performance

Across five independent terminal runs on the fixed 71-case test split, mean geometry
IoU was 0.9379 and mean fracture-domain width MAE was 0.3208 mm. Under an equal-budget
out-of-fold geometry audit, mixed-geometry width MAE was 0.3479 mm and was comparable
to the matched Direct-W baseline at 0.3439 mm. These results support geometry-interface
diagnostics and leakage control, not universal accuracy superiority over direct width
regression.

