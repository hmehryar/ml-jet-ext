# T06 — Legacy parameter-space classification and granularity ablation

**Protocol:** T06-PROTOCOL-v1.0. **Status:** approved for Stage 1F / T06-01 only.
**Verified base:** `e49030394beb1687209510b3aa1b87c3bfda148f`.
The byte-pinned machine-readable specification is `config/t06/protocol_v1.json`.
This document explains that specification; it does not authorize subsequent experiments.

## Research question and contrasts

Does restoring the original ML-JET/JetBench parameter grid improve classification
on ML-JET-Ext? The primary endpoint is three-seed mean joint Top-1 validation
accuracy; the primary contrast is G2 minus G1b. Negative or zero improvement is
an acceptable scientific outcome. No result-dependent protocol changes.

| Group | Training configurations | Validation configurations | Candidate configurations | Validation count |
|---|---:|---:|---:|---:|
| G0 | 35 | 35 | 35 | 1400 |
| G1a | 35 | 12 | 35 | 480 |
| G1b | 35 | 12 | 12 | 480 |
| G2 | 12 | 12 | 12 | 480 |

G0, G1a and G1b use the three historical validation-selected checkpoints
(epochs 75, 52 and 71 for seeds 42, 123 and 2026). T06-02 may use their verified
raw-logit caches after separate authorization. G1a minus G0 measures validation
composition, G1b minus G1a measures candidate restriction on identical samples,
G2 minus G1b measures net reduced-space retraining, and G2 minus G0 is an overall
descriptive comparison. Retraining is epoch-matched, not optimizer-step-matched:
11200 versus 3840 training aggregates; 1400 versus 480 steps per epoch. The
retraining contrast is not a pure causal effect of parameter spacing alone.

## Dataset

Original alpha values: 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50; Q0 values:
1.0, 1.5, 2.0, 2.5, 3.0. Legacy alpha: 0.20, 0.30, 0.40; Q0: 1.0, 1.5,
2.0, 2.5. Twelve retained configurations, 320 train and 40 validation rows each.
Filter only the original train and val CSVs, preserving row order and every field.
No image regeneration, source resampling, normalization changes or split changes.
Derived manifests keep original physical labels; class_mapping.json gives explicit
forward and inverse integer mappings. Original alpha indices 0,2,4 and Q0 indices
0,1,2,3 map to contiguous reduced indices. Joint index is alpha_index multiplied
by Q0 class count plus Q0_index. No held-out manifest, aggregate or source tensor
is to be opened by T06-01.

The original manifest digests and selected historical artifact digests are pinned.
Aggregate paths are unique and aggregate-disjoint; complete source groups do not
overlap. The prior audit found 8,581 shared source-path identities summed within
configurations, 240/480 affected validation aggregates, and 8,615/240,000 shared
validation source occurrences (3.5896%). These are not globally deduplicated
source counts, nor proof of source-level independence. All 480 aggregates form
the primary validation population. Overlap-stratified results and per-config
rates are descriptive only; overlap and physical configuration are confounded.

## Future G2 training (not implemented or authorized here)

CLIP ViT-B/16 scratch S4, fully trainable; the pinned HF revision supplies the
architecture, not pretrained weights. E3 M1–M3, 1x1 adapter, bilinear 224x224
input, two fresh heads with 3 and 4 outputs. Preserve shared initialization
semantics; test identical initial backbone/adapter tensors for the same seed
and environment. Seeds 42,123,2026; 80 fixed epochs; BF16; batch 8;
accumulation 1; effective workers 0; validation every epoch; no early stopping.
AdamW decay .01, backbone LR 1e-5, adapter and head LR 1e-4. ReduceLROnPlateau
validation loss, min mode, factor .5, patience 4, min LR 1e-8. Select highest
validation joint accuracy, earliest tie. No warm-start from historical weights.

Loss is the sum of two equally weighted CE plus 0.5 times expected normalized
absolute physical deviations. For each head use the reduced class grid but
preserve full historical denominators: alpha 0.30, Q0 2.00. This preserves
physical penalty per unit error instead of silently strengthening it.
BF16 loss components are computed in FP32; no FP16 scaler. Preserve historical
per-epoch sampler seed `(seed + 1000003*epoch) % (2**63-1)` and recover RNG,
optimizer, scheduler, best and terminal state. New workers must not call the
historical three-split loader. Class-aware batch and metric validation is required.
Only three production runs are planned; total 115200 optimizer steps. Historical
runtime scaling estimates about 3.84 MIG-instance hours, provisional until smoke.

## Future G1-Factor diagnostics

Alpha masks: full [0,1,2,3,4,5,6]; range [0,1,2,3,4]; spacing [0,2,4,6];
legacy [0,2,4]. Q0 masks: full [0,1,2,3,4]; legacy [0,1,2,3]. All eight
combinations x three seeds use the same 480 samples. G1a and G1b are the endpoints.
Stable descending raw-logit rankings, joint scores by sum of head logits;
conditional softmax normalization for probability metrics. No additional training.
These masks and their interactions diagnose inference candidate restrictions,
not separately trained architecture or granularity effects.

## Future evaluation and reporting

Report marginal/joint accuracy, macro/weighted/micro F1, joint Top-1/3/5,
within-1/2 classes, fixed physical tolerances (alpha 0.05/0.10; Q0 0.5/1.0 GeV),
physical MAE/RMSE, common-normalized errors (0.30 and 2.00), CE/joint NLL,
class precision/recall/F1/support, confusion matrices, excluded probability mass,
recovered predictions and chance-adjusted accuracy. Joint tolerance requires
both heads within threshold. Use ordered physical values and appropriate grid
indices; class-step tolerances across different grids are not directly comparable.
Use retained target classes for comparable legacy macro F1; out-of-space
predictions remain errors. G1a candidate chance is 1/35 even on 12 truth classes;
G1b and G2 1/12. General chance correction (A-k/C)/(1-k/C) only for defined
nontrivial uniform-random Top-k baselines. Record three paired seeds, mean/sample
SD and paired differences; do not treat aggregates or seeds as independent
source-level replicates. Separate training curves and cost; report normalization
and candidate-space changes when interpreting CE/NLL. Include per-configuration
and descriptive source-overlap reporting.

Publish CSV, LaTeX tables, PDF and PNG figures, and a scientific report in T06-04.
Compare to historical JetBench only with clearly documented task, architecture,
preprocessing, simulation and split differences; verify the original published
endpoint definition before comparison. Do not edit the submitted main manuscript.

## Gates

Stage 1F implements only T06-01 protocol, provenance and manifest preparation.
Separate explicit authorization is required for restricted-inference evaluation,
GPU preflight/smoke, production training and final reporting. T05-04 held-out
evaluation remains deferred; no test access in T06. This patch changes no shared
historical model, training, evaluation or loader module.
