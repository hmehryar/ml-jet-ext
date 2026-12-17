# T06-02 — Final Acceptance Record

## Status

ACCEPTED — Stages 2A through 2G.3 completed and verified.

Acceptance date: 2026-12-17

Base commit:
b4edbcf5a75f631a446d6a95c9ce974008767788

Protocol: T06-PROTOCOL-v1.0

## Experimental scope

- G0: Full-granularity historical baseline.
- G1a: Legacy validation subset with unrestricted inference.
- G1b: Legacy validation subset with restricted inference.
- Eight-condition factorial candidate-space analysis.
- Seeds: 42, 123, 2026.
- Validation-only evaluation.
- No model retraining.
- No held-out test access.
- No modification of historical research implementations.

## Verification

- Historical metric reproduction: PASS.
- CPU/CUDA parity: PASS.
- Independent NumPy/scikit-learn reconstruction: PASS.
- Independent metric values checked: 95,237.
- Maximum independent reconstruction difference:
  8.881784197001252e-16.
- Evaluation conditions: 27.
- Condition-sample observations: 15,720.
- Scalar metric rows: 2,250.
- Final CPU regression suite: 94 passed, 3 CUDA skips.
- CUDA-specific tests verified separately.
- Corrected visualization regression tests: 12 passed.
- Final Rs archive verification: 95/95 payloads.
- Frozen archive inventories: 4/4 verified.
- Corrected PDF and PNG visual inspection: PASS.

## Principal scientific findings

Joint Top-1 accuracy, mean and sample standard deviation:

| Condition | Accuracy |
|---|---:|
| G0 | 20.76 +/- 1.30% |
| G1a | 19.44 +/- 2.29% |
| G1b | 32.29 +/- 0.83% |

Paired G1b-G1a improvement:
+12.8472 +/- 1.7719 percentage points.

Chance-adjusted joint Top-1 improvement:
+9.0612 percentage points.

The restricted-inference improvement isolates the effect
of candidate-space restriction on matched validation samples.
It does not demonstrate superior architecture, equivalent
physical resolution, or held-out generalization.

Fixed physical Within-1 accuracy decreased from 61.46%
to 59.10%, despite increased exact classification accuracy.

## Artifact storage

All experimental results remain under:

/rs/rs_grp_mljet/ml-jet-ext/training_output/T06/

Authoritative archives:

- t06_02_legacy_inference
- t06_02_independent_audit
- t06_02_scientific_reporting
- t06_02_scientific_reporting_v2

The v2 reporting archive supersedes the original reporting
archive for publication purposes only.

The original reporting archive remains preserved.

Stage 2G.3 modified six confusion matrix figure files and
two reporting documents. The remaining 30 artifacts are
byte-for-byte unchanged.

## SHA-256 provenance

Frozen protocol:
c3e04264c3fb6af222c457b1bcd937c9c95452f2b80290fbb77bf64a4acb4207

Stage 2E production inventory:
42c424b19f485afb9bd3ed7a206a006aed70a9944cbb339ed733558e2cfc0b04

Stage 2F independent audit inventory:
6fa300b7be83404f9a0889711039907cba2da4f0d3ae054ba2a1706663b17d21

Stage 2G original reporting inventory:
f85b51009ed7cd6c4d61745b0a52d4f1cea10af99da3c605913016d8e1cc2eca

Stage 2G.3 corrected reporting inventory:
44cce0fd4895feff6b23b0799238f96e73f9c184320df1d8c5f8a1fae7661cf1

Final review transfer archive:
90690b4f35b485e0387182e2628c856cf31be3e572add46b5fb2526d7a3f5ff6

## Final disposition

T06-02 is scientifically and technically complete.

The verified G0, G1a, and G1b results establish the
reference conditions for subsequent T06 legacy-space
retraining experiments.

Production retraining requires separate authorization.

The held-out test split remains untouched.
