# T06-02 — Metric and cached-logit engine (Stages 2A–2D)

Base: `b4edbcf5a75f631a446d6a95c9ce974008767788` (PR #40).
Protocol: `T06-PROTOCOL-v1.0`, unchanged, SHA-256
`c3e04264c3fb6af222c457b1bcd937c9c95452f2b80290fbb77bf64a4acb4207`.

## Scope and authorization

This additive patch provides pure in-memory evaluation functions and a read-only
G0 historical reproduction CLI. It does **not** provide a live G1/factorial
production CLI or output publisher. `python -m tools.t06.evaluate_cached`
exits nonzero. Do not manually invoke the in-memory engine on live historical
caches until separate production approval. No model construction, checkpoint
deserialization, training, held-out data access or output publication occurs.
The original T06-01 authorization document remains unchanged. The later approved
production orchestration must verify the merged implementation and frozen input
hashes, bind authorization and publish transactionally to the designated Rs path.

## Conditions

G0: all 1,400 validation samples, all 35 prediction classes. G1a/G1b and
all eight factorial cells: the same 480 retained validation samples. Four alpha
candidate masks: full (7), range (5), spacing (4), legacy (3); two Q0 masks:
full (5), legacy (4). G1a aliases full/full; G1b aliases legacy/legacy.
Nine unique conditions per seed, 27 total, not 33. Preserve original global
indices and sample ordering; explicit candidate and truth-index arrays accompany
confusion views. Selection uses historical validation-best E80-budget checkpoints.

## Computational and metric definitions

- CPU and CUDA use PyTorch kernels for stable descending ranking, masking,
  factorized joint scores (float32 sum of raw head logits), float64 log-softmax
  and excluded probability mass. Ascending original index resolves exact ties.
  No silent CUDA fallback. NumPy aggregates metrics on CPU in both modes.
- Joint Top-1 agrees with the pair of marginal argmaxes; fail closed if rounded
  float32 addition introduces an inconsistent joint tie. Top-k uses a stable joint
  ranking, never products of independently selected top-k lists.
- Re-normalize each head on retained candidates. Joint NLL is the sum of head
  CEs in nats. Excluded joint mass is 1 minus the product of retained marginal
  masses. Conditional CE/NLL changes reflect prediction-space restriction and are
  not an independent calibration test.
- F1: zero_division=0, macro averages over the designated truth space (35/7/5
  for G0; 12/3/4 for legacy comparisons); weighted averages use true support;
  micro includes every prediction and equals exact accuracy. Outside-space
  predictions remain errors, not dropped observations. Full-index, rectangular
  and collapsed-outside confusion matrices preserve total sample count.
- Top-k (1,2,3,5) only when k <= candidate count; Top-2 is included for T05
  reproduction. Uniform chance is k/C, and adjusted accuracy is (A-k/C)/(1-k/C)
  only when k<C. Omit undefined metrics, never fill with zero.
- Within-k class steps use the active candidate grid, so they are not directly
  comparable across changed grids. Physical errors use global physical values;
  normalized MAE/RMSE use fixed 0.30 and 2.00 ranges. Strict joint tolerances are
  0.05 alpha and 0.5 GeV Q0; relaxed are 0.10 and 1.0 GeV. Include a 1e-12
  boundary tolerance for decimal representations.
- All restricted candidate sets contain every legacy truth class. A previously
  correct Top-1 prediction cannot become incorrect under nested restriction;
  detect any violation. Record paired correctness transitions for both heads
  and joint. Source-overlap diagnostics use exact legacy sample IDs and compare
  descriptive within-configuration overlap strata, not causal effects.
- Three seeds (42,123,2026), sample SD (ddof=1), paired differences within seed.
  G1a-G0 is a subset-composition contrast, not a paired-sample causal estimate.
  G1b-G1a changes only the candidate space. Factorial contrasts estimate the
  effects of the specified alpha range/spacing and Q0 range masks and their
  interactions, not effects of retraining. Comparisons of grid-dependent ordinal
  steps and probability metrics across candidate spaces require caveats.

## Regression and historical reproduction

Run only the six explicit T06 test files, not the entire historical test suite.
Two CUDA tests are conditional and must pass (not skip) on an allocated GPU
before accepting CUDA. CPU tests use synthetic fixtures, including the unchanged
T05-01 metric implementation for a 51-scalar comparison and NumPy ranking.

On HPC, run `python -m tools.t06.reproduce_historical --device cpu` to reproduce
G0 only. The CLI runs T06-01 provenance and output verification first, checks
the archived T05-02 `final_v1/per_reference_metrics.csv` against its archived
SHA256SUMS, selects exactly the three protocol-pinned historical rows, compares
all 51 historical metrics for each seed against the unchanged historical metric
implementation and the new CPU evaluator (absolute tolerance 1e-10), and checks
the pinned exact correct counts 310/274/288 out of 1400. The archived table
checksum is corroborated by the archive's own manifest, not an independently
pinned digest in T06-01; recomputation from the separately pinned caches is the
primary independent check. On an allocated GPU, use `--device cuda` to add GPU
versus CPU scalar comparison (absolute tolerance 1e-9), exact rankings,
classification/confusion parity and sample-level numerical checks. Both modes
print JSON only and write no production result directory. Historical reference
archive schema and actual CUDA behavior must still be verified on HPC.

No production restricted-inference results are generated by the authorized CLI.
