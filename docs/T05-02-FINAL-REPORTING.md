# T05-02 final reporting (validation only)

The accepted evaluation commit is `f30c9969a65ca8d953071f6d65dbef982b3dc02b`. The offline report consumes the SHA-pinned HPC archive `t05_02_final_reporting_inputs.tar.gz` (SHA-256 `379c761f6a5c7c433ad11dcee027092a5d66f94a717ef16a79c3efae12735598`). It reuses the existing T05-01 metrics and T05-02 selection/regression functions. No training, test data or GPU access is needed. Preserve the original archive externally; it is not included in the report patch.

From repository root, in the `pytorch` environment:

```bash
CUDA_VISIBLE_DEVICES="" python -m tools.t05_02.report_v1 --archive "$HOME/t05_02_final_reporting_inputs.tar.gz" --output /tmp/t05_02_reproduced
(cd results/t05_02/final_v1 && sha256sum -c SHA256SUMS)
```

Use a new output directory for regeneration. Compare numeric CSV outputs and audit fields rather than binary figure bytes across environments (rendering libraries, PDF metadata and floating-point roundoff may differ). Report provenance records the original training and inference commits; do not rerun the strict Stage 6A/B evaluator on the new reporting commit. The report only reads the archived evidence, not the original HPC data or checkpoint bytes. The original submitted manuscript remains unchanged; `supplementary.tex`, `selected_metrics.tex` and `figure_captions.md` are integration-ready fragments, not an assembled manuscript.

Figures: F01 accuracy; F02 objective loss; F03 recorded backbone LR; F04 objective gap; F05 selected accuracy/F1; F06 ranked and tolerance metrics; F07 physical errors; F08 paired accuracy differences; F09 aggregate epoch time; F10 joint, alpha and Q0 confusion matrices. All figures have PDF and PNG variants. Epoch time is not Slurm allocation time. Mean and SD are computed across three seeds, not pooled observations. Historical source-jet overlap and repeated validation selection limit generalization claims.
