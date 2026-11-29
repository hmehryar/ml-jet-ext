# T05-01 Phase 3A: cache-only extended validation

Issue #34; baseline `05bdee784489a044b88b86ef8232b048bd54387c`.

Run from the repository root in the existing `pytorch` environment. This module is validation-only and never imports model code, loads weights, runs inference, or writes to T04. The only checkpoint access is optional streaming SHA-256. No package installation required.

## Test gate

```bash
python -m pytest -q tests/test_t05_01_metrics.py tests/test_t05_01_provenance.py tests/test_t05_01_selected_losses.py tests/test_t05_01_evaluation.py
```

The last test imports the historical evaluator and compares all 28 historical metrics on synthetic float32 logits. It must run (not skip) on HPC. The production evaluator additionally checks all 522 historical per-seed values, six summary rows, 25,200 sample records, 18 pooled confusion matrices, and the 41-file final audit before and after computation. It fails on the first inconsistency rather than generating incomplete results.

## CPU evaluation (only after test review)

```bash
DATA=/rs/rs_grp_mljet/ml-jet-ext/pTHat50-250_eCM5020_c0005_pT90-110_R0p4_agg500_m1-5_normalized
python -m tools.t05_01.evaluate_cached --split-csv "$DATA/splits/val.csv" --output results/t05_01/phase3a
```

Use `--full-provenance` to rehash all checkpoint/config files (previously verified on HPC). By default, cache, split, and final historical artifacts are rehashed; checkpoint/config identity and file existence are checked, not their bytes. The audit records the distinction. No existing output is overwritten. Choose a new output directory within `results/t05_01/` for a repeat run. New outputs are staged in a temporary directory and published only after successful validation and serialization.

## Schemas and interpretation

`evaluation/val/per_seed_metrics.csv` (18 rows) and `specialist_per_seed_metrics.csv` (12 rows) are canonical cache-derived records. Classification scores are fractions. Joint classes use alpha index * 5 + Q0 index. F1 uses all explicit labels and zero_division=0, checked against scikit-learn. Joint top-k ranks raw sum logits with stable sorting; joint within-k requires both heads. Physical errors use the specified physical class values and range normalization. CE is computed using float64 log-sum-exp and natural logs; joint NLL is the sum of marginal CE. No calibration is applied. Per-class summaries and paired differences use seed-level statistics, not pooled F1. Pooled confusion counts are descriptive. Summary fields include `_mean`, `_sd` (ddof=1) and `_n` (contributing seed count).

`per_seed_losses.csv` and `loss_summary_mean_sd.csv` are derived cache-based standardized losses. `original_objective_per_seed.csv` (18 rows) and `original_objective_summary.csv` (6 roles) preserve selected-epoch logs, original loss specifications, history hashes, and training metadata. Blank history values remain missing, distinct from recorded zero. Original losses have different objectives and should not be interpreted as directly comparable across objectives; composed experts have no joint training objective. Cache-derived scores and recorded training-history validation scores are distinct sources and may differ.

`audit/` records checks and regression counts; `provenance/` records identities and metric definitions. The evaluation manifest hashes generated files (excluding itself). Output directories are nested under `phase3a` to isolate the first implementation stage from later recovery/reporting.

## Scope

Phase 3B (all eligible historical T04-06/07/10 runs) and Phase 3C (supplementary LaTeX tables, complete ablations, figures, and final reporting) are intentionally not included. The main manuscript remains frozen. No commit, push, or issue closure is automated.
