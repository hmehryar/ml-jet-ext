# T06-02 — Stages 2F and 2G

Scope: validation-only independent reconstruction and scientific reporting, authorized by the project owner. No model loading, checkpoint deserialization, training, or held-out data access. Base commit b4edbcf5a75f631a446d6a95c9ce974008767788; branch feat/t06-02-restricted-inference. The existing twelve Stage 2A–2E source files must remain untracked and byte-identical until final closure. The frozen protocol remains unchanged.

## Inputs and outputs

The authoritative Stage 2E Rs archive is `training_output/T06/t06_02_legacy_inference` under `/rs/rs_grp_mljet/ml-jet-ext`. Its SHA256SUMS SHA-256 is `42c424b19f485afb9bd3ed7a206a006aed70a9944cbb339ed733558e2cfc0b04`. Do not write into that directory. The audit checks the exact 14-file inventory and every digest; the pinned production receipt binds the 12 existing source files and T06-01 artifact digests. The audit reads the pinned original validation manifest, the published T06-01 archive (training manifest only for checksum verification), and the three historical validation cache NPZs (allow_pickle=False).

The sibling directories `t06_02_independent_audit` and `t06_02_scientific_reporting` contain separate immutable archives with their own SHA256SUMS. The shared Stage 2E publication utility checks exact byte identity on repeat publication and rejects conflicts. Stage 2E's original source guard expects exactly twelve untracked files; its live CLI is not intended to be rerun after this additive patch. Verify Stage 2E with the pinned manifest and all checksums instead.

## Independent reconstruction

The audit uses NumPy float32 sum-of-head-logits and stable descending rankings, float64 log-softmax and probability mass, and scikit-learn confusion and precision/recall/F1 calculations. It verifies the exact global-index candidate/target grids, all rankings and discrete fields, eight scientific CSV tables, and two JSON tables. All floating values must be finite and agree within absolute 1e-9. CSV key sets, schemas and counts are exact; missing and duplicate rows fail. This is independent numerical reconstruction, not independent data acquisition. The input cache receipts and protocol are immutable provenance, and actual validation labels are checked independently. Overlap strata use the pinned T06-01 diagnostic; the training/validation source overlap itself is not recomputed here.

The independent audit publishes five files plus SHA256SUMS: audit_receipt.json, artifact_checks.csv, metric_reconstruction.csv, transition_audit.csv, factorial_audit.csv. The audit receipt records the environment, source hashes, comparison counts and maximum error.

## Reporting

The report command independently reconstructs the audit again and verifies its entire published archive before rendering. It produces 12 PDF/PNG pairs (F01–F10 with F06 split into alpha, Q0, and joint confusion figures), seven CSV tables, five booktabs LaTeX fragments, scientific_report.md and report_receipt.json. PNG resolution 300 dpi, PDF vector text embedded; figures omit an overall title and use separate caption text. The report includes chance adjustment, paired contrasts and seed SD, physical tolerance distinctions, the source-overlap limitation, and the conditional nature of restricted inference. Source overlap diagnostics are descriptive only. No claims of held-out performance or G2 results.

## Commands

Use Python 3.9+, NumPy, scikit-learn and Matplotlib with the existing environment; CPU only. Set PYTHONDONTWRITEBYTECODE=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, CUDA_VISIBLE_DEVICES="", and MPLBACKEND=Agg. Use `T06-02-STAGE-2FG-VALIDATION-ONLY` as the explicit authorization token.

1. `python -m pytest -q -p no:cacheprovider tests/test_t06_independent_audit.py`
2. `python -m tools.t06.independent_audit --apply --authorization T06-02-STAGE-2FG-VALIDATION-ONLY`
3. `python -m tools.t06.independent_audit --verify --authorization T06-02-STAGE-2FG-VALIDATION-ONLY`
4. `python -m tools.t06.report_inference --apply --authorization T06-02-STAGE-2FG-VALIDATION-ONLY`
5. `python -m tools.t06.report_inference --verify --authorization T06-02-STAGE-2FG-VALIDATION-ONLY`

Run sha256sum -c SHA256SUMS in each of the three archives. Verify the original production checksum-manifest digest again. Use the same software and font environment for exact-byte report reconstruction; changed versions may cause an explicit conflict rather than an overwrite. Report publication is blocked if the audit is absent or differs. Do not commit or push before reviewing the resulting receipts and figures.
