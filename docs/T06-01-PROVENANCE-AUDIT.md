# T06-01 — Provenance and dataset preparation

## Accepted historical evidence (from Stages 1A–1D)

Base `e49030394beb1687209510b3aa1b87c3bfda148f`; historical code
`70d2a7b3c239adad334251b27cf1d4b04e51e3dd`. Historical G0 validation joint
accuracy: 310/1400, 274/1400, 288/1400; mean 20.761905%, sample SD 1.296253%.
All six best/terminal checkpoint hashes, 15 primary artifact hashes and 156 source
file references previously passed. The 52 archived files per seed consist of 48
Git-tracked files, three generated empty package initializers and one run-specific
YAML. The implementation hashes match across seeds; only YAML differs. The
historical loader reads test metadata during construction, so it is prohibited
for T06. The T06 audit never calls any historical loader, worker or controller.

The committed protocol pins the historical plan and baseline audit, evaluation
manifest, inference audit, three cache/receipt pairs and original train/val CSVs.
The audit reconstructs selected checkpoint identity, history selection, source
hashes and cache-to-manifest label identity. Checkpoints are hashed as opaque
bytes. Cached logits are inspected for schema and finiteness only: no argmax,
ranking, candidate masking, loss or new metric calculation is performed.

## Runtime commands (from repository root)

Use Python 3.9+, NumPy and pytest in the existing pytorch environment.

```
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GIT_OPTIONAL_LOCKS=0 GIT_PAGER=cat PAGER=cat CUDA_VISIBLE_DEVICES=""
python -m pytest -q -p no:cacheprovider tests/test_t06_protocol.py tests/test_t06_provenance.py tests/test_t06_legacy_dataset.py
python -m tools.t06.audit_provenance
python -m tools.t06.prepare_legacy_dataset --apply
python -m tools.t06.verify_protocol
```

Without `--apply`, preparation is read-only, including when an existing output
is verified. Each command re-audits live inputs; this deliberately rehashes large
historical checkpoint files and scans train/val manifests. The source-overlap
calculation retains legacy source-path strings in memory and processes sets one
configuration at a time. No GPU needed. Actual HPC memory/runtime not measured.
Do not run the entire historical test suite blindly: some tests may construct
real held-out loaders. Only the three new synthetic test files are authorized by
these instructions. Existing source byte identity is checked, not a substitute
for future reviewed regression execution.

## Output layout

```
/rs/rs_grp_mljet/ml-jet-ext/training_output/T06/t06_01_protocol/
    audit.json
    class_mapping.json
    protocol_v1.json
    source_overlap_by_config.csv
    source_overlap_by_sample.csv
    splits/train.csv
    splits/val.csv
    SHA256SUMS
```

Seven payload files, plus checksum manifest. CSV field values and original row
order are preserved; CSV serialization is canonical UTF-8/LF, not guaranteed
byte-for-byte reproduction of original quoting/newlines. No tensors are written.
The output contains only selected train/val metadata. Each preparation independently
reconstructs expected file digests from original metadata; the verifier checks
exact inventory, expected digests and SHA256SUMS. A cooperative filesystem lock
and staged sibling directory protect against concurrent T06 writers and partial
publication. Identical existing output is accepted without replacement;
conflicts fail closed and are preserved. The parent retains a lock file.
Unexpected symlinks below the resolved roots are rejected (the Rs mount alias
itself is permitted). If an actual HPC layout uses such symlinks, stop and review;
do not bypass the check. Filesystem checks assume no hostile concurrent mutation
of trusted historical storage; they are not an adversarial sandbox.

After independent HPC acceptance, copy only compact provenance receipts to the
repository, leaving derived manifests and per-sample diagnostics in Rs storage.
No generated acceptance receipt is included in this patch. Tensor contents,
moment ordering, GPU behavior, fresh initialization equivalence and resume
regressions are future T06-03 preflight requirements.
