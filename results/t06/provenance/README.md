# T06 provenance

Reserved for compact, independently verified T06-01 acceptance receipts.
This patch contains no newly executed HPC audit results. The immutable approved
protocol is under `config/t06/`. After successful `verify_protocol`, copy
`audit.json`, `class_mapping.json` and `source_overlap_by_config.csv` from the
approved Rs T06-01 directory here, with a new SHA256SUMS for those copies.
Keep derived train/validation manifests and per-sample source diagnostics in Rs.
Do not copy historical checkpoints or raw dataset arrays into Git.
