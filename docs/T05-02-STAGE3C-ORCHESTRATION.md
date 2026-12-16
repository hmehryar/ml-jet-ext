# T05-02 Stage 3C — GPU runtime and HPC orchestration

Status: implementation only, GPU acceptance pending. No job submission or production authorization is performed by installing this patch. The sole production entry point in this stage requires a separately created, hash-addressed authorization record. Stage 3B's public training gate remains unchanged. These gates are research-workflow safeguards for a trusted account, not a security sandbox for arbitrary Python callers.

## Frozen inputs

- Parent implementation: `22506e8d4508ecb2402776dd34f3a7b0c22ec105`; feature branch `feat/t05-02-extended-joint-training`.
- All six Stage 3A child manifests, historical snapshot and input fingerprints, Stage 3B bootstrap bytes and four Stage 3B source hashes are checked. The six full bootstrap hashes are in `tools/t05_02/stage3c.py`.
- Dataset scope: train and validation only. Never use the held-out test CSV, loader or predictions. Original T04 and T05-01 remain unchanged. Historical source-jet overlap is still a documented limitation.
- Model: historical CLIP S4, M1–M3, AdamW, CE + physical MAE (0.5), BF16, batch 8, gradient accumulation 1, 0 effective loader workers, deterministic per-epoch training shuffle. 11,200 train and 1,400 validation samples; 1,400 updates per epoch, no skipped updates. The historical configured worker count is 2 but the actual profile was 0.
- Epoch 80 bootstrap preserves the original optimizer/RNG and selection state. Arm B already underwent its one-time LR/scheduler intervention at bootstrap; Stage 3C does not apply it again.

## Installation acceptance (CPU)

Use the guarded installer from the extracted ZIP, run the new Stage 3C tests and full CPU and available-CUDA regression suites. Commit the exact six added files. Execution requires a clean feature branch, the accepted Stage 3B ancestor, exactly the six Stage 3C file additions relative to Stage 3B, and unchanged pinned engine bytes. No experiment writes occur during install/tests.

```bash
cd ~/ml-jet-ext
conda activate pytorch
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python -m tools.t05_02.stage3c inventory
CUDA_VISIBLE_DEVICES="" python -m tools.t05_02.continuation --verify-bootstrap
```

`inventory` checks all production journals and retained checkpoint bytes at quiescence. Expect all six at epoch 80, no new training. Do not run Stage 3A `prepare --verify` after runtime directories have been added; Stage 3B's immutable-check routine is the appropriate verifier after bootstrap. Do not rerun preparation/bootstrap.

## Isolated smoke campaign (only after installation review)

Confirm sufficient research-group quota, not just filesystem free capacity. Smoke copies plus eight smoke epochs can occupy approximately 14 GiB additional storage at 983 MiB/checkpoint; reserve at least 20 GiB for smoke and temporary serialization. Confirm job time and one CPU per worker. No production writes are allowed during the smoke phase.

```bash
CUDA_VISIBLE_DEVICES="" python -m tools.t05_02.stage3c prepare-smoke --apply
```

This stages six new child directories under a private `_smoke/.stage3c-pending-*` tree, copies the original evidence bytes without inheriting ACL/permission metadata, rebinds the checkpoint identity to a new smoke manifest, and atomically renames the complete campaign to `_smoke/stage3c-v1`. Smoke configuration remains the 200-epoch historical config; the smoke-only policy permits epoch 81 for every run and epoch 82 for the seed-42 pair. The production bootstraps and manifests are never edited or hard-linked. A failed publication leaves unpublished staging for review, not a partial campaign. Do not overwrite an existing campaign or reuse a campaign from another implementation commit.

The campaign pins its code identity, smoke immutable files, smoke bootstrap/commit hashes, and production bootstrap/commit identities. GPU preflight independently compares the smoke and production bootstrap tensor states (except new smoke identity) before constructing the real model. Model, live optimizer parameter mapping, moments, scheduler, CUDA and CPU RNG are restored and checked for exact value equality. The optimizer is built after model migration to CUDA to guarantee it references live parameters, using the unchanged historical group constructor. This is an explicit implementation choice; parameter grouping is validated against the checkpoint. A preflight receipt is published only after these checks pass. No optimizer step or inference occurs during preflight.

## Interactive execution on the existing Slurm allocation

Use the active allocation rather than submitting new jobs for preflight and smoke. Keep the original comma-separated `CUDA_VISIBLE_DEVICES` in the parent shell. Do not globally export an empty value or manually introduce devices outside the allocation. Worker subprocesses receive exactly one allocated MIG UUID and one CPU affinity, and set OMP/MKL threads to 1. The program checks `scontrol show job -o`, assigned profile, CPU and memory allocation, node, deadline, visible device count, BF16 support, compute capability, free memory and historical package versions. No DDP/DataParallel; each trajectory is independent. On this installation the runtime expects PyTorch 2.5.1/CUDA 12.4/cuDNN 9.1.0 and A100 MIG 1g.10gb. MIG UUIDs are expected, as in the historical batch records and current allocation. If Slurm supplies numeric indices or an unexpected affinity, stop and inspect the cluster binding; do not guess a UUID.

The following commands preview only, followed by separate explicit execution. At first, run the preflight with `--parallel 1` if you prefer a conservative GPU acceptance pilot; the default supported four-worker mode schedules the paired seeds in waves of four and two. Existing successful preflight receipts/committed smoke targets are skipped on rerun; partial or failed runs require log inspection. After each phase, inspect exit status and logs before continuing.

```bash
python -m tools.t05_02.orchestrate --phase preflight --parallel 4
python -m tools.t05_02.orchestrate --phase preflight --parallel 4 --execute
python -m tools.t05_02.stage3c status --scope smoke

python -m tools.t05_02.orchestrate --phase smoke --parallel 4
python -m tools.t05_02.orchestrate --phase smoke --parallel 4 --execute
python -m tools.t05_02.stage3c status --scope smoke

python -m tools.t05_02.orchestrate --phase resume --parallel 2
python -m tools.t05_02.orchestrate --phase resume --parallel 2 --execute
python -m tools.t05_02.stage3c status --scope smoke
```

Preflight covers all six children. Smoke runs all six through one real epoch (81) in the isolated namespace. Resume starts fresh Python processes and restores epoch 81 to execute epoch 82 for `exact/42` and `restart25/42`. The Stage 3B epoch engine is reused unmodified with production-level model/optimizer/step validation enabled even in smoke. Only the smoke policy allows targets 81/82. This is a restart/resume check, not a claim of bitwise equivalence to an uninterrupted GPU run. CPU synthetic tests separately cover transactional crash recovery and deterministic continuation.

`status` is an unverified journal-tip view suitable during execution. It does not infer live process status. Each orchestrator invocation creates a unique `_protocols/stage3c-logs/<phase>-<uuid>/` directory containing individual worker logs and an outcome receipt when all workers finish normally or a wave returns failure. A failure stops future waves. Signals terminate child process groups; epoch journal publication remains the recovery boundary. Pending private directories are not treated as committed epochs. Do not delete lock files while jobs may run. Repeated launches are protected by per-child and per-MIG nonblocking locks. Slurm's real allocation/cgroup is still the authority for GPU access; application locks coordinate this workflow, not unrelated processes.

When all eight smoke epochs complete, with no worker still active:

```bash
CUDA_VISIBLE_DEVICES="" python -m tools.t05_02.stage3c accept-smoke --apply
CUDA_VISIBLE_DEVICES="" python -m tools.t05_02.stage3c inventory
```

Acceptance verifies the six preflight receipts, all smoke journal chains and retained checkpoint bytes, scheduler/optimizer state, actual sample/step counts, BF16 and worker profile, GPU memory telemetry, separate resume invocations, and unchanged production epoch-80 history and bootstrap transactions. It records eight smoke epoch results, including elapsed times and peak CUDA memory, in `_smoke/stage3c-v1/acceptance.json`; returns its SHA-256. This technical acceptance **does not authorize production**. Submit the receipt and logs for review. Smoke metrics are diagnostics, not production research results, and are never promoted into production histories.

## Production gate — not part of Stage 3C deployment or smoke acceptance

Only after human review of the smoke evidence and explicit permission to train, confirm at least **100 GiB available research-group quota** for production retention and temporary writes. This conservative user-attested threshold accounts for retained terminal/cumulative-best/extension-best checkpoints, bootstrap/latest, concurrent staging, and margin; it is not an automatically measured quota. The command below is a later-stage procedure, not an installation command. It writes an exclusive authorization file but does not start training or submit jobs. The reviewed acceptance SHA must come from the accepted actual report, not a placeholder.

```bash
# LATER, only after explicit approval and verified quota:
python -m tools.t05_02.stage3c authorize-production \
    --phrase 'AUTHORIZE T05-02 PRODUCTION 80-200 VALIDATION ONLY' \
    --reviewed-sha "$REVIEWED_ACCEPTANCE_SHA" --quota-gib "$CONFIRMED_QUOTA_GIB"
```

The new `_protocols/stage3c-production-v1.json` receipt binds the exact implementation commit and hashes, all six bootstrap hashes, milestones 120/160/200, validation-only scope, accepted smoke report and quota confirmation. Record the returned authorization SHA. All production workers require it and recheck accepted smoke evidence and their own protected journal/checkpoints. Do not change the receipt or Stage 3C source files after authorization. If code needs correction after smoke, retain old evidence and review a new versioned campaign/authorization rather than silently carrying over acceptance.

### Production within an interactive allocation (later authorization required)

Preview with the following command; actual execution additionally requires the explicit `--execute` and valid authorization SHA. Run one cumulative milestone at a time and verify it before starting the next.

```bash
python -m tools.t05_02.orchestrate --phase production --target 120 --parallel 4
# LATER: python -m tools.t05_02.orchestrate --phase production --target 120 --parallel 4 --authorization-sha "$AUTHORIZATION_SHA" --execute
```

Subsequent milestones are 160 and 200. A run resumes from the latest committed epoch; e.g., if interrupted at 107, target 120 remains the only permitted next segment. Completed trajectories are skipped by the orchestrator. The minimum remaining wall time is conservatively checked against `240 seconds × remaining epochs + 600 seconds`; adjust only through reviewed implementation changes if measured throughput differs. Production uses the same exact/restart25 states from the accepted bootstraps, never a smoke checkpoint. Retention and atomic journal commit rules remain Stage 3B's, including cumulative best (earliest on ties), extension-only best, and terminal checkpoint retention at 120/160/200.

### Independent Slurm batch fallback (later authorization required)

`slurm/t05_02_stage3c.slurm` requests one A100 MIG 1g.10gb, one CPU, 16 GiB host memory, 3h wall time, `ecscp`/`express`/`wsu`, matching the historical profile. Review the resource flags and current queue permissions before use. The script expects an active `pytorch` environment or a usable `conda` installation, single assigned MIG UUID and submission from the repository. It invokes the same production worker, never runs a submission command internally. Example **for later use only**:

```bash
# From ~/ml-jet-ext, after acceptance and explicit approval:
# sbatch --output=/path/to/approved/logs/%x-%j.out slurm/t05_02_stage3c.slurm exact 42 120 "$AUTHORIZATION_SHA"
```

This is a manual fallback, not an automatic job graph or auto-submitter. Submit only approved next targets, one run/segment per job, and do not overlap with interactive workers for the same trajectory. A failed job can be submitted again for the same milestone; the journal protects completed work. The script's Slurm directives and Bash syntax are locally checked; actual batch submission and scheduler behavior remain untested until authorized.

## Audit and limitations

The local test suite uses CPU fixtures/mocked Slurm and GPU diagnostics. No actual HPC model, CUDA training, production epoch, or batch job was run during package generation. Live CUDA restore and BF16 smoke acceptance are mandatory. The exact accepted Stage 3B runtime files were recovered from its ZIP plus the logged corrective patch, and all four hashes matched the HPC bootstrap records; the unpushed Stage 3B Git commit was not available for local clone. Historical full repository tests must be repeated on HPC. Storage quota confirmation is manual. Journal recovery and application locks are verified locally; the HPC Ceph/Slurm implementation requires live smoke acceptance. No test partition is accessed by the new data construction path. Bitwise GPU reproducibility is not asserted.
