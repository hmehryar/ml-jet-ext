# T05-02 Stage 6A/B: validation-only checkpoint inference

Training is frozen at `5ac9c925602a6b43c05f5b6ee98b820ec913c83a`. The evaluator requires the accepted training freeze receipt (SHA-256 `1d3146064dbcb6bbdb3b5f5ff46d5fb61d7feb3e58541ff716136aa827472aca`). It allows only the three additive Stage 6 files relative to the frozen commit, and a clean feature branch. Do not run the training worker after this commit. Do not edit the training guards.

Evaluation uses 60 logical references (historical best/terminal and terminal/cumulative best/extension best at each budget), 31 distinct checkpoint files, fresh BF16 inference, batch size 8, zero loader workers, and the original T05-01 metric module. Only val.csv and its aggregate images are used for inference. Baseline audit reads train/val metadata and historical artifact bytes. The validation image digest pins current bytes, not historical image bytes. No test split is opened. No training is performed; the historical factory temporarily constructs an optimizer that is discarded without restoration or updates.

## Run after installation, tests and commit

```bash
cd ~/ml-jet-ext
conda activate pytorch
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
EVAL_ROOT=/rs/rs_grp_mljet/ml-jet-ext/training_output/T05/t05_02_extended_joint_evaluation_v1
CUDA_VISIBLE_DEVICES="" python -m tools.t05_02.evaluation_v1 manifest
MANIFEST_SHA=$(sha256sum "$EVAL_ROOT/evaluation_manifest.json" | awk '{print $1}')
# Active Slurm allocation with A100 MIG 1g.10gb required for inference.
MIG=${CUDA_VISIBLE_DEVICES%%,*}
CPU=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
CUDA_VISIBLE_DEVICES="$MIG" taskset -c "$CPU" python -m tools.t05_02.evaluation_v1 worker --manifest-sha "$MANIFEST_SHA" --indices 0 --execute
# Review PASS and regression differences before executing remaining workers.
python -m tools.t05_02.evaluation_v1 launch --manifest-sha "$MANIFEST_SHA" --parallel 4
python -m tools.t05_02.evaluation_v1 launch --manifest-sha "$MANIFEST_SHA" --parallel 4 --execute
CUDA_VISIBLE_DEVICES="" python -m tools.t05_02.evaluation_v1 audit --manifest-sha "$MANIFEST_SHA"
```

Index 0 is historical best seed 42. Its successful cache is required before other workers run. Launcher preview does not submit jobs. Workers are bound to distinct allocated MIG UUIDs and CPU affinity cores, with individual logs. A failed worker stops its own tasks; other workers may finish. Inspect logs and use status, then repeat launch only when no other evaluator is running. Verified caches are reused; orphan staging requires investigation, not automatic deletion. The inference audit requires all 31 caches, no pending staging, unchanged historical and production artifacts, and matching prediction metrics. The historical best comparisons require matching recorded joint accuracy and T05-01 shared classification/physical metrics; CE/NLL absolute tolerance is 1e-5. A discrepancy stops inference; do not change thresholds or checkpoint selection to force acceptance. Batch/kernel differences may require investigation. No GPU execution or complete repository regression was performed during local package preparation.

Runtime outputs live beside, not inside, the training root. Keep the manifest, inference audit and cache receipts. Stage 6C/D reporting and result integration are separate and not supplied by this patch. Do not close Issue #35 until those are audited. Commit/push the feature branch; do not merge yet. Historical source-jet overlap and three-seed sample size limit scientific conclusions.
