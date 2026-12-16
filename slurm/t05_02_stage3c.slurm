#!/bin/bash
#SBATCH --job-name=t05-02
#SBATCH --partition=ecscp
#SBATCH --qos=express
#SBATCH --account=wsu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie_1g.10gb:1
#SBATCH --time=03:00:00
# Explicit manual invocation only. No sbatch/srun submission occurs here.
set -euo pipefail
if [[ $# -ne 4 ]]; then echo 'Usage: script ARM SEED TARGET AUTHORIZATION_SHA'; exit 2; fi
: "${SLURM_JOB_ID:?Require Slurm allocation}"
: "${SLURM_SUBMIT_DIR:?Require submission from repository}"
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate pytorch
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# Use only the MIG identifier Slurm assigned. No automatic device discovery.
[[ "$CUDA_VISIBLE_DEVICES" =~ ^MIG-[0-9a-fA-F-]+$ ]] || { echo 'Expected single MIG UUID from Slurm'; exit 2; }
CPU=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
exec taskset -c "$CPU" python -m tools.t05_02.stage3c production --arm "$1" --seed "$2" --target "$3" --authorization-sha "$4" --execute
