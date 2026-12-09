#!/bin/bash
# Sweep (devices x BLAS threads = 256) on an Arrhenius 256-core CPU node with AOCL_mt.
#SBATCH -J portc-split-256
#SBATCH -A ehpc-dev-2026d12-513-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 256
#SBATCH --mem=0
#SBATCH -t 00:15:00
#SBATCH -o /nobackup/proj/disk/ehpc-dev-2026d12-513/personal/rpanades/jobs/%x-%j.out

set -euo pipefail

module load Python/3.13.5-bundle-SciPy-2025.07-mpi4py-4.1.0-gcc-2025b-eb

PROJ=/nobackup/proj/disk/ehpc-dev-2026d12-513/personal/rpanades
PY=$PROJ/.venv-flexiblas/bin/python
SCRIPT=$PROJ/jobs/probe_cpu_split.py

export FLEXIBLAS=AOCL_mt
export OMP_PROC_BIND=false

echo "job=$SLURM_JOB_ID node=$(hostname) cpus=$SLURM_CPUS_PER_TASK"

# 1. Sweep devices x blas_threads = 256 on n=10, D3=1000, chi=500 (baseline devices=1 was 311.84s)
for pair in "8 32" "16 16" "32 8" "64 4" "128 2" "256 1"; do
    set -- $pair
    dev=$1
    thr=$2
    echo ">>> Running devices=$dev x blas_threads=$thr"
    FLEXIBLAS_NUM_THREADS=$thr OMP_NUM_THREADS=$thr BLIS_NUM_THREADS=$thr \
        srun --cpu-bind=cores "$PY" "$SCRIPT" --devices "$dev" --n-sites 10 --bond-m 1000 --chi-out 500
done
