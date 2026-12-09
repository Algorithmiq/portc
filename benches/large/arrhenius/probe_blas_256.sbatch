#!/bin/bash
# Probe FlexiBLAS backends at 256 threads on an Arrhenius CPU node.
#SBATCH -J portc-blas-256
#SBATCH -A ehpc-dev-2026d12-513-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 256
#SBATCH --mem=0
#SBATCH -t 00:25:00
#SBATCH -o /nobackup/proj/disk/ehpc-dev-2026d12-513/personal/rpanades/jobs/%x-%j.out

set -euo pipefail

module load Python/3.13.5-bundle-SciPy-2025.07-mpi4py-4.1.0-gcc-2025b-eb

PROJ=/nobackup/proj/disk/ehpc-dev-2026d12-513/personal/rpanades
PY=$PROJ/.venv-flexiblas/bin/python
SCRIPT=$PROJ/jobs/probe_blas_256.py

export FLEXIBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export BLIS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_DYNAMIC=FALSE
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

echo "job=$SLURM_JOB_ID node=$(hostname) cpus=$SLURM_CPUS_PER_TASK"
lscpu | grep -E "Model name|Socket|Core\(s\)|NUMA node"
free -h

# 1. Compare all 4 FlexiBLAS backends on zgemm, QR, and n=10 D3=1000 chi=500
for backend in AOCL_mt OpenBLAS BLIS IMKL; do
    FLEXIBLAS=$backend srun --cpu-bind=cores "$PY" "$SCRIPT" --backend "$backend" --n-sites 10 --bond-m 1000 --chi-out 500
done

# 2. Show full flagship plans (n=50, D3=4000, chi=2000)
FLEXIBLAS=AOCL_mt srun --cpu-bind=cores "$PY" "$SCRIPT" --backend AOCL_mt --n-sites 50 --bond-m 1000 --chi-out 500 --skip-micro --show-plans
