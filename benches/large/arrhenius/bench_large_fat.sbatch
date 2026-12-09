#!/bin/bash
# Flagship portc large benchmark (point 3) on an Arrhenius fat CPU node (256 cores, 3 TB RAM).
# Runs exact benches/large/bench_large.py (complex128, n=50) at D_M=1000 and D_M=4000
# with AOCL_mt and devices=16 x 16 BLAS threads (default local NUMA first-touch).
#
#SBATCH -J portc-fat-d4000
#SBATCH -A ehpc-dev-2026d12-513-cpu
#SBATCH -p fat
#SBATCH -n 1
#SBATCH -c 256
#SBATCH --mem=0
#SBATCH -t 08:00:00
#SBATCH -o /nobackup/proj/disk/ehpc-dev-2026d12-513/personal/rpanades/jobs/%x-%j.out

set -euo pipefail

module load Python/3.13.5-bundle-SciPy-2025.07-mpi4py-4.1.0-gcc-2025b-eb

PROJ=/nobackup/proj/disk/ehpc-dev-2026d12-513/personal/rpanades
PY=$PROJ/.venv-flexiblas/bin/python
BENCH=$PROJ/portc/benches/large/bench_large.py
DATA_DIR=$PROJ/data
SCRATCH=$PROJ/scratch
RESULTS=$PROJ/jobs/arrhenius_fat_results-${SLURM_JOB_ID}.jsonl

mkdir -p "$DATA_DIR" "$SCRATCH"

export FLEXIBLAS=AOCL_mt
export FLEXIBLAS_NUM_THREADS=16
export OMP_NUM_THREADS=16
export BLIS_NUM_THREADS=16
export OMP_PROC_BIND=false

echo "job=$SLURM_JOB_ID node=$(hostname) cpus=$SLURM_CPUS_PER_TASK commit=$(git -C "$PROJ/portc" rev-parse --short HEAD)"
lscpu | grep -E "Model name|Socket|Core\(s\)|NUMA node"
free -h

# 1. Medium reference (exact Table 8 size: n=50, D_M=1000, chi_out=500, complex128)
STACK_1000=$DATA_DIR/nvmu_n50_d1000_c128
if [[ ! -d "$STACK_1000/M" ]]; then
    echo ">>> Generating D_M=1000 stack at $STACK_1000"
    srun --cpu-bind=cores "$PY" "$BENCH" generate "$STACK_1000" --n-sites 50 --bond-m 1000 --dtype complex128 --seed 0
fi
echo ">>> Running D_M=1000, chi_out=500 (devices=16 x 16 AOCL_mt threads)"
srun --cpu-bind=cores "$PY" "$BENCH" --debug scaling "$STACK_1000" \
    --chi-out 500 --devices 16 --device cpu --scratch-dir "$SCRATCH" \
    --results "$RESULTS" --seed 0

# 2. Flagship reference (n=50, D_M=4000, chi_out=2000, complex128)
STACK_4000=$DATA_DIR/nvmu_n50_d4000_c128
if [[ ! -d "$STACK_4000/M" ]]; then
    echo ">>> Generating D_M=4000 stack at $STACK_4000 (~197 GB)"
    srun --cpu-bind=cores "$PY" "$BENCH" generate "$STACK_4000" --n-sites 50 --bond-m 4000 --dtype complex128 --seed 0
fi
echo ">>> Running D_M=4000, chi_out=2000 (devices=16 x 16 AOCL_mt threads)"
srun --cpu-bind=cores "$PY" "$BENCH" --debug scaling "$STACK_4000" \
    --chi-out 2000 --devices 16 --device cpu --scratch-dir "$SCRATCH" \
    --results "$RESULTS" --seed 0

echo ">>> Done. Results JSONL:"
cat "$RESULTS"
