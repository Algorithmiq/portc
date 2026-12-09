#!/bin/bash
# Measure true 256-core GEMM ceiling + NUMA-interleaved portc on Arrhenius EPYC 9755.
#SBATCH -J portc-ceil-256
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
SCRIPT=$PROJ/jobs/probe_ceiling_256.py
MKL=/software/sse2/el9_epyc9005/easybuild/prefix/software/imkl/2025.2.0/mkl/latest/lib/libmkl_rt.so

echo "job=$SLURM_JOB_ID node=$(hostname) cpus=$SLURM_CPUS_PER_TASK"

# 1. Raw 256-core GEMM ceiling: AOCL_mt (no interleave vs interleave) + IMKL (interleave)
FLEXIBLAS=AOCL_mt FLEXIBLAS_NUM_THREADS=256 OMP_NUM_THREADS=256 BLIS_NUM_THREADS=256 \
  OMP_PROC_BIND=spread OMP_PLACES=cores \
  srun --cpu-bind=cores "$PY" "$SCRIPT" --mode gemm --label AOCL_mt

FLEXIBLAS=AOCL_mt FLEXIBLAS_NUM_THREADS=256 OMP_NUM_THREADS=256 BLIS_NUM_THREADS=256 \
  OMP_PROC_BIND=spread OMP_PLACES=cores \
  srun --cpu-bind=cores "$PY" "$SCRIPT" --mode gemm --interleave --label AOCL_mt

LD_LIBRARY_PATH="$(dirname "$MKL"):${LD_LIBRARY_PATH:-}" \
  FLEXIBLAS="$MKL" MKL_THREADING_LAYER=GNU MKL_ENABLE_INSTRUCTIONS=AVX512 MKL_DYNAMIC=FALSE \
  FLEXIBLAS_NUM_THREADS=256 OMP_NUM_THREADS=256 MKL_NUM_THREADS=256 \
  OMP_PROC_BIND=spread OMP_PLACES=cores \
  srun --cpu-bind=cores "$PY" "$SCRIPT" --mode gemm --interleave --label IMKL

# 2. NUMA-interleaved portc at D3=1000, chi=500, n=10 (compare vs 58.2s / 54.2s / 51.7s)
export FLEXIBLAS=AOCL_mt
export OMP_PROC_BIND=false
for pair in "16 16" "32 8" "64 4"; do
    set -- $pair
    dev=$1; thr=$2
    FLEXIBLAS_NUM_THREADS=$thr OMP_NUM_THREADS=$thr BLIS_NUM_THREADS=$thr \
      srun --cpu-bind=cores "$PY" "$SCRIPT" --mode portc --interleave --label AOCL_mt \
      --devices "$dev" --n-sites 10 --bond-m 1000 --chi-out 500
done

# 3. Larger scale: D3=2000, chi=1024, n=6 (distributed Cholesky QR active + 8x larger GEMMs)
FLEXIBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 BLIS_NUM_THREADS=16 \
  srun --cpu-bind=cores "$PY" "$SCRIPT" --mode portc --interleave --label AOCL_mt \
  --devices 16 --n-sites 6 --bond-m 2000 --chi-out 1024
