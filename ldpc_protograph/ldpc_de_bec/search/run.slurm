#!/usr/bin/env bash
#SBATCH --job-name=bec-search
#SBATCH --partition=amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=112
#SBATCH --mem=32G
#SBATCH --time=47:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=bec-%j.log

set -euo pipefail
: "${SLURM_JOB_ID:?Submit from ldpc_de_bec/search with sbatch run.slurm}"
cd "${SLURM_SUBMIT_DIR:?}"
test -f main.cpp || { echo "Submit from ldpc_de_bec/search" >&2; exit 1; }

threads=${SLURM_CPUS_PER_TASK:?}
export OMP_NUM_THREADS="$threads" OMP_PLACES=cores OMP_PROC_BIND=spread
root=${BEC_ROOT:-../data/experiments}
output="${BEC_OUTPUT:-$root/$SLURM_JOB_ID}"
mkdir -p "$root"
build=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/bec-XXXXXXXX")
trap 'rm -f "$build/search"; rmdir "$build"' EXIT
"${CXX:-g++}" -std=c++17 -O3 -march=native -fopenmp main.cpp -o "$build/search"
echo "Results: $output"
srun --ntasks=1 --cpus-per-task="$threads" --cpu-bind=cores "$build/search" \
    --threads "$threads" --seconds 169200 --output "$output" "$@"
