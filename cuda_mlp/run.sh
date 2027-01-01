#!/bin/bash
# Run a command inside the held H200 allocation:  cuda_mlp/run.sh <jobid> <command...>
JOB=$1; shift
cd "$(dirname "$0")/.."
srun --jobid="$JOB" --overlap -n1 bash -c "export PATH=/u/akadam2/.conda/envs/torch-latest/bin:\$PATH PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1; $*"
