#!/bin/bash
# Holds one H200 for the day's work; commands are run into it with:
#   srun --jobid=<id> --overlap -n1 bash -c "<command>"
# Counts as one job submission however many commands run inside it.
#SBATCH --account=bcjw-delta-gpu
#SBATCH --partition=gpuH200x8-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:55:00
#SBATCH --job-name=mlp-hold
#SBATCH --output=logs/hold_%j.out
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw.instant,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 500 > logs/hold_${SLURM_JOB_ID}.smi &
sleep 3280
