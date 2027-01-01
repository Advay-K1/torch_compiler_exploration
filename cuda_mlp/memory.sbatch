#!/bin/bash
# One-shot: peak-memory measurement for the blog (python -m cuda_mlp.memory).
#SBATCH --account=bcjw-delta-gpu
#SBATCH --partition=gpuH200x8-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:20:00
#SBATCH --job-name=mlp-mem
#SBATCH --output=logs/mem_%j.out
export PATH=/u/akadam2/.conda/envs/torch-latest/bin:$PATH PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m cuda_mlp.memory --out results/h200/memory.json
