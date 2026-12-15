#!/bin/bash
# Train on the whole CARRA2 domain with every GPU of one or more nodes:
#
#     sbatch carra2_train.slurm
#     sbatch --nodes 2 carra2_train.slurm --steps 100000
#
# Arguments after the script name go to carra2_train.py. Resubmitting the same
# job continues from its checkpoint (--resume), so a run longer than the time
# limit is a chain of jobs: sbatch --dependency afterany:<jobid> carra2_train.slurm
#
# Set up for Chinook's l40s partition (up to 5 nodes). Edit the environment lines.

#SBATCH --job-name carra2-flow
#SBATCH --partition l40s              # 8 L40S per node, 48 CPUs, 2-day limit
#SBATCH --account icesheet
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1           # one torchrun per node; it starts one process per GPU
#SBATCH --gpus-per-node 8
#SBATCH --cpus-per-task 48            # 6 per GPU: 4 tile workers and the trainer
#SBATCH --mem 0                       # the whole node: the page cache holds the 4 GB of maxima
#SBATCH --time 2-00:00:00
#SBATCH --output %x-%j.out

set -euo pipefail
GPUS=8
DATA=${DATA:-data/carra2_domain}      # folder written by carra2_data.py --domain
OUT=${OUT:-checkpoints/carra2_domain_model.pt}

# EDIT: your environment
# module load cuda
# source activate pism-emulator

cd "$SLURM_SUBMIT_DIR"
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun torchrun \
    --nnodes "$SLURM_NNODES" --nproc-per-node "$GPUS" \
    --rdzv-id "$SLURM_JOB_ID" --rdzv-backend c10d --rdzv-endpoint "$head:29500" \
    carra2_train.py --data "$DATA" --out "$OUT" --resume --workers 4 --amp "$@"
