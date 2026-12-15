#!/bin/bash
# Train on the whole CARRA2 domain with carra2_train_lightning.py, one task per GPU:
#
#     sbatch carra2_train_lightning.slurm
#     sbatch --nodes 2 carra2_train_lightning.slurm --steps 100000
#
# Arguments after the script name go to carra2_train_lightning.py. Ten minutes
# before the time limit Slurm sends SIGUSR1; Lightning saves a checkpoint in
# runs/ and requeues the job, which continues from it. scancel stops the chain.
#
# Set up for Chinook's l40s partition (up to 5 nodes). Edit the environment lines.

#SBATCH --job-name carra2-flow
#SBATCH --partition l40s              # 8 L40S per node, 48 CPUs, 2-day limit
#SBATCH --account icesheet
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 8           # one per GPU; Lightning checks that they match
#SBATCH --gpus-per-node 8
#SBATCH --cpus-per-task 6             # 4 tile workers and the trainer
#SBATCH --mem 0                       # the whole node: the page cache holds the 4 GB of maxima
#SBATCH --time 2-00:00:00
#SBATCH --signal SIGUSR1@600
#SBATCH --requeue
#SBATCH --open-mode append            # requeued jobs add to the same log
#SBATCH --output %x-%j.out

set -euo pipefail
DATA=${DATA:-data/carra2_domain}      # folder written by carra2_data.py --domain
OUT=${OUT:-checkpoints/carra2_domain_model.pt}

# EDIT: your environment
# module load cuda
# source activate pism-emulator

cd "$SLURM_SUBMIT_DIR"
srun python carra2_train_lightning.py --data "$DATA" --out "$OUT" --workers 4 --amp "$@"
