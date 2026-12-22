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
# Set up for Chinook's l40s partition (4 nodes, n151-n154). Edit the environment lines.
#
# Options given to sbatch override the #SBATCH lines below, so the same script
# runs on the h100 partition (one node, n155). Ask for that node's GPUs and one
# task per GPU, with no more than 6 CPUs per task in total than it has
# (scontrol show node n155 lists CfgTRES gres/gpu and CPUTot):
#
#     sbatch --partition h100 --gpus-per-node N --ntasks-per-node N carra2_train_lightning.slurm
#
# Lightning uses every GPU it sees, and it stops if that differs from the tasks per node.

#SBATCH --job-name carra2-flow
#SBATCH --partition l40s              # default; 8 L40S per node, 48 CPUs, 2-day limit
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
DATA=${DATA:-data/carra2.zarr}        # written by carra2_prepare.py
OUT=${OUT:-checkpoints/carra2_domain_model.pt}

# EDIT: your environment
# module load cuda
# source activate pism-emulator

cd "$SLURM_SUBMIT_DIR"
srun python carra2_train_lightning.py --data "$DATA" --out "$OUT" --workers 4 --amp "$@"
