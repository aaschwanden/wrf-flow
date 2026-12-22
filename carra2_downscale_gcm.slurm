#!/bin/bash
# Downscale a GCM's monthly precipitation over Greenland with carra2_downscale_gcm.py,
# on every GPU the job is given:
#
#     sbatch carra2_downscale_gcm.slurm
#     sbatch --gpus-per-node 4 carra2_downscale_gcm.slurm --experiments <experiment>
#     sbatch -w n152 carra2_downscale_gcm.slurm --months 6 7 8
#
# Arguments after the script name go to carra2_downscale_gcm.py. Options given to
# sbatch (--gpus-per-node, -w/--nodelist, -x/--exclude, --time) override the
# #SBATCH lines below. The script spreads its tile batches over all the GPUs it
# sees, and gives the same result for any number of them.
#
# Paths come from the environment, with defaults below; in tcsh:
#
#     env MODEL=checkpoints/other.pt GCM=s3://.../NorESM2 OUT_DIR=outputs/NorESM2 sbatch carra2_downscale_gcm.slurm
#
# Set up for Chinook's l40s partition. Edit the environment lines.

#SBATCH --job-name carra2-downscale
#SBATCH --partition l40s              # default; 8 L40S per node, 48 CPUs, 2-day limit
#SBATCH --account icesheet
#SBATCH --nodes 1
#SBATCH --ntasks 1                    # one process; it starts a thread per GPU
#SBATCH --gpus-per-node 8
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G                     # the Greenland climatologies and 12 months of output
#SBATCH --time 04:00:00
#SBATCH --output %x-%j.out

set -euo pipefail
MODEL=${MODEL:-checkpoints/carra2_domain_model_t1000.pt}   # trained on --target pr
DATA=${DATA:-data/carra2_pr_cesm2.zarr}                     # the store it was trained on
GCM=${GCM:-s3://pism-cloud-data/kitp/kitp_forcing_raw/CESM2}
OUT_DIR=${OUT_DIR:-outputs/$(basename "$GCM")}
export AWS_PROFILE=${AWS_PROFILE:-pism-cloud}               # for s3:// paths

# EDIT: your environment
# module load cuda
# source activate pism-emulator

cd "$SLURM_SUBMIT_DIR"
echo "$(hostname): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi -L || true                 # if this lists no GPU, the node is at fault, not the script
srun python carra2_downscale_gcm.py --model "$MODEL" --data "$DATA" --gcm "$GCM" \
    --out-dir "$OUT_DIR" --amp "$@"
