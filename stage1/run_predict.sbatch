#!/bin/bash
#SBATCH -J kairos-pred
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o /home/group/davidnidever/kairos/logs/%x-%A_%a.out
# Predict the clusters added on 2026-12-31 with the corrections fitted to the first six.
# One new cluster per array task, all models.  sbatch --array=0-10 run_predict.sbatch
set -uo pipefail
S=/home/group/davidnidever/kairos; P=/home/group/davidnidever/popjax
export PYTHONNOUSERSITE=1 PYTHONPATH=$S/stage1:$S/${SOLVER:-mock7}:$HOME/projects/dlnpyutils JAX_PLATFORMS=cpu
BIN="${BIN:---mf-sig 1.0 --q-sig 2.0 --low-q}"          # binary model (see options.py); the same for every step
C=(AlphaPer Blanco1 NGC2516 NGC3532 NGC2447 NGC6811 IC4651 NGC2420 NGC6819 NGC6253 NGC188)
for base in parsec mist; do for v in none A B; do
  $P/env/bin/python $S/stage1/predict_new.py $base $v ${C[$SLURM_ARRAY_TASK_ID]} --root $S/clusters17 --theta $S/out_stage1_best \
    --mist $P/work_tracks/mist_v12_eepgrid_d002.npz --parsec $S/grids/parsec_gaia2mass.npz --bc $S/grids/bc_gaia2mass.npz --outdir $S/out_predict $BIN
done; done
